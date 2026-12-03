"""Deterministic adapter scenarios that run unchanged against any ProtRelay build.

The module uses only public entry points and the standard library, so the same file runs with
the 75cc0f72 wheel or the installed candidate first on ``sys.path``. Every scenario works below
one fixture root. Observed bytes are hashed after the root path is replaced by a fixed logical
path, so a digest is the SHA-256 of the bytes the adapter would write at that logical path.

Command line, used to refresh ``frozen_bytes.json`` and ``vocabulary.json``::

    python probes.py observe [--site DIR] [--root DIR]    # print one observation as JSON
    python probes.py freeze --legacy-wheel WHEEL [--candidate-wheel WHEEL]

``freeze`` observes the pinned 75cc0f72 wheel and the candidate in separate processes, writes
the candidate values and lists every value on which the two differ.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOGICAL = "/protrelay-compat/fixture"
LOGICAL_PACKAGE = "/protrelay-compat/package"
LEGACY_SOURCE_SHA = "75cc0f72264754cf9bb6e29a8a85395b436c04ee"
LEGACY_WHEEL_SHA256 = "e9875fdb22598c0b0a6445b199d060e8f7236d3adea266047d822fee713dae00"
CANDIDATE_SOURCE_SHA = "20672cdde065247f1a33a29699b84bb12786649d"
CANDIDATE_WHEEL_SHA256 = "360c4f88d63cf4b57cf7bd691fd9c5738526bb2598418631a17afeae573f3399"
# The registered BioEmu2 source and the digests of its two model assets, as the 75cc0f72 driver
# lock and the candidate registry both name them.
BIOEMU2_SOURCE_SHA = "8d4a2b7238716a94543ceaf411dfe32f99c1ae7c"
BIOEMU2_ASSETS = {
    "checkpoint": "3b4ba9236b7b458f47b40b694847b6bb4110c744becd6d2c53de7b1d04c07a81",
    "config": "90326e3b77e524420f5aad68a777355ecbbbe07bc006ddf88f7ee921b0f772e3",
}
BOLTZGEN_DRIVERS = ("_boltzgen_driver.py", "_boltzgen_hard.py", "_boltzgen_protocol.py")

# Lock files whose bytes sit in installation markers of built prefixes.
LOCK_FILES = ("resolution.json", "requirements.txt", "conda-explicit.txt")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Logical:
    """Replace the fixture root and the installed package directory by logical paths."""

    def __init__(self, root: Path):
        import protrelay

        package = Path(protrelay.__file__).resolve().parent
        self.digests: dict[str, str] = {}
        self.pairs = sorted(
            [(str(root), LOGICAL), (str(root.resolve()), LOGICAL), (str(package), LOGICAL_PACKAGE)],
            key=lambda pair: len(pair[0]),
            reverse=True,
        )

    def text(self, value: str) -> str:
        for actual, logical in self.pairs:
            value = value.replace(actual, logical)
        return value

    def data(self, value: bytes) -> bytes:
        return self.text(value.decode("utf-8", "surrogateescape")).encode(
            "utf-8", "surrogateescape"
        )

    def tree(self, directory: Path) -> dict[str, str]:
        found = {}
        for path in sorted(directory.rglob("*")):
            if path.is_file() and not path.is_symlink():
                raw = path.read_bytes()
                found[path.relative_to(directory).as_posix()] = sha256(self.data(raw))
                # Adapters record the digest of a file they wrote; at the logical path that is
                # the digest of the normalized bytes.
                self.digests[sha256(raw)] = sha256(self.data(raw))
        return found

    def document(self, value) -> str:
        """Digest a JSON-compatible value after path and file digest normalization."""
        text = self.text(json.dumps(value, sort_keys=True, default=str))
        for raw, normalized in self.digests.items():
            text = text.replace(raw, normalized)
        return sha256(text.encode())


def masked_receipt(path: Path) -> str:
    """Digest a placeholder receipt without the fields set by the structure writer (gemmi)."""
    record = json.loads(path.read_text())
    record.pop("prepared_structure", None)
    return sha256(json.dumps(record, sort_keys=True).encode())


def invocation_record(inv) -> dict:
    return {
        "tool": inv.tool,
        "argv": list(inv.argv),
        "cwd": inv.cwd,
        "expected": dict(inv.expected),
        "settings": inv.settings,
    }


def observed(logical: Logical, directory: Path, inv=None) -> dict:
    record = {"files": logical.tree(directory)}
    if inv is not None:
        record["invocation"] = logical.document(invocation_record(inv))
    return record


def write(path: Path, data: bytes | str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.encode() if isinstance(data, str) else data)
    return path


def molecule(*, ligand: bool = True) -> dict:
    parts = [
        {"instance_id": "A", "kind": "protein", "value": "A", "role": "enzyme"},
        {"instance_id": "B", "kind": "protein", "value": "A", "role": "enzyme"},
    ]
    if ligand:
        parts += [
            {"instance_id": "C", "kind": "ligand", "value": "ATP", "role": "substrate"},
            {"instance_id": "D", "kind": "ligand", "value": "ATP", "role": "substrate"},
        ]
    return {"components": parts}


def fold_cif(path: Path) -> None:
    """Write the four-token native structure used by the fold collect fixtures."""
    write(
        path,
        "data_fixture\nloop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n"
        "_atom_site.label_atom_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n"
        "_atom_site.auth_asym_id\n_atom_site.auth_seq_id\n_atom_site.Cartn_x\n"
        "_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.B_iso_or_equiv\n"
        "ATOM 1 C CA ALA A A 1 1 2 3 80\nATOM 2 C CA ALA B B 1 1 3 3 80\n"
        "HETATM 3 P P ATP C C 1 2 2 3 80\nHETATM 4 P P ATP D D 1 2 3 3 80\n",
    )


def fold_sidecars(expected: dict, prefix: str = "") -> None:
    """Native structure, full confidence and summary files for one protenix-style draw."""
    fold_cif(Path(expected[prefix + "structure"]))
    write(
        Path(expected[prefix + "full_confidence"]),
        json.dumps(
            {
                "atom_to_token_idx": [0, 1, 2, 3],
                "token_asym_id": [3, 1, 5, 4],
                "atom_plddt": [0.8] * 4,
                "token_pair_pae": [[10] * 4] * 4,
                "token_has_frame": [True, True, True, False],
            }
        ),
    )
    identity_matrix = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
    write(
        Path(expected[prefix + "confidence"]),
        json.dumps({"chain_pair_iptm": identity_matrix}),
    )


def boltz_files(expected: dict, prefix: str = "") -> None:
    """Native structure, summary and array files of one Boltz draw."""
    import numpy as np

    fold_cif(Path(expected[prefix + "structure"]))
    summary = {"pair_chains_iptm": {str(i): {str(j): 0.2 for j in range(4)} for i in range(4)}}
    write(Path(expected[prefix + "confidence"]), json.dumps(summary))
    np.savez(expected[prefix + "plddt"], plddt=np.full(4, 0.8))
    np.savez(expected[prefix + "pae"], pae=np.full((4, 4), 2.5))


def esmfold2_files(expected: dict, prefix: str = "") -> None:
    """Native structure, chain-info sidecar and arrays of one ESMFold2 draw."""
    import numpy as np

    fold_cif(Path(expected[prefix + "structure"]))
    layout = (
        ("A", "enzyme", "ALA"),
        ("B", "enzyme", "ALA"),
        ("C", "substrate", "ATP"),
        ("D", "substrate", "ATP"),
    )
    tokens = [
        {
            "chain": chain,
            "role": role,
            "polymer": "protein" if ccd == "ALA" else "ligand",
            "residue": 1,
            "ccd": ccd,
            "native_token_index": index,
            "native_asym_id": index,
            "atom_start": index,
            "atom_count": 1,
        }
        for index, (chain, role, ccd) in enumerate(layout)
    ]
    write(
        Path(expected[prefix + "confidence"]),
        json.dumps(
            {
                "schema_version": 2,
                "token_schema": "esmfold2-native-chaininfo-v1",
                "plddt_scale": "0-1",
                "pae_units": "angstrom",
                "tokens": tokens,
                "ptm": 0.7,
                "iptm": 0.6,
                "pair_chains_iptm": None,
            }
        ),
    )
    np.savez(
        expected[prefix + "confidence_arrays"], plddt=np.full(4, 0.8), pae=np.full((4, 4), 2.0)
    )


def result_record(result) -> dict:
    """The role vocabulary of a collected result."""
    return {
        "state": result.state,
        "roles": [a.role for a in result.artifacts],
        "metadata_keys": sorted(result.metadata),
    }


def design_cif(path: Path, *, annotations: bool = False, binder: str | None = None) -> Path:
    """Write a one-chain, one-residue native design structure.

    The chain is ``X`` with one ALA residue. ``annotations`` adds the RFD4 component column and
    ``binder`` the BindCraft2 binder-chain item.
    """
    import gemmi

    residue = gemmi.Residue()
    residue.name = "ALA"
    residue.seqid = gemmi.SeqId(1, " ")
    for i, label in enumerate(("N", "CA", "C", "O")):
        atom = gemmi.Atom()
        atom.name = label
        atom.element = gemmi.Element(label[0])
        atom.pos = gemmi.Position(i, i * 0.5, 0)
        residue.add_atom(atom)
    chain = gemmi.Chain("X")
    chain.add_residue(residue)
    model = gemmi.Model(1)
    model.add_chain(chain)
    structure = gemmi.Structure()
    structure.name = "synthetic"
    structure.add_model(model)
    document = structure.make_mmcif_document()
    block = document.sole_block()
    if annotations:
        category = block.get_mmcif_category("_atom_site.")
        category["annotation_src-component_1_atom"] = [False] * len(category["id"])
        block.set_mmcif_category("_atom_site.", category)
    if binder:
        block.set_pair("_bindcraft.binder_chains", binder)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    document.write_file(str(path))
    return Path(path)


def write_json(path: Path, value) -> Path:
    return write(Path(path), json.dumps(value))


# --------------------------------------------------------------------------------------------
# Scenarios. Each takes (root, logical) and returns {"bytes": {...}, "roles": {...}}.
# --------------------------------------------------------------------------------------------


def colabfold(root: Path, logical: Logical) -> dict:
    from protrelay.tools import adapter

    module = adapter("colabfold")
    a3m = root / "inputs" / "a.a3m"
    pair = root / "inputs" / "pair.a3m"
    bytes_, roles = {}, {}
    for name, spec in {
        "colabfold-query-only": {
            "mode": "query-only",
            "chains": [{"id": "A", "sequence": "AGT"}],
        },
        "colabfold-supplied": {
            "mode": "unpaired",
            "chains": [{"id": "A", "sequence": "AGT", "a3m": str(a3m)}],
        },
        "colabfold-paired": {
            "mode": "paired",
            "chains": [
                {"id": "A", "sequence": "A", "a3m": str(pair)},
                {"id": "B", "sequence": "A", "a3m": str(pair)},
            ],
        },
    }.items():
        work = root / name
        inv = module.prepare(spec, work)
        bytes_[name] = observed(logical, work, inv)
        if name == "colabfold-query-only":
            # Run the packaged CPU driver the way a worker does, then collect.
            subprocess.run(
                [sys.executable, "-I", inv.argv[0], inv.argv[1]],
                cwd=inv.cwd,
                check=True,
                capture_output=True,
            )
            roles[name] = result_record(module.collect(inv, "m"))
    missing = module.prepare(
        {"mode": "query-only", "chains": [{"id": "A", "sequence": "AGT"}]},
        root / "colabfold-missing",
    )
    roles["colabfold-missing"] = result_record(module.collect(missing, "m"))
    return {"bytes": bytes_, "roles": roles}


def fold(root: Path, logical: Logical) -> dict:
    from protrelay.tools import adapter

    a3m = root / "inputs" / "pair.a3m"
    bytes_, roles = {}, {}
    protein_a = {"components": molecule()["components"][:1]}
    for tool in ("opendde", "protenix", "boltz", "esmfold2-fast", "esmfold2-full"):
        module = adapter(tool)
        work = root / f"{tool}-complex"
        inv = module.prepare({"molecule": molecule(), "seed": 23}, work)
        bytes_[f"{tool}-complex"] = observed(logical, work, inv)
        if tool == "boltz":
            boltz_files(inv.expected)
        elif tool.startswith("esmfold2"):
            esmfold2_files(inv.expected)
        else:
            fold_sidecars(inv.expected)
        roles[f"{tool}-complex"] = result_record(module.collect(inv, "m"))
        if tool != "esmfold2-fast":
            work = root / f"{tool}-msa"
            inv = module.prepare(
                {"molecule": protein_a, "msa": {"A": {"unpaired": str(a3m)}}, "seed": 5},
                work,
            )
            bytes_[f"{tool}-msa"] = observed(logical, work, inv)
    esm = adapter("esmfold2-full")
    inv = esm.prepare({"molecule": molecule(), "seed": 3}, root / "esmfold2-invalid")
    marker = Path(inv.expected["structure"]).with_name("invalid.json")
    write(marker, json.dumps({"status": "invalid_confidence"}))
    roles["esmfold2-invalid"] = result_record(esm.collect(inv, "m"))
    # Draw-structured outputs: two draws, the Boltz native-rank mapping included.
    boltz = adapter("boltz")
    work = root / "boltz-draws"
    inv = boltz.prepare(
        {
            "molecule": molecule(),
            "name": "ensemble",
            "seed": 7,
            "settings": {"samples_per_seed": 2},
        },
        work,
    )
    import numpy as np

    summary = {"pair_chains_iptm": {str(i): {str(j): 0.2 for j in range(4)} for i in range(4)}}
    for i in range(2):
        prefix = f"draw_{i}_"
        fold_cif(Path(inv.expected[prefix + "structure"]))
        write(Path(inv.expected[prefix + "confidence"]), json.dumps(summary))
        np.savez(inv.expected[prefix + "plddt"], plddt=np.full(4, 0.8))
        np.savez(inv.expected[prefix + "pae"], pae=np.full((4, 4), 2.5))
    write(
        work / "native" / "draw-ranks.json",
        json.dumps(
            {"record_id": "ensemble", "seed": 7, "samples_per_seed": 2, "draw_to_rank": [1, 0]}
        ),
    )
    esm_draws = esm.prepare(
        {"molecule": molecule(), "seed": 3, "settings": {"samples_per_seed": 2}},
        root / "esmfold2-draws",
    )
    for i in range(2):
        esmfold2_files(esm_draws.expected, f"draw_{i}_")
    roles["esmfold2-full-draws"] = result_record(esm.collect(esm_draws, "m"))
    roles["boltz-draws"] = result_record(boltz.collect(inv, "m"))
    roles["boltz-draws"]["draws"] = [
        sorted(draw) for draw in [r for r in boltz.collect(inv, "m").metadata["draws"]]
    ]
    return {"bytes": bytes_, "roles": roles}


def sequence_and_stability(root: Path, logical: Logical) -> dict:
    from protrelay.tools import adapter

    bytes_, roles = {}, {}
    backbone = root / "inputs" / "monomer.pdb"
    ligandmpnn = adapter("ligandmpnn")
    base = {
        "backbone": str(backbone),
        "source_dir": str(root / "mpnn-source"),
        "checkpoint": str(root / "mpnn-checkpoint"),
        "chains_to_design": ["A"],
        "fixed_residues": ["A1"],
        "seed": 12,
        "batch_size": 2,
    }
    for name, spec in {
        "ligandmpnn-single": base,
        "ligandmpnn-draw-plan": {
            **base,
            "draw_plan": [
                {"count": 1, "temperature": 0.1, "seed_offset": 0},
                {"count": 2, "temperature": 0.2, "seed_offset": 1},
            ],
        },
    }.items():
        work = root / name
        inv = ligandmpnn.prepare(spec, work)
        bytes_[name] = observed(logical, work, inv)
        seed = inv.settings["seed"]
        for (role, path), group in zip(inv.expected.items(), inv.settings["groups"], strict=True):
            records = [f">monomer, seed={seed + group['seed_offset']}\nAP\n"]
            for i in range(1, group["count"] * group["batches"] + 1):
                records.append(
                    f">monomer, id={i}, seed={seed + group['seed_offset']}\nA{'YC'[i % 2]}\n"
                )
            write(Path(path), "".join(records))
        roles[name] = result_record(ligandmpnn.collect(inv, "m"))
    for tool, model in (("esm3dg", "esm3"), ("saprotdg", "saprot")):
        module = adapter(tool)
        work = root / f"{tool}-stability"
        inv = module.prepare(
            {
                "structure": str(backbone),
                "variant": tool,
                "weights": str(root / "weights"),
                "cache": str(root / "cache"),
                "chain": "C",
                "foldseek": str(root / "foldseek"),
            },
            work,
        )
        bytes_[f"{tool}-stability"] = observed(logical, work, inv)
        digest = sha256(backbone.read_bytes())
        write(
            Path(inv.expected["score"]),
            json.dumps(
                {
                    "model": model,
                    "variant": "augmented",
                    "chain": "C",
                    "dg": 2,
                    "dg_std": 1,
                    "units": "kcal/mol",
                    "n_ensemble": 3,
                    "checkpoint_predictions": [1, 2, 3],
                    "consumed": {"structure": {"sha256": digest}},
                }
            ),
        )
        roles[f"{tool}-stability"] = result_record(module.collect(inv, "m"))
    return {"bytes": bytes_, "roles": roles}


def rfd4(root: Path, logical: Logical) -> dict:
    from protrelay.tools import adapter

    module = adapter("rfd4")
    template = root / "inputs" / "template.cif"
    spec = {
        "seed": 34,
        "model_snapshot": str(root / "rfd4-model"),
        "batch_size": 2,
        "members": [
            {"member_id": "second", "requested_seed": 34, "annotated_cif": str(template)},
            {"member_id": "first", "requested_seed": 97, "annotated_cif": str(template)},
        ],
    }
    work = root / "rfd4-run"
    inv = module.prepare(spec, work)
    bytes_ = {"rfd4-ordered-batch": observed(logical, work, inv)}
    roles = {"rfd4-missing": result_record(module.collect(inv, "first"))}
    # The same batch after the native run: one generated structure per member, the resolved
    # native configuration and the batch observation.
    names = [m["example"] for m in inv.settings["members"]]
    write_json(work / "hydra" / ".hydra" / "config.yaml", {"seed": 34, "batch_size": 2})
    batch = {
        "example_ids": names,
        "batch_index": 0,
        "tokens_per_member": [12, 9],
        "padded_tokens": 12,
        "precision": "bf16",
    }
    write_json(
        Path(inv.expected["batch_observation"]),
        {"checkpoint_loads": 1, "events": [], "native_batches": [batch]},
    )
    for name in names:
        stem = name + "_job0"
        design_cif(work / "native" / stem / (stem + "_generated.cif"), annotations=True)
    roles["rfd4-complete-first"] = result_record(module.collect(inv, "first"))
    roles["rfd4-complete-second"] = result_record(module.collect(inv, "second"))
    roles["rfd4-contract-complete"] = rfd4_contract(root, module, template)
    return {"bytes": bytes_, "roles": roles}


def rfd4_contract(root: Path, module, template: Path) -> dict:
    """One member prepared from a native condition, with its materialization evidence."""
    work = root / "rfd4-contract-run"
    example = {
        "input": str(template),
        "input_as_annotated_cif": True,
        "contig": "X1-1",
        "conditions": {"unindex": "X1"},
    }
    inv = module.prepare(
        {
            "seed": 34,
            "model_snapshot": str(root / "rfd4-model"),
            "members": [{"member_id": "c", "requested_seed": 34, "source_spec": {"ex": example}}],
        },
        work,
    )
    (member,) = inv.settings["members"]
    write_json(work / "hydra" / ".hydra" / "config.yaml", {"seed": 34, "batch_size": 1})
    batch = {
        "example_ids": [member["example"]],
        "batch_index": 0,
        "tokens_per_member": [12],
        "padded_tokens": 12,
        "precision": "bf16",
    }
    write_json(
        Path(inv.expected["batch_observation"]),
        {"checkpoint_loads": 1, "events": [], "native_batches": [batch]},
    )
    stem = member["example"] + "_job0"
    generated = design_cif(work / "native" / stem / (stem + "_generated.cif"), annotations=True)
    directory = Path(member["contract"]).parent
    materialization = write_json(
        directory / "materialization.json", {"roundtrip_verified": True, "params": {}}
    )
    write_json(
        directory / "chemistry.json",
        {
            "input_receipt_sha256": sha256(materialization.read_bytes()),
            "native_sha256": sha256(generated.read_bytes()),
            "snapshot": {},
        },
    )
    return result_record(module.collect(inv, "c"))


def bindcraft2_spec(root: Path, endpoint: str | None = None) -> dict:
    spec = {
        "seed": 13,
        "member_id": "m",
        "native": {
            "max_trajectories": 1,
            "targets": [{"target_path": str(root / "inputs" / "template.cif")}],
        },
        "runtime": {
            "source_dir": "/src",
            "source_sha": "revision",
            "af_params_dir": "/af",
            "mpnn_checkpoint": "/weights/mpnn.npz",
            "asset_inventory": {"af": {"path": "/af/example.npz", "sha256": "a" * 64, "size": 5}},
        },
    }
    if endpoint:
        spec["endpoint"] = endpoint
    return spec


def bindcraft2_campaign(root: Path, module, name: str, endpoint: str, *, terminated="", ranked=0):
    """Native campaign files of one bounded trajectory, collected as member ``m``."""
    import csv

    inv = module.prepare(bindcraft2_spec(root, endpoint), root / name)
    native = Path(inv.expected["native"])
    table = native / "1_Trajectories" / "!_Trajectories.csv"
    table.parent.mkdir(parents=True)
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, ["design", "hash", "terminated"])
        writer.writeheader()
        writer.writerow({"design": "try1", "hash": "abc", "terminated": terminated})
    write_json(native / ".campaign_state.json", {"trajectories": 1, "accepted": ranked})
    write_json(native / "campaign_metadata.json", {"revision": "revision"})
    design_cif(table.parent / "try1" / "try1_trajectory.cif", binder="X")
    if ranked:
        folder = native / "3_Ranked"
        folder.mkdir()
        with (folder / "!_Ranked.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, ["design", "hash", "Binder_Sequence"])
            writer.writeheader()
            for i in range(ranked):
                writer.writerow({"design": f"try1_seq{i}", "hash": "abc", "Binder_Sequence": "A"})
                path = design_cif(folder / f"try1_seq{i}.cif", binder="X")
                path.write_text(path.read_text() + f"_bindcraft.design try1_seq{i}\n")
    write_json(
        inv.expected["receipt"],
        {
            "native_exit_code": 0,
            "seed": 13,
            "source_sha": "revision",
            "trajectory_calls": [{"terminated": terminated}],
            "validation_calls": [],
            "retention_calls": [],
            "generation_redesign": [{"design": "try1", "hash": "abc", "sequences": ["A"]}],
            "decode_calls": [{"sequences": ["A"]}],
        },
    )
    return result_record(module.collect(inv, "m"))


def bindcraft2(root: Path, logical: Logical) -> dict:
    from protrelay.tools import adapter

    module = adapter("bindcraft2")
    work = root / "bindcraft2-run"
    inv = module.prepare(bindcraft2_spec(root), work)
    bytes_ = {"bindcraft2-run": observed(logical, work, inv)}
    roles = {"bindcraft2-missing": result_record(module.collect(inv, "m"))}
    roles["bindcraft2-generation-complete"] = bindcraft2_campaign(
        root, module, "bindcraft2-generation", "generation"
    )
    roles["bindcraft2-ranked-complete"] = bindcraft2_campaign(
        root, module, "bindcraft2-ranked", "ranked", ranked=2
    )
    roles["bindcraft2-rejected"] = bindcraft2_campaign(
        root, module, "bindcraft2-rejected", "generation", terminated="clash"
    )
    failed = module.prepare(bindcraft2_spec(root), root / "bindcraft2-failed")
    write_json(failed.expected["receipt"], {"native_exit_code": 1, "error": "native failure"})
    roles["bindcraft2-failed"] = result_record(module.collect(failed, "m"))
    return {"bytes": bytes_, "roles": roles}


def pxdesign(root: Path, logical: Logical) -> dict:
    import shutil as _shutil

    from protrelay.tools import adapter

    module = adapter("pxdesign")
    spec = {
        "seed": 21,
        "member_id": "p",
        "binder_length": 1,
        "native": [{"name": "test", "sequences": []}],
        "runtime": {"data_dir": "/data", "checkpoints": "/weights"},
    }
    work = root / "pxdesign-run"
    inv = module.prepare(spec, work)
    before = observed(logical, work, inv)
    native = Path(inv.expected["native"]) / "sample.cif"
    native.parent.mkdir(parents=True, exist_ok=True)
    _shutil.copyfile(root / "inputs" / "pxdesign_native.cif", native)
    result = module.collect(inv, "p")
    derived = work / "derived"
    after = {"derived": logical.tree(derived)} if derived.exists() else {}
    after["receipt_masked"] = masked_receipt(derived / "placeholder.json")
    roles = result_record(result)
    record = json.loads((derived / "placeholder.json").read_text())
    roles["receipt_output_artifact_roles"] = record["output_artifact_roles"]
    return {
        "bytes": {"pxdesign-prepare": before, "pxdesign-placeholder": after},
        "roles": {"pxdesign-placeholder": roles},
    }


def boltzgen(root: Path, logical: Logical) -> dict:
    import numpy as np  # noqa: F401  (the placeholder reader needs it; fail early if absent)

    from protrelay.tools import adapter

    module = adapter("boltzgen")
    assets = {}
    for role in ("checkpoint", "folding_checkpoint", "moldir"):
        assets[role] = str(write(root / "boltzgen-assets" / role, role.encode()))
    runtime = {
        "assets": assets,
        **{role: path for role, path in assets.items()},
        "cache": str(root / "boltzgen-cache"),
    }
    controls = {
        "mode": "soft",
        "geometry": "G0",
        "fixed_atoms": [],
        "target_chains": ["A"],
        "motif_residues": [],
    }
    spec = {
        "seed": 1,
        "member_id": "d",
        "binder_length": 2,
        "target_sequences": {"target": "AG"},
        "runtime": runtime,
        "controls": controls,
        "native": {"entities": [{"protein": {"id": "A", "sequence": "3"}}]},
    }
    bytes_, roles = {}, {}
    work = root / "boltzgen-controls"
    inv = module.prepare(spec, work)
    bytes_["boltzgen-controls"] = observed(logical, work, inv)
    bytes_["boltzgen-controls"]["embedded_adapter_sha256"] = json.loads(
        (work / "controls.json").read_text()
    )["adapter_sha256"]
    work = root / "boltzgen-plain"
    inv_plain = module.prepare({k: v for k, v in spec.items() if k != "controls"}, work)
    bytes_["boltzgen-plain"] = observed(logical, work, inv_plain)
    # Placeholder derivation from a native structure with free UNK residues.
    proof = {
        "schema_version": 2,
        "status": "complete",
        "protocol": "boltzgen-design-only-v1",
        "configured_steps": ["design"],
        "completed_steps": ["design"],
        "inverse_folding_enabled": False,
        "asset_resolution_scope": "native-configuration",
        "downloads_allowed": False,
        "design_checkpoint": assets["checkpoint"],
        "resolved_assets": [assets["checkpoint"], assets["folding_checkpoint"], assets["moldir"]],
    }
    for label, prepared in (("plain", inv_plain), ("controls", inv)):
        native = Path(prepared.expected["native"]) / "intermediate_designs" / "d.cif"
        native.parent.mkdir(parents=True)
        shutil.copyfile(root / "inputs" / "boltzgen_native.cif", native)
        shutil.copyfile(root / "inputs" / "boltzgen_native.npz", native.with_suffix(".npz"))
        write(Path(prepared.expected["protocol"]), json.dumps(proof))
        if label == "controls":
            report = Path(prepared.cwd) / "controls"
            write(report / "features.json", json.dumps({"fixed_atoms": []}))
            write(report / "projection.json", json.dumps({}))
        result = module.collect(prepared, "d")
        name = f"boltzgen-{label}-collect"
        roles[name] = result_record(result)
        derived = Path(prepared.cwd) / "derived"
        bytes_[name] = {"derived": logical.tree(derived)} if derived.exists() else {}
        if derived.exists():
            bytes_[name]["receipt_masked"] = masked_receipt(derived / "placeholder.json")
            record = json.loads((derived / "placeholder.json").read_text())
            roles[name]["receipt_output_artifact_roles"] = record["output_artifact_roles"]
    return {"bytes": bytes_, "roles": roles}


def accepted_states() -> dict:
    """Result and attempt states that the readers of the installed build accept.

    Acceptance is probed against a fixed list of plausible state names, so a state added
    under one of those names changes the snapshot.
    """
    from protrelay.contracts import Observation
    from protrelay.execution.coordinator import Coordinator, Resource
    from protrelay.execution.worker import read_result

    candidates = [
        "complete",
        "rejected",
        "failed",
        "missing",
        "pending",
        "running",
        "terminal",
        "unknown",
        "not_submitted",
        "partial",
        "cancelled",
        "timeout",
        "paused",
        "queued",
        "submitted",
        "completed",
        "preempted",
        "held",
        "requeued",
        "intent",
    ]
    results = []
    for state in candidates:
        row = {"member_id": "m", "tool": "t", "state": state, "artifacts": [], "metadata": {}}
        try:
            read_result(row)
        except ValueError:
            continue
        results.append(state)
    attempts = []
    shard = {
        "schema_version": 1,
        "shard_id": "s",
        "tool": "colabfold",
        "protocol": {"dtype": "cpu"},
        "members": [{"member_id": "m", "spec": {}}],
        "requirements": {"size": 1, "stageable_sites": ["local"]},
    }
    from protrelay.contracts import identity

    for state in candidates:
        with tempfile.TemporaryDirectory(prefix="protrelay-states-") as scratch:
            coordinator = Coordinator(Path(scratch) / "c.sqlite")
            coordinator.register(shard)
            resource = Resource(
                "local",
                {"colabfold": {"kind": "executable", "entrypoint": "python"}},
                frozenset({identity(shard["protocol"])}),
                slots=1,
                max_size=1,
            )
            (assignment,) = coordinator.reserve([resource])
            try:
                coordinator.observe(
                    assignment.token, Observation(state, restartable=state != "not_submitted")
                )
            except ValueError as error:
                if str(error).startswith("Unknown observation"):
                    continue
                raise
            attempts.append(state)
    return {"result_states": results, "attempt_observation_states": attempts}


def vocabulary(root: Path) -> dict:
    """Document key sets of a sample written by this build, plus the accepted states."""
    import importlib.util

    def load(name):
        spec = importlib.util.spec_from_file_location(
            f"protrelay_probe_{name}", HERE / f"{name}.py"
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module

    writer, support = load("legacy_writer"), load("support")
    out = root / "vocabulary-sample"
    scratch = root / "vocabulary-root"
    scratch.mkdir()
    summary = writer.write_sample(scratch, out)
    manifest = {
        "format": 1,
        "writer": {"kind": "probe"},
        "logical_root": summary["work"],
        "files": {},
        "expected": summary["expected"],
    }
    (out / "manifest.json").write_text(json.dumps(manifest))
    return {"documents": support.document_keysets(out), "states": accepted_states()}


def bioemu2(root: Path, logical: Logical) -> dict:
    import numpy as np

    from protrelay.tools import adapter

    module = adapter("bioemu2")
    inputs = root / "inputs"
    reference = write(inputs / "bioemu2-reference.cif", "data_model\n")
    atoms = [["A", 1, "ALA", "CA", "C"]]
    chemistry = write(
        inputs / "bioemu2-mapping.json",
        json.dumps({"source_sha256": sha256(reference.read_bytes()), "atom_order": atoms}),
    )
    spec = {
        "components": [{"instance_id": "A", "kind": "protein", "value": "A", "role": "probe"}],
        "msa": {"A": str(inputs / "pair.a3m")},
        "reference_structure": str(reference),
        "chemistry_contract": str(chemistry),
        "runtime": {
            key: str(root / "bioemu2-runtime" / key)
            for key in ("source_dir", "checkpoint_path", "ccd_cache")
        },
        "model_identity": {
            "source_sha": BIOEMU2_SOURCE_SHA,
            "assets": {
                "checkpoint": {"sha256": BIOEMU2_ASSETS["checkpoint"], "size": 1},
                "config": {"sha256": BIOEMU2_ASSETS["config"], "size": 1},
            },
        },
        "profile": {
            "seeds": [123],
            "mode": "propagation",
            "lag_time_ns": 10.0,
            "trajectory_steps": 2,
            "num_steps": 5,
            "batch_size": 1,
        },
    }
    work = root / "bioemu2-run"
    inv = module.prepare(spec, work)
    bytes_ = {"bioemu2-propagation": observed(logical, work, inv)}
    roles = {"bioemu2-missing": result_record(module.collect(inv, "m"))}
    directory = Path(inv.expected["123/coordinates.npz"]).parent
    write(directory / "atoms.json", json.dumps({"atom_order": atoms}))
    write(
        directory / "physicality.json",
        json.dumps([{"frame": i, "status": "passed", "reason": None} for i in range(3)]),
    )
    for name in ("samples.xtc", "topology.cif"):
        write(directory / name, "fixture")
    write(
        Path(inv.expected["receipt"]),
        json.dumps(
            {
                "request_sha256": inv.settings["request_sha256"],
                "source_sha": BIOEMU2_SOURCE_SHA,
                "resolved_profile": inv.settings["profile"],
                "runs": [{"seed": 123, "raw_frames": 3}],
            }
        ),
    )
    np.savez(
        directory / "coordinates.npz",
        coordinates_nm=np.zeros((3, 1, 3)),
        time_ps=[0, 10000, 20000],
        reference_nm=np.zeros((1, 3)),
    )
    roles["bioemu2-complete"] = result_record(module.collect(inv, "m"))
    return {"bytes": bytes_, "roles": roles}


SCENARIOS = (
    colabfold,
    fold,
    sequence_and_stability,
    rfd4,
    bindcraft2,
    pxdesign,
    boltzgen,
    bioemu2,
)


def stage_inputs(root: Path) -> None:
    inputs = root / "inputs"
    inputs.mkdir(parents=True)
    for source in sorted((HERE / "fixtures").iterdir()):
        shutil.copyfile(source, inputs / source.name)


def lock_bytes() -> dict[str, str]:
    """SHA-256 of every packaged lock file, keyed by path below ``protrelay/tools``."""
    from importlib.resources import files

    base = files("protrelay").joinpath("tools")
    found = {}

    def walk(node, prefix):
        for child in sorted(node.iterdir(), key=lambda c: c.name):
            if child.is_dir():
                if child.name != "__pycache__":
                    walk(child, prefix + child.name + "/")
            elif "/locks/" in prefix and child.name in LOCK_FILES:
                found[prefix + child.name] = sha256(child.read_bytes())

    walk(base, "")
    return found


def driver_digests() -> dict[str, str]:
    """SHA-256 of the BoltzGen driver sources read from the installed package."""
    from importlib.resources import files

    package = files("protrelay").joinpath("tools/design/boltzgen")
    return {name: sha256(package.joinpath(name).read_bytes()) for name in BOLTZGEN_DRIVERS}


def versions() -> dict[str, str]:
    import gemmi
    import numpy

    return {"gemmi": gemmi.__version__, "numpy": numpy.__version__}


def observe(root: Path | None = None) -> dict:
    """Run every scenario below ``root`` and return the combined observation."""
    own = root is None
    root = Path(tempfile.mkdtemp(prefix="protrelay-compat-")) if own else Path(root)
    try:
        if root.exists() and any(root.iterdir()):
            raise FileExistsError(f"The fixture root must be empty: {root}")
        root.mkdir(parents=True, exist_ok=True)
        stage_inputs(root)
        logical = Logical(root)
        result = {"bytes": {}, "roles": {}}
        for scenario in SCENARIOS:
            part = scenario(root, logical)
            result["bytes"].update(part["bytes"])
            result["roles"].update(part["roles"])
        result["vocabulary"] = vocabulary(root)
        result["locks"] = lock_bytes()
        result["drivers"] = driver_digests()
        result["versions"] = versions()
        import protrelay

        result["package"] = str(Path(protrelay.__file__).resolve().parent)
        return result
    finally:
        if own:
            shutil.rmtree(root, ignore_errors=True)


def unpack(wheel: Path, expected: str | None = None) -> Path:
    """Unpack a wheel below a fresh temporary directory and return the import root."""
    import zipfile

    digest = sha256(Path(wheel).read_bytes())
    if expected is not None and digest != expected:
        raise SystemExit(f"{wheel} is not the pinned wheel (sha256 {digest})")
    site = Path(tempfile.mkdtemp(prefix="protrelay-wheel-"))
    with zipfile.ZipFile(wheel) as archive:
        archive.extractall(site)
    return site


def run_observation(site: Path | None, root: Path | None = None) -> dict:
    """Observe one build in a fresh process, below ``root`` when given."""
    scratch = Path(tempfile.mkdtemp(prefix="protrelay-compat-")) if root is None else Path(root)
    try:
        command = [sys.executable, str(Path(__file__).resolve()), "observe"]
        if site is not None:
            command += ["--site", str(site)]
        out = subprocess.run(
            [*command, "--root", str(scratch / "fixture")],
            check=True,
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONHASHSEED": "0"},
        ).stdout
    finally:
        if root is None:
            shutil.rmtree(scratch, ignore_errors=True)
    return json.loads(out)


def leaves(value, prefix=""):
    if isinstance(value, dict):
        for key in sorted(value):
            yield from leaves(value[key], f"{prefix}/{key}")
    else:
        yield prefix, value


def differences(legacy: dict, candidate: dict) -> dict:
    a, b = dict(leaves(legacy)), dict(leaves(candidate))
    return {
        path: {"legacy": a.get(path), "candidate": b.get(path)}
        for path in sorted(a.keys() | b.keys())
        if a.get(path) != b.get(path)
    }


def declared_but_not_emitted(roles: dict) -> dict:
    """The F-04 fact: receipt output_artifact_roles against the roles the adapter emits."""
    found = {}
    for name, record in sorted(roles.items()):
        if "receipt_output_artifact_roles" in record:
            declared = record["receipt_output_artifact_roles"]
            found[name] = {
                "declared": declared,
                "emitted": record["roles"],
                "declared_not_emitted": sorted(set(declared.values()) - set(record["roles"])),
            }
    return found


def merge(legacy: dict, candidate: dict, baselines: dict) -> tuple[dict, dict]:
    """Build the committed byte and vocabulary documents from two observations."""
    keep = ("bytes", "locks", "drivers")
    frozen = {
        "format": 1,
        "baselines": baselines,
        "environment": candidate["versions"],
        "legacy_differences": {key: differences(legacy[key], candidate[key]) for key in keep},
        **{key: candidate[key] for key in keep},
    }
    vocabulary = {
        "format": 1,
        "baselines": baselines,
        "legacy_differences": {
            "roles": differences(legacy["roles"], candidate["roles"]),
            "vocabulary": differences(legacy["vocabulary"], candidate["vocabulary"]),
        },
        "roles": candidate["roles"],
        "documents": candidate["vocabulary"]["documents"],
        "states": candidate["vocabulary"]["states"],
        "known_discrepancies": {"F-04": declared_but_not_emitted(candidate["roles"])},
    }
    return frozen, vocabulary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=("observe", "freeze"))
    parser.add_argument("--site", help="directory holding the protrelay package to import first")
    parser.add_argument("--root", help="fixture root; defaults to a fresh temporary directory")
    parser.add_argument("--legacy-wheel", help="the pinned 75cc0f72 wheel (freeze)")
    parser.add_argument(
        "--candidate-wheel", help="wheel of the candidate; default is the installed one"
    )
    parser.add_argument("--bytes-output", default=str(HERE / "frozen_bytes.json"))
    parser.add_argument("--vocabulary-output", default=str(HERE / "vocabulary.json"))
    args = parser.parse_args(argv)
    if args.command == "observe":
        if args.site:
            sys.path.insert(0, args.site)
        print(json.dumps(observe(args.root), indent=1, sort_keys=True))
        return
    if not args.legacy_wheel:
        parser.error("freeze needs --legacy-wheel")
    legacy_site = unpack(Path(args.legacy_wheel), LEGACY_WHEEL_SHA256)
    baselines = {
        "legacy": {"source_sha": LEGACY_SOURCE_SHA, "wheel_sha256": LEGACY_WHEEL_SHA256},
        "candidate": {
            "source_sha": CANDIDATE_SOURCE_SHA,
            "wheel_sha256": CANDIDATE_WHEEL_SHA256,
        },
    }
    candidate_site = None
    if args.candidate_wheel:
        candidate_site = unpack(Path(args.candidate_wheel), CANDIDATE_WHEEL_SHA256)
    try:
        # Both builds run in turn at the same real path.
        root = Path(tempfile.mkdtemp(prefix="protrelay-freeze-")) / "fixture"
        legacy = run_observation(legacy_site, root)
        shutil.rmtree(root)
        candidate = run_observation(candidate_site, root)
    finally:
        shutil.rmtree(root.parent, ignore_errors=True)
        shutil.rmtree(legacy_site, ignore_errors=True)
        if candidate_site:
            shutil.rmtree(candidate_site, ignore_errors=True)
    frozen, vocabulary = merge(legacy, candidate, baselines)
    for path, document in ((args.bytes_output, frozen), (args.vocabulary_output, vocabulary)):
        Path(path).write_text(json.dumps(document, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()

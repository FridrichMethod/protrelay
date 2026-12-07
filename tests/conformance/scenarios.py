"""CPU specifications and synthetic producer files for the adapter matrix."""

import csv
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import gemmi
import numpy as np

from protrelay import revisions

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "adapters"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write(path: Path, data: bytes | str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.encode() if isinstance(data, str) else data)
    return path


def write_json(path: Path, value) -> Path:
    return write(Path(path), json.dumps(value))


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
    fold_cif(Path(expected[prefix + "structure"]))
    summary = {"pair_chains_iptm": {str(i): {str(j): 0.2 for j in range(4)} for i in range(4)}}
    write(Path(expected[prefix + "confidence"]), json.dumps(summary))
    np.savez(expected[prefix + "plddt"], plddt=np.full(4, 0.8))
    np.savez(expected[prefix + "pae"], pae=np.full((4, 4), 2.5))


def esmfold2_files(expected: dict, prefix: str = "") -> None:
    """Native structure, chain-info sidecar and arrays of one ESMFold2 draw."""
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


def design_cif(path: Path, *, annotations: bool = False, binder: str | None = None) -> Path:
    """Write a one-chain, one-residue native design structure.

    The chain is ``X`` with one ALA residue. ``annotations`` adds the RFD4 component column and
    ``binder`` the BindCraft2 binder-chain item.
    """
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


def colabfold(root: Path, adapter) -> None:
    module = adapter("colabfold")
    a3m = root / "inputs" / "a.a3m"
    pair = root / "inputs" / "pair.a3m"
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
        if name == "colabfold-query-only":
            # Run the packaged CPU driver the way a worker does, then collect.
            subprocess.run(
                [sys.executable, "-I", inv.argv[0], inv.argv[1]],
                cwd=inv.cwd,
                check=True,
                capture_output=True,
            )
            module.collect(inv, "m")
    missing = module.prepare(
        {"mode": "query-only", "chains": [{"id": "A", "sequence": "AGT"}]},
        root / "colabfold-missing",
    )
    module.collect(missing, "m")


def fold(root: Path, adapter) -> None:
    a3m = root / "inputs" / "pair.a3m"
    protein_a = {"components": molecule()["components"][:1]}
    for tool in ("opendde", "protenix", "boltz", "esmfold2-fast", "esmfold2-full"):
        module = adapter(tool)
        work = root / f"{tool}-complex"
        inv = module.prepare({"molecule": molecule(), "seed": 23}, work)
        if tool == "boltz":
            boltz_files(inv.expected)
        elif tool.startswith("esmfold2"):
            esmfold2_files(inv.expected)
        else:
            fold_sidecars(inv.expected)
        module.collect(inv, "m")
        if tool != "esmfold2-fast":
            work = root / f"{tool}-msa"
            module.prepare(
                {"molecule": protein_a, "msa": {"A": {"unpaired": str(a3m)}}, "seed": 5},
                work,
            )
    esm = adapter("esmfold2-full")
    inv = esm.prepare({"molecule": molecule(), "seed": 3}, root / "esmfold2-invalid")
    marker = Path(inv.expected["structure"]).with_name("invalid.json")
    write(marker, json.dumps({"status": "invalid_confidence"}))
    esm.collect(inv, "m")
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
    for draw in range(2):
        boltz_files(inv.expected, f"draw_{draw}_")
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
    esm.collect(esm_draws, "m")
    boltz.collect(inv, "m")


def sequence_and_stability(root: Path, adapter) -> None:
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
        seed = inv.settings["requested"]["seed"]
        for path, group in zip(inv.expected.values(), inv.settings["groups"], strict=True):
            records = [f">monomer, seed={seed + group['seed_offset']}\nA\n"]
            for i in range(1, group["count"] * group["batches"] + 1):
                records.append(f">monomer, id={i}, seed={seed + group['seed_offset']}\nA\n")
            write(Path(path), "".join(records))
        ligandmpnn.collect(inv, "m")
    for tool, model in (("esm3dg", "esm3"), ("saprotdg", "saprot")):
        module = adapter(tool)
        work = root / f"{tool}-stability"
        inv = module.prepare(
            {
                "structure": str(backbone),
                "variant": tool,
                "weights": str(root / "weights"),
                "cache": str(root / "cache"),
                "chain": "A",
                "foldseek": str(root / "foldseek"),
            },
            work,
        )
        digest = sha256(backbone.read_bytes())
        write(
            Path(inv.expected["score"]),
            json.dumps(
                {
                    "model": model,
                    "variant": "augmented",
                    "chain": "A",
                    "dg": 2,
                    "dg_std": 1,
                    "units": "kcal/mol",
                    "n_ensemble": 3,
                    "checkpoint_predictions": [1, 2, 3],
                    "consumed": {"structure": {"sha256": digest}},
                }
            ),
        )
        module.collect(inv, "m")


def rfd4(root: Path, adapter) -> None:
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
    module.collect(inv, "first")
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
    module.collect(inv, "first")
    module.collect(inv, "second")
    rfd4_contract(root, module, template)


def rfd4_contract(root: Path, module, template: Path) -> None:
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
    module.collect(inv, "c")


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
            "assets": {"af": {"path": "/af/example.npz", "sha256": "a" * 64, "size": 5}},
        },
    }
    if endpoint:
        spec["endpoint"] = endpoint
    return spec


def bindcraft2_campaign(root: Path, module, name: str, endpoint: str, *, terminated="", ranked=0):
    """Native campaign files of one bounded trajectory, collected as member ``m``."""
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
    module.collect(inv, "m")


def bindcraft2(root: Path, adapter) -> None:
    module = adapter("bindcraft2")
    work = root / "bindcraft2-run"
    inv = module.prepare(bindcraft2_spec(root), work)
    module.collect(inv, "m")
    bindcraft2_campaign(root, module, "bindcraft2-generation", "generation")
    bindcraft2_campaign(root, module, "bindcraft2-ranked", "ranked", ranked=2)
    bindcraft2_campaign(root, module, "bindcraft2-rejected", "generation", terminated="clash")
    failed = module.prepare(bindcraft2_spec(root), root / "bindcraft2-failed")
    write_json(failed.expected["receipt"], {"native_exit_code": 1, "error": "native failure"})
    module.collect(failed, "m")


def pxdesign(root: Path, adapter) -> None:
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
    native = Path(inv.expected["native"]) / "sample.cif"
    native.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(root / "inputs" / "pxdesign_native.cif", native)
    module.collect(inv, "p")


def boltzgen(root: Path, adapter) -> None:
    module = adapter("boltzgen")
    assets = {}
    for role in ("checkpoint", "folding_checkpoint", "moldir"):
        path = write(root / "boltzgen-assets" / role, role.encode())
        assets[role] = {"path": str(path), "sha256": sha256(role.encode()), "size": len(role)}
    runtime = {
        "assets": assets,
        **{role: record["path"] for role, record in assets.items()},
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
    work = root / "boltzgen-controls"
    inv = module.prepare(spec, work)
    work = root / "boltzgen-plain"
    inv_plain = module.prepare({k: v for k, v in spec.items() if k != "controls"}, work)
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
        "design_checkpoint": runtime["checkpoint"],
        "resolved_assets": [runtime[role] for role in assets],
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
        module.collect(prepared, "d")


def bioemu2(root: Path, adapter) -> None:
    module = adapter("bioemu2")
    revision = revisions.lock("bioemu2").sole()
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
            "source_sha": revision.sha,
            "assets": {
                "checkpoint": {"sha256": revision.artifact("checkpoint.ckpt")["sha256"], "size": 1},
                "config": {"sha256": revision.artifact("config.yaml")["sha256"], "size": 1},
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
    module.collect(inv, "m")
    directory = Path(inv.expected["123/coordinates.npz"]).parent
    write(directory / "atoms.json", json.dumps({"atom_order": atoms}))
    write(
        directory / "physicality.json",
        json.dumps([{"frame": i, "status": "passed", "reason": None} for i in range(3)]),
    )
    for name in ("samples.xtc", "topology.cif"):
        write(directory / name, "fixture")
    profile = json.loads(Path(inv.settings["request"]).read_text())["profile"]
    write(
        Path(inv.expected["receipt"]),
        json.dumps(
            {
                "request_sha256": inv.settings["request_sha256"],
                "source_sha": revision.sha,
                "resolved_profile": profile,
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
    module.collect(inv, "m")


def run(root: Path, adapter) -> None:
    shutil.copytree(FIXTURES, root / "inputs")
    for scenario in (
        colabfold,
        fold,
        sequence_and_stability,
        rfd4,
        bindcraft2,
        pxdesign,
        boltzgen,
        bioemu2,
    ):
        scenario(root, adapter)

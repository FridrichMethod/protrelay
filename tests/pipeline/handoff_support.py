"""Stand-in native outputs for the handoff chain: LigandMPNN FASTA, fold files and scores.

Every writer produces the files a native tool leaves in the paths the adapter's `prepare`
expects, from the invocation alone, so the real adapter `collect` reads them. No model runs:
the numbers are constants chosen so that the readers' consistency checks pass. Fixture evidence
for the connections between stages only.
"""

import hashlib
import json
import math
import statistics
from pathlib import Path

import numpy as np

from protrelay.contracts import Component, Molecule
from protrelay.tools.sequence import ligandmpnn

ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
THREE = {
    "A": "ALA",
    "C": "CYS",
    "D": "ASP",
    "E": "GLU",
    "F": "PHE",
    "G": "GLY",
    "H": "HIS",
    "I": "ILE",
    "K": "LYS",
    "L": "LEU",
    "M": "MET",
    "N": "ASN",
    "P": "PRO",
    "Q": "GLN",
    "R": "ARG",
    "S": "SER",
    "T": "THR",
    "V": "VAL",
    "W": "TRP",
    "Y": "TYR",
}
FOLDS = ("boltz", "opendde", "protenix", "esmfold2-full")
STABILITY = ("esm3dg", "saprotdg")
SEED = 111
PLAN = [
    {"count": 2, "temperature": 0.1, "seed_offset": 0},
    {"count": 1, "temperature": 0.3, "seed_offset": 1},
]


def record(path):
    """The asset record of a file, or of a path no stand-in reads (size 0, zero digest)."""
    path = Path(path)
    if not path.is_file():
        return {"path": str(path), "sha256": "0" * 64, "size": 0}
    return {
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "size": path.stat().st_size,
    }


def esmfold2_full_runtime(root):
    """Materialize the MSA-capable folding config and its separate ESMC fixture snapshot."""
    assets = {}
    for name, config in (("full", {"msa_encoder": {"enabled": True}}), ("esmc", {})):
        snapshot = root / name
        snapshot.mkdir(parents=True, exist_ok=True)
        config_path = snapshot / "config.json"
        config_path.write_text(json.dumps(config))
        weights = snapshot / "model.safetensors"
        weights.write_bytes(f"{name} fixture weights".encode("ascii"))
        assets[f"{name}/config.json"] = record(config_path)
        assets[f"{name}/model.safetensors"] = record(weights)
    return {
        "model_snapshot": str(root / "full"),
        "esmc_snapshot": str(root / "esmc"),
        "assets": assets,
    }


def designed_sequence(group, draw_id, chain_index, length):
    """The sequence the stand-in LigandMPNN writes for a designed chain of one draw."""
    return "".join(
        ALPHABET[(7 * group + 3 * draw_id + 5 * i + chain_index) % 20] for i in range(length)
    )


def write_fasta(invocation):
    """One FASTA per group of the call: the native record, then `count * batches` draws."""
    record = ligandmpnn.read_conversion(invocation)
    order = record.conversion.fasta_chain_order
    native = dict(record.conversion.chain_sequences)
    designed = [item["pdb"] for item in record.selectors["chains_to_design"]]
    stem = Path(record.output["file"]).stem
    for group, (path, plan) in enumerate(
        zip(invocation.expected.values(), invocation.settings["groups"], strict=True)
    ):
        seed = invocation.settings["requested"]["seed"] + plan["seed_offset"]
        base = f"{stem}, T={plan['temperature']}, seed={seed}"
        lines = [f">{base}, num_res=8", ":".join(native[c] for c in order)]
        for draw_id in range(1, plan["count"] * plan["batches"] + 1):
            chains = [
                designed_sequence(group, draw_id, i, len(native[c])) if c in designed else native[c]
                for i, c in enumerate(order)
            ]
            lines += [f">{stem}, id={draw_id}, T={plan['temperature']}, seed={seed}, x=1"]
            lines += [":".join(chains)]
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("\n".join(lines) + "\n")


def _components(invocation):
    return invocation.settings["molecule"]["components"]


def _tokens(components):
    """Residues of each protein and the single atom of each ligand: one token per entry."""
    rows = []
    for index, component in enumerate(components):
        if component["kind"] == "protein":
            for number, letter in enumerate(component["value"], 1):
                rows.append((index, component["instance_id"], number, THREE[letter], "CA", "C"))
        else:
            name = component["value"]
            rows.append((index, component["instance_id"], 1, name, name, name.title()))
    return rows


def write_cif(path, components, plddt=0.8):
    rows = _tokens(components)
    lines = [
        "data_stand_in",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.auth_asym_id",
        "_atom_site.auth_seq_id",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.B_iso_or_equiv",
    ]
    for serial, (index, chain, number, name, atom, element) in enumerate(rows, 1):
        group = "ATOM" if components[index]["kind"] == "protein" else "HETATM"
        x, y = 3.8 * number, 10.0 * index
        lines.append(
            f"{group} {serial} {element} {atom} {name} {chain} {chain} {number} "
            f"{x:.3f} {y:.3f} 0.000 {plddt * 100:.2f}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return rows


def _pairs(count, value):
    return {str(i): {str(j): value for j in range(count)} for i in range(count)}


def write_fold(invocation):
    """The native files of a one-draw fold of the molecule the invocation was prepared for."""
    components = _components(invocation)
    expected = {k: Path(v) for k, v in invocation.expected.items()}
    rows = write_cif(expected["structure"], components)
    count, chains = len(rows), len(components)
    asym = [row[0] for row in rows]
    pae = np.full((count, count), 2.0)
    tool = invocation.tool
    if tool in ("opendde", "protenix"):
        expected["full_confidence"].write_text(
            json.dumps(
                {
                    "atom_to_token_idx": list(range(count)),
                    "token_asym_id": asym,
                    "atom_plddt": [0.8] * count,
                    "token_pair_pae": pae.tolist(),
                    "token_has_frame": [components[row[0]]["kind"] == "protein" for row in rows],
                }
            )
        )
        expected["confidence"].write_text(
            json.dumps({"chain_pair_iptm": np.full((chains, chains), 0.5).tolist()})
        )
    elif tool == "boltz":
        expected["confidence"].write_text(json.dumps({"pair_chains_iptm": _pairs(chains, 0.5)}))
        np.savez(expected["plddt"], plddt=np.full(count, 0.8))
        np.savez(expected["pae"], pae=pae)
    elif tool.startswith("esmfold2"):
        tokens = [
            {
                "chain": chain,
                "role": components[index]["role"],
                "polymer": "protein" if components[index]["kind"] == "protein" else "ion",
                "residue": number,
                "ccd": name,
                "native_token_index": position,
                "native_asym_id": index,
                "atom_start": position,
                "atom_count": 1,
            }
            for position, (index, chain, number, name, _, _) in enumerate(rows)
        ]
        expected["confidence"].write_text(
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
            )
        )
        np.savez(expected["confidence_arrays"], plddt=np.full(count, 0.8), pae=pae)
    else:
        raise ValueError(f"No stand-in native files for {tool}")


def write_score(invocation):
    settings = invocation.settings
    values = [1.0, 2.0, 3.0]
    record = {
        "model": settings["model"]["name"],
        "variant": settings["requested"]["ensemble"],
        "chain": settings["scoring"]["chain"],
        "dg": statistics.mean(values),
        "dg_std": statistics.stdev(values),
        "units": "kcal/mol",
        "n_ensemble": 3,
        "checkpoint_predictions": values,
        "consumed": {"structure": {"sha256": settings["structure_sha256"]}},
    }
    assert math.isfinite(record["dg"])
    path = Path(invocation.expected["score"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record))


def native_stub(invocation):
    """Write what the native tool of `invocation` would have left behind."""
    if invocation.tool == "ligandmpnn":
        write_fasta(invocation)
    elif invocation.tool in FOLDS:
        write_fold(invocation)
    elif invocation.tool in STABILITY:
        write_score(invocation)
    else:
        raise ValueError(f"No stand-in native output for {invocation.tool}")


def binder_target(binder="GGGG", target="SLVT"):
    """The molecule a consumer builds for a binder A, a target B and one magnesium."""
    return Molecule(
        (
            Component("A", "protein", binder, "binder"),
            Component("B", "protein", target, "target"),
            Component("M", "ligand", "MG", "cofactor"),
        )
    )

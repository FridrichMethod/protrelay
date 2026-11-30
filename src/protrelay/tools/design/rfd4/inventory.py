"""Inventory authored atom identities and chemistry before native conversion."""

from pathlib import Path
from typing import Any
import math
import re

import gemmi

from protrelay.contracts import file_digest


def cif_block(path: Path) -> gemmi.cif.Block:
    """Read one textual CIF, preserving all authored loops instead of rewriting atoms."""
    if not any(
        str(path).endswith(suffix)
        for suffix in (".cif", ".mmcif", ".cif.gz", ".mmcif.gz")
    ):
        raise ValueError(
            "RFD4 requires a chemistry-bearing CIF, not the old PDB/RFD3 dialect"
        )
    return gemmi.cif.read(str(path)).sole_block()


def source_inventory(path: Path) -> dict[str, Any]:  # ruff: ignore[complex-structure]
    """Inventory source atoms and raw charges; unknown charges remain explicitly unknown."""
    block = cif_block(path)
    table = block.get_mmcif_category("_atom_site.")
    fields = (
        "label_asym_id",
        "label_seq_id",
        "auth_asym_id",
        "auth_seq_id",
        "label_atom_id",
        "label_comp_id",
        "type_symbol",
        "Cartn_x",
        "Cartn_y",
        "Cartn_z",
    )
    if not table or any(field not in table for field in fields):
        raise ValueError(
            "RFD4 source requires an explicit atom_site author/label inventory"
        )
    raw_table = block.get_mmcif_category("_atom_site.", raw=True)
    used_chains = {
        str(value)
        for value in table["label_asym_id"]
        if value and re.fullmatch(r"[A-Za-z]+", str(value))
    }
    missing_chains: dict[str, str] = {}
    for author, label in zip(
        table["auth_asym_id"], table["label_asym_id"], strict=True
    ):
        if (
            label and re.fullmatch(r"[A-Za-z]+", str(label))
        ) or author in missing_chains:
            continue
        candidate = str(author)
        if not re.fullmatch(r"[A-Za-z]+", candidate) or candidate in used_chains:
            raise ValueError(
                "Missing label asym ID requires an unambiguous alphabetic author chain"
            )
        missing_chains[author] = candidate
        used_chains.add(candidate)
    atoms: list[dict[str, Any]] = []
    residues: dict[tuple, dict] = {}
    seen: set[tuple] = set()
    for i in range(len(table["label_atom_id"])):
        raw = {key: values[i] for key, values in table.items()}
        if raw.get("label_alt_id") or raw.get("pdbx_PDB_model_num", "1") != "1":
            raise ValueError(
                "RFD4 source requires one explicit model and no alternate atoms"
            )
        coord = [float(raw[field]) for field in ("Cartn_x", "Cartn_y", "Cartn_z")]
        if (
            not all(math.isfinite(value) for value in coord)
            or float(raw.get("occupancy") or 0) <= 0
        ):
            raise ValueError("RFD4 source atoms require finite occupied coordinates")
        label_chain = str(raw["label_asym_id"])
        if not re.fullmatch(r"[A-Za-z]+", label_chain) or not raw["label_asym_id"]:
            label_chain = missing_chains[raw["auth_asym_id"]]
        if not re.fullmatch(r"[A-Za-z]+", label_chain):
            raise ValueError(
                "RFD4 chain selector cannot encode this label asym identifier"
            )
        author = str(raw["auth_seq_id"]) + str(raw.get("pdbx_PDB_ins_code") or "")
        label = int(raw["label_seq_id"]) if raw["label_seq_id"] else None
        residue = {
            "label_chain": label_chain,
            "label_seq_id": label,
            "raw_label_chain": raw_table["label_asym_id"][i],
            "raw_label_seq_id": raw_table["label_seq_id"][i],
            "author_chain": raw["auth_asym_id"],
            "author_seq_id": raw["auth_seq_id"],
            "raw_insertion_code": raw_table.get(
                "pdbx_PDB_ins_code", ["?"] * len(table["label_atom_id"])
            )[i],
            "author_residue": author,
            "residue_name": raw["label_comp_id"],
            "native_residue_id": label
            if label is not None
            else int(raw["auth_seq_id"]),
        }
        key = (label_chain, raw["auth_asym_id"], author)
        if key in residues and residues[key] != residue:
            raise ValueError("Ambiguous author/label residue map")
        residues[key] = residue
        atom_key = (*key, raw["label_atom_id"])
        if atom_key in seen:
            raise ValueError("Duplicate source atom identity")
        seen.add(atom_key)
        atoms.append(
            {
                **residue,
                "atom_name": raw["label_atom_id"],
                "element": raw["type_symbol"],
                "coord": coord,
                "formal_charge": raw.get("pdbx_formal_charge") or None,
                "raw_formal_charge": raw_table.get(
                    "pdbx_formal_charge", ["?"] * len(table["label_atom_id"])
                )[i],
            }
        )
    for chain in sorted({r["label_chain"] for r in residues.values()}):
        rows = [r for r in residues.values() if r["label_chain"] == chain]
        polymer = [
            gemmi.find_tabulated_residue(r["residue_name"]).is_amino_acid()
            for r in rows
        ]
        if any(polymer) and not all(polymer):
            raise ValueError(
                "Native label chain cannot mix protein and nonpolymer residues"
            )
        labels = [r["label_seq_id"] for r in rows]
        if all(polymer):
            if any(value is None for value in labels) and not all(
                value is None for value in labels
            ):
                raise ValueError(
                    "Partially missing polymer label sequence IDs are ambiguous"
                )
            if all(value is None for value in labels):
                for index, row in enumerate(rows, 1):
                    row["label_seq_id"] = row["native_residue_id"] = index
        elif any(value is not None for value in labels):
            raise ValueError(
                "Standalone nonpolymer CCD must not have a polymer label sequence ID"
            )
    residue_lookup = {
        (r["author_chain"], r["author_residue"]): r for r in residues.values()
    }
    for atom in atoms:
        atom.update(residue_lookup[atom["author_chain"], atom["author_residue"]])
    categories = {
        name: block.get_mmcif_category(name)
        for name in ("_chem_comp_atom.", "_chem_comp_bond.", "_struct_conn.")
    }
    return {
        "schema": "rfd4-source-atom-inventory-v1",
        "source": {"path": str(path), "sha256": file_digest(path)},
        "atoms": atoms,
        "residues": list(residues.values()),
        "authored_chemistry": categories,
        "unknown_formal_charge_count": sum(
            atom["formal_charge"] is None for atom in atoms
        ),
    }

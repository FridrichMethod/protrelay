"""Validated confidence arrays with native instance and residue ordering."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gemmi
import numpy as np


@dataclass(frozen=True)
class NativeConfidence:
    """Native arrays in a verified, explicit token order; pLDDT units are 0-1."""

    tokens: list[dict[str, Any]]
    pae: np.ndarray | None
    plddt: np.ndarray
    pair_iptm: dict[str, dict[str, float]]
    summary: dict[str, Any]
    schema: str
    has_frame: np.ndarray | None = None


@dataclass(frozen=True)
class PairwiseNativeConfidence(NativeConfidence):
    """Native schemas which require a complete verified PAE matrix."""

    pae: np.ndarray


def _json(path: Path) -> dict[str, Any]:
    result = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise ValueError(f"Expected confidence object: {path}")
    json.dumps(result, allow_nan=False)
    return result


def _column(block: Any, name: str, *, fallback: str | None = None) -> list[str]:
    values = list(block.find_values("_atom_site." + name))
    if not values and fallback:
        values = list(block.find_values("_atom_site." + fallback))
    return [gemmi.cif.as_string(v) for v in values]


def _atoms(path: Path, roles: Mapping[str, str]) -> list[dict[str, Any]]:
    # CIF atom_site order is retained; rebuilding order through chain iteration can
    # invalidate Protenix atom_to_token_idx. Native PDB exports are not sufficient.
    if path.suffix.lower() not in {".cif", ".mmcif"}:
        raise ValueError("Native confidence requires the original, unmodified mmCIF")
    block = gemmi.cif.read_file(str(path)).sole_block()
    columns = {
        "chain": _column(block, "auth_asym_id", fallback="label_asym_id"),
        "label_chain": _column(block, "label_asym_id"),
        "residue": _column(block, "auth_seq_id", fallback="label_seq_id"),
        "resname": _column(block, "label_comp_id", fallback="auth_comp_id"),
        "atom": _column(block, "label_atom_id", fallback="auth_atom_id"),
        "b_factor": _column(block, "B_iso_or_equiv"),
        "element": _column(block, "type_symbol"),
    }
    length = len(columns["atom"])
    if not length or any(len(v) != length for v in columns.values()):
        raise ValueError("Incomplete native atom_site confidence/identity columns")
    xyz = np.asarray(
        [_column(block, axis) for axis in ("Cartn_x", "Cartn_y", "Cartn_z")],
        dtype=float,
    )
    if xyz.shape != (3, length) or not np.isfinite(xyz).all():
        raise ValueError("Native coordinates must be finite for each atom")
    insertions = _column(block, "pdbx_PDB_ins_code") or [""] * length
    models = _column(block, "pdbx_PDB_model_num") or ["1"] * length
    if len(insertions) != length or len(models) != length or len(set(models)) != 1:
        raise ValueError("Native confidence requires one complete atom_site model")
    role_by_chain = {chain: role for role, chain in roles.items()}
    atoms = []
    for i in range(length):
        record: dict[str, Any] = {key: values[i] for key, values in columns.items()}
        insertion = insertions[i] if insertions[i] not in {"", ".", "?"} else ""
        record["residue"] += insertion
        record["b_factor"] = float(record["b_factor"])
        info = gemmi.find_tabulated_residue(record["resname"])
        protein = info.is_amino_acid()
        if protein and record["chain"] not in role_by_chain:
            raise ValueError("Unassigned protein chain in native confidence")
        if protein and not record["residue"]:
            raise ValueError("Protein token lacks an author residue identifier")
        record["polymer"] = "protein" if protein else "ligand"
        if record["resname"] == "MG":
            record["polymer"] = "ion"
        record["role"] = role_by_chain.get(record["chain"])
        atoms.append(record)
    return atoms


def _token(atom: Mapping[str, Any]) -> dict[str, Any]:
    keys = ("chain", "label_chain", "residue", "resname", "polymer", "role")
    result = {key: atom[key] for key in keys}
    if atom["polymer"] != "protein":
        result["atom"] = atom["atom"]
        result["element"] = atom["element"]
    return result


def _arrays(pae: Any, plddt: Any, count: int) -> tuple[np.ndarray, np.ndarray]:
    errors, confidence = np.asarray(pae, dtype=float), np.asarray(plddt, dtype=float)
    if errors.shape != (count, count) or confidence.shape != (count,):
        raise ValueError(
            "Native PAE/pLDDT dimensions do not match the complete token map"
        )
    if not np.isfinite(errors).all() or (errors < 0).any():
        raise ValueError("Native PAE must be finite, nonnegative Angstroms")
    if not np.isfinite(confidence).all() or ((confidence < 0) | (confidence > 1)).any():
        raise ValueError("Native pLDDT must be finite in declared units 0-1")
    return errors, confidence


def _score(value: Any) -> float:
    result = float(value)
    if isinstance(value, bool) or not np.isfinite(result) or not 0 <= result <= 1:
        raise ValueError("Native pair ipTM outside 0-1")
    return result

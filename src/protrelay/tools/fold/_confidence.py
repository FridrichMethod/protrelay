"""Validated confidence arrays with native instance and residue ordering."""

from __future__ import annotations

import json
import numbers
from collections.abc import Mapping
from dataclasses import dataclass, field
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
    number = isinstance(value, numbers.Real) and not isinstance(value, bool)
    result = float(value) if number else float("nan")
    if not np.isfinite(result) or not 0 <= result <= 1:
        raise ValueError("Native pair ipTM must be a number in 0-1")
    return result


PRESENT = "present"
ABSENT = "absent"
UNAVAILABLE = "unavailable"
UNKNOWN = "unknown"
# Where a model name or a revision of a reading comes from: what the worker observed of the
# run (the checkout HEAD), what the binding declared and the worker recorded (the model
# name), the caller's statement, or nowhere.
OBSERVED = "observed"
BINDING = "binding"
DECLARED = "declared"

# What each native layout reports as pLDDT per token. A native token value is the
# representative-atom score the model emits for the token; an atom mean averages the
# per-atom scores of the atoms in the token. The two are not interchangeable.
PLDDT_DEFINITIONS = {
    "boltz-native-v1": "native_token",
    "esmfold2-native-chaininfo-v1": "native_token",
    "protenix-full-native-v1": "atom_mean",
    "opendde-native-atom-plddt-v1": "atom_mean",
}
# Layouts whose native files define no PAE (OpenDDE PDE is a different quantity).
_LAYOUTS_WITHOUT_PAE = frozenset({"opendde-native-atom-plddt-v1"})
_LAYOUTS_WITH_FRAMES = frozenset({"protenix-full-native-v1"})


@dataclass(frozen=True)
class ConfidenceReading:
    """Native confidence of one draw together with the evidence that defines it.

    Availability fields take one of three values. present: values were read and
    validated. absent: the layout defines the quantity but the native files lack it.
    unavailable: the layout does not define it, or reading it needs an axis map or
    field that is not supplied. Global ipTM and pTM are present only when the native
    summary carries a valid score and unavailable otherwise. A field that evidence
    does not establish is the string "unknown" (or None for optional identifiers).

    `model_basis` and `revision_basis` say where `model` and `revision` come from:
    "observed" for what the worker checked (the checkout revision), "binding" for the
    declaration of the binding that the worker recorded (the model name), "declared" for a
    value the caller stated without such a record, "unknown" when there is none.
    """

    native: NativeConfidence
    producer: str
    variant: str
    model: str | None
    revision: str | None
    layout: str
    plddt_definition: str
    plddt_scale: str
    pae_unit: str | None
    pae_availability: str
    pair_iptm_availability: str
    frame_availability: str
    global_iptm: float | None
    global_iptm_availability: str
    global_ptm: float | None
    global_ptm_availability: str
    draw: int | None = None
    native_rank: int | None = None
    result_state: str | None = None
    group_digest: str | None = None
    addressing: str = UNKNOWN
    instances: Mapping[str, str] = field(default_factory=dict)
    model_basis: str = UNKNOWN
    revision_basis: str = UNKNOWN
    checkpoint_sha256: str | None = None
    checkpoint_basis: str = UNKNOWN


def _global_score(summary: Mapping[str, Any], key: str) -> float | None:
    value = summary.get(key)
    if value is None:
        return None
    try:
        return _score(value)
    except (TypeError, ValueError):
        raise ValueError(f"Native global {key} must be a number in 0-1") from None


def describe_confidence(
    native: NativeConfidence,
    *,
    producer: str | None = None,
    variant: str | None = None,
    model: str | None = None,
    revision: str | None = None,
) -> ConfidenceReading:
    """Describe confidence from a per-format reader without identity or digest evidence.

    The layout, pLDDT definition, PAE availability and global scores follow from the
    native object itself. The producer, variant, model and revision are never guessed
    from the layout: OpenDDE and Protenix share one layout, so unless they are given
    the producer is "unknown". No draw, state or artifact digest is implied.
    """
    layout = native.schema
    iptm, ptm = (_global_score(native.summary, key) for key in ("iptm", "ptm"))
    if native.pae is not None:
        pae = PRESENT
    else:
        pae = UNAVAILABLE if layout in _LAYOUTS_WITHOUT_PAE else ABSENT
    if native.has_frame is not None:
        frame = PRESENT
    else:
        frame = ABSENT if layout in _LAYOUTS_WITH_FRAMES else UNAVAILABLE
    return ConfidenceReading(
        native=native,
        producer=producer or UNKNOWN,
        variant=variant or UNKNOWN,
        model=model,
        revision=revision,
        model_basis=UNKNOWN if model is None else DECLARED,
        revision_basis=UNKNOWN if revision is None else DECLARED,
        layout=layout,
        plddt_definition=PLDDT_DEFINITIONS.get(layout, UNKNOWN),
        plddt_scale="0-1",
        pae_unit="angstrom" if native.pae is not None else None,
        pae_availability=pae,
        pair_iptm_availability=PRESENT if native.pair_iptm else UNAVAILABLE,
        frame_availability=frame,
        global_iptm=iptm,
        global_iptm_availability=UNAVAILABLE if iptm is None else PRESENT,
        global_ptm=ptm,
        global_ptm_availability=UNAVAILABLE if ptm is None else PRESENT,
    )

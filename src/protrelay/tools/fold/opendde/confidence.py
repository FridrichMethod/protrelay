"""Decode OpenDDE pLDDT and its optional native PAE head."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .._confidence import NativeConfidence, _atoms, _json, _token
from ..protenix.confidence import decode_confidence


def read_opendde_confidence(
    structure: Path, full_path: Path, summary_path: Path, roles: Mapping[str, str]
) -> NativeConfidence:
    """Read verified atom pLDDT; OpenDDE PDE/gPDE is never interpreted as PAE.

    This is the pLDDT-only reader for full data without the explicit PAE layout
    (see read_opendde_native_confidence). Atom pLDDT is in CIF atom order with
    B-factors scaled to 0-100 and full-data values rounded to two decimals.
    Protein confidence is the project-defined mean across each residue's atoms,
    not an inferred PAE map.
    """
    return _atom_confidence(structure, _json(full_path), summary_path, roles)


def _atom_confidence(structure, full, summary_path, roles):
    atoms = _atoms(structure, roles)
    values = np.asarray(full["atom_plddt"], dtype=float)
    if (
        values.shape != (len(atoms),)
        or not np.isfinite(values).all()
        or ((values < 0) | (values > 1)).any()
    ):
        raise ValueError(
            "OpenDDE requires finite atom pLDDT in 0-1 for every native CIF atom"
        )
    if not np.allclose(
        [a["b_factor"] for a in atoms], values * 100, atol=0.511, rtol=0
    ):
        raise ValueError("OpenDDE CIF B-factors disagree with atom pLDDT/order")
    tokens: list[dict[str, Any]] = []
    grouped: list[list[float]] = []
    indices: dict[tuple[str, str], int] = {}
    for atom, value in zip(atoms, values, strict=True):
        key = (atom["chain"], atom["residue"])
        index = indices.get(key) if atom["polymer"] == "protein" else None
        if index is None:
            index = len(tokens)
            tokens.append(_token(atom))
            grouped.append([])
            if atom["polymer"] == "protein":
                indices[key] = index
        grouped[index].append(float(value))
    return NativeConfidence(
        tokens,
        None,
        np.asarray([np.mean(v) for v in grouped]),
        {},
        _json(summary_path),
        "opendde-native-atom-plddt-v1",
    )


_OPENDDE_PAE_FIELDS = frozenset(
    {"token_pair_pae", "atom_to_token_idx", "token_asym_id"}
)


def read_opendde_native_confidence(
    structure: Path, full_path: Path, summary_path: Path, roles: Mapping[str, str]
) -> NativeConfidence:
    """Read OpenDDE confidence by the fields its full-data JSON actually carries.

    Pinned OpenDDE model/sample_confidence.py writes token_pair_pae from its PAE
    head, separately from token_pair_pde, with explicit atom_to_token_idx and
    token_asym_id, and builds summary chain_pair_iptm on sorted unique asym IDs:
    the Protenix full-data layout. Such data is read and validated by
    read_protenix_confidence and reported as protenix-full-native-v1, the schema
    that names this layout; the metrics model field keeps the OpenDDE backend.
    A broken atom/token/asym map raises instead of falling back. Full data
    lacking any of the three fields keeps the pLDDT-only reader. token_pair_pde
    is never read as PAE.
    """
    full = _json(full_path)
    if not full.keys() >= _OPENDDE_PAE_FIELDS:
        return _atom_confidence(structure, full, summary_path, roles)
    if "token_pair_pde" in full and full["token_pair_pae"] == full["token_pair_pde"]:
        raise ValueError(
            "OpenDDE token_pair_pae duplicates token_pair_pde; PDE is not PAE"
        )
    return decode_confidence(structure, full, summary_path, roles)

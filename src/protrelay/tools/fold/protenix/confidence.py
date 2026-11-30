"""Protenix atom-to-token mapping and chain-pair confidence."""

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .._confidence import (
    PairwiseNativeConfidence,
    _arrays,
    _atoms,
    _json,
    _score,
    _token,
)


def _indices(value: Any, name: str, *, size: int | None = None) -> np.ndarray:
    array = np.asarray(value)
    if (
        array.ndim != 1
        or not np.issubdtype(array.dtype, np.number)
        or not np.isfinite(array).all()
        or (array < 0).any()
        or not np.equal(array, np.floor(array)).all()
        or (size is not None and len(array) != size)
    ):
        raise ValueError(f"Invalid integer {name}")
    return array.astype(np.int64)


def _protenix_tokens(
    atoms: list[dict[str, Any]], atom_tokens: np.ndarray, asym: np.ndarray
) -> tuple[list[dict[str, Any]], dict[int, str]]:
    if set(atom_tokens.tolist()) != set(range(len(asym))):
        raise ValueError("Missing or out-of-range Protenix atom-to-token indices")
    tokens: list[dict[str, Any]] = []
    chain_map: dict[int, str] = {}
    protein_residues_seen: set[tuple[str, str]] = set()
    for index in range(len(asym)):
        selected = [atoms[int(i)] for i in np.flatnonzero(atom_tokens == index)]
        identities = {
            (a["chain"], a["label_chain"], a["residue"], a["resname"]) for a in selected
        }
        if len(identities) != 1:
            raise ValueError("Protenix token spans multiple CIF chains or residues")
        token = _token(selected[0])
        key = (token["chain"], token["residue"])
        if token["polymer"] == "protein":
            if key in protein_residues_seen:
                raise ValueError(
                    "Protenix canonical protein residue spans multiple tokens"
                )
            protein_residues_seen.add(key)
        elif len(selected) != 1:
            raise ValueError("Protenix nonprotein token must identify exactly one atom")
        aid = int(asym[index])
        if aid in chain_map and chain_map[aid] != token["chain"]:
            raise ValueError("Protenix asym ID maps to multiple author chains")
        chain_map[aid] = token["chain"]
        token["native_asym_id"] = aid
        tokens.append(token)
    if len(set(chain_map.values())) != len(chain_map):
        raise ValueError("Protenix author chain maps to multiple native asym IDs")
    return tokens, chain_map


def read_protenix_confidence(
    structure: Path,
    full_path: Path,
    summary_path: Path,
    roles: Mapping[str, str],
) -> PairwiseNativeConfidence:
    """Read full Protenix atom confidence using its explicit atom/token/asym arrays.

    The original full prediction CIF is required (not *_wounresol.cif). Dense
    summary chain indices follow sorted unique token_asym_id, exactly as upstream.
    """
    return decode_confidence(structure, _json(full_path), summary_path, roles)


def decode_confidence(structure, full, summary_path, roles):
    atoms = _atoms(structure, roles)
    atom_tokens = _indices(
        full["atom_to_token_idx"], "atom_to_token_idx", size=len(atoms)
    )
    asym = _indices(full["token_asym_id"], "token_asym_id")
    tokens, chain_map = _protenix_tokens(atoms, atom_tokens, asym)
    atom_plddt = np.asarray(full["atom_plddt"], dtype=float)
    if atom_plddt.shape != (len(atoms),) or not np.isfinite(atom_plddt).all():
        raise ValueError("Protenix atom confidence must match every native CIF atom")
    if ((atom_plddt < 0) | (atom_plddt > 1)).any():
        raise ValueError("Protenix atom pLDDT outside 0-1")
    if not np.allclose(
        [a["b_factor"] for a in atoms], atom_plddt * 100, atol=0.511, rtol=0
    ):
        raise ValueError(
            "Protenix CIF B-factors disagree with full-data atom pLDDT/order"
        )
    plddt = np.asarray([atom_plddt[atom_tokens == i].mean() for i in range(len(asym))])
    pae, plddt = _arrays(full["token_pair_pae"], plddt, len(tokens))
    frame = full.get("token_has_frame")
    if frame is not None:
        if (
            not isinstance(frame, list)
            or len(frame) != len(tokens)
            or any(type(v) not in {bool, int} or v not in (0, 1) for v in frame)
        ):
            raise ValueError("Invalid token_has_frame mask")
        frame = np.asarray(frame, dtype=bool)
    summary = json.loads(Path(summary_path).read_text())
    # Native reduction over an empty set of reference frames can emit NaN for ions.
    if frame is not None:
        ids = sorted(chain_map)
        framed = [frame[asym == i].any() for i in ids]
        for field in ("chain_pair_pae_mean", "chain_pair_pae_min"):
            if field not in summary:
                continue
            values = summary[field]
            if len(values) != len(ids) or any(len(row) != len(ids) for row in values):
                raise ValueError("Invalid chain-pair PAE dimensions")
            for i, row in enumerate(values):
                for j, value in enumerate(row):
                    if (
                        isinstance(value, float)
                        and math.isnan(value)
                        and not (framed[i] and framed[j])
                    ):
                        row[j] = None
    json.dumps(summary, allow_nan=False)
    matrix = np.asarray(summary["chain_pair_iptm"], dtype=float)
    chains = [chain_map[aid] for aid in sorted(chain_map)]
    if matrix.shape != (len(chains), len(chains)):
        raise ValueError(
            "Protenix chain_pair_iptm dimensions disagree with native asym IDs"
        )
    pairs = {
        first: {second: _score(matrix[i, j]) for j, second in enumerate(chains)}
        for i, first in enumerate(chains)
    }
    return PairwiseNativeConfidence(
        tokens, pae, plddt, pairs, summary, "protenix-full-native-v1", frame
    )

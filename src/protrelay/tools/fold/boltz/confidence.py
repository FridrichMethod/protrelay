"""Boltz confidence archives and CIF token order."""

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


def read_boltz_confidence(
    structure: Path,
    plddt_path: Path,
    pae_path: Path,
    summary_path: Path,
    roles: Mapping[str, str],
    *,
    confidence_chain_map: Mapping[str, str] | None = None,
) -> PairwiseNativeConfidence:
    """Read Boltz canonical-protein/residue and nonpolymer/atom tokens in CIF order.

    Numeric summary asym IDs require a supplied mapping to author chain IDs for
    pair ipTM. Absence of that map never affects residue-derived PAE/ipSAE.
    """
    atoms = _atoms(structure, roles)
    tokens: list[dict[str, Any]] = []
    atom_tokens: list[int] = []
    protein_tokens: dict[tuple[str, str], int] = {}
    for atom in atoms:
        key = (atom["chain"], atom["residue"])
        if atom["polymer"] == "protein" and key in protein_tokens:
            index = protein_tokens[key]
            if index != len(tokens) - 1:
                raise ValueError(
                    "Noncontiguous protein residue in native Boltz atom order"
                )
        else:
            index = len(tokens)
            tokens.append(_token(atom))
            if atom["polymer"] == "protein":
                protein_tokens[key] = index
        atom_tokens.append(index)
    with np.load(plddt_path, allow_pickle=False) as data:
        plddt = data["plddt"]
    with np.load(pae_path, allow_pickle=False) as data:
        pae = data["pae"]
    pae, plddt = _arrays(pae, plddt, len(tokens))
    expected = plddt[np.asarray(atom_tokens)] * 100
    if not np.allclose([a["b_factor"] for a in atoms], expected, atol=0.011, rtol=0):
        raise ValueError("Boltz CIF B-factors disagree with native pLDDT/token order")
    summary = _json(summary_path)
    pairs = _boltz_pairs(summary, atoms, confidence_chain_map)
    return PairwiseNativeConfidence(
        tokens, pae, plddt, pairs, summary, "boltz-native-v1"
    )


def _boltz_pairs(
    summary: dict[str, Any],
    atoms: list[dict[str, Any]],
    confidence_chain_map: Mapping[str, str] | None,
) -> dict[str, dict[str, float]]:
    pairs: dict[str, dict[str, float]] = {}
    if confidence_chain_map:
        chain_map = {
            str(int(key)): value for key, value in confidence_chain_map.items()
        }
        if len(set(chain_map.values())) != len(chain_map):
            raise ValueError("Ambiguous Boltz numeric-to-author chain map")
        if not set(chain_map.values()).issubset({a["chain"] for a in atoms}):
            raise ValueError("Boltz confidence chain map names an absent chain")
        for first, row in summary["pair_chains_iptm"].items():
            if first not in chain_map:
                continue
            pairs[chain_map[first]] = {
                chain_map[second]: _score(score)
                for second, score in row.items()
                if second in chain_map
            }
    return pairs

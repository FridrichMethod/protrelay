"""ESMFold2 native chain metadata and optional PAE."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np

from .._confidence import NativeConfidence, _arrays, _atoms, _json


def read_esmfold2_confidence(
    structure: Path, arrays: Path, sidecar: Path, roles: Mapping[str, str]
) -> NativeConfidence:
    """Validate native protein tokens against exported author residues and role chains.

    Pair ipTM stays unavailable without a verified native matrix axis map. Missing
    PAE preserves pLDDT and yields unavailable ipSAE; it is never represented by zero.
    """
    summary = _json(sidecar)
    if (
        summary.get("token_schema") != "esmfold2-native-chaininfo-v1"
        or summary.get("plddt_scale") != "0-1"
        or summary.get("pae_units") != "angstrom"
    ):
        raise ValueError("Unsupported ESMFold2 native confidence schema or units")
    tokens = summary["tokens"]
    if [t.get("native_token_index") for t in tokens] != list(range(len(tokens))):
        raise ValueError("ESMFold2 tokens must retain dense native ordering")
    observed = {
        (t.get("chain"), str(t.get("residue")))
        for t in tokens
        if t.get("polymer") == "protein"
    }
    atoms = _atoms(structure, roles)
    expected = {(a["chain"], a["residue"]) for a in atoms if a["polymer"] == "protein"}
    ccds = {(a["chain"], a["resname"]) for a in atoms}
    if ccds != {(t["chain"], t["ccd"]) for t in tokens}:
        raise ValueError("ESMFold2 token chemical identities differ from native CIF")
    if observed != expected:
        raise ValueError("Native ESMFold2 protein tokens differ from exported residues")
    for chain in summary.get("consumed", {}).get("chains", []):
        if "smiles" not in chain:
            continue
        # Native decode writes unmasked atoms in chain token order. A dropped
        # atom or a multi-atom token would make positional pairing ambiguous.
        rows = [t for t in tokens if t["chain"] == chain["id"]]
        exported = [a for a in atoms if a["chain"] == chain["id"]]
        for token, atom in zip(rows, exported, strict=True):
            if token["atom_count"] != 1 or token["ccd"] != atom["resname"]:
                raise ValueError("ESMFold2 SMILES token differs from exported atom")
            token.update(atom=atom["atom"], element=atom["element"])
    for token in tokens:
        if (
            token.get("polymer") == "protein"
            and token.get("chain") not in roles.values()
        ):
            raise ValueError(
                "ESMFold2 native protein role differs from audited chain mapping"
            )
    with np.load(arrays, allow_pickle=False) as data:
        plddt = np.asarray(data["plddt"], dtype=float)
        pae = np.asarray(data["pae"], dtype=float) if "pae" in data else None
    if (
        plddt.shape != (len(tokens),)
        or not np.isfinite(plddt).all()
        or ((plddt < 0) | (plddt > 1)).any()
    ):
        raise ValueError("Invalid ESMFold2 residue confidence")
    if pae is not None:
        _arrays(pae, plddt, len(tokens))
    return NativeConfidence(
        tokens, pae, plddt, {}, summary, "esmfold2-native-chaininfo-v1"
    )

"""ESMFold2 native chain metadata and optional PAE."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .._confidence import NativeConfidence, _arrays, _atoms, _json


def read_esmfold2_confidence(
    structure: Path,
    arrays: Path,
    sidecar: Path,
    roles: Mapping[str, str],
    instance_roles: Mapping[str, str] | None = None,
) -> NativeConfidence:
    """Validate native protein tokens against exported author residues and role chains.

    `roles` maps reader keys to chain IDs. `instance_roles` maps every instance ID to the
    biological role the native request gave it; it is a separate namespace from the reader
    keys, and the sidecar label of a token must be the role of its instance. Without it a
    label is checked against the reader keys alone.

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
    _check_role_labels(tokens, roles, instance_roles)
    atoms = _atoms(structure, roles)
    expected = {(a["chain"], a["residue"]) for a in atoms if a["polymer"] == "protein"}
    ccds = {(a["chain"], a["resname"]) for a in atoms}
    if ccds != {(t["chain"], t["ccd"]) for t in tokens}:
        raise ValueError("ESMFold2 token chemical identities differ from native CIF")
    if observed != expected:
        raise ValueError("Native ESMFold2 protein tokens differ from exported residues")
    _check_protein_order(tokens, atoms)
    _check_asym_ids(tokens)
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


def _check_protein_order(tokens, atoms):
    """The sidecar token axis and the exported CIF list protein residues in one order.

    A sidecar which relabels or reorders chains relative to the structure would
    attach PAE and pLDDT rows to the wrong chain even when every chain, residue
    and chemical identity is individually present.
    """
    declared = [
        (t["chain"], str(t["residue"]), t["ccd"]) for t in tokens if t.get("polymer") == "protein"
    ]
    exported = list(
        dict.fromkeys(
            (a["chain"], a["residue"], a["resname"]) for a in atoms if a["polymer"] == "protein"
        )
    )
    if declared != exported:
        raise ValueError("ESMFold2 protein token order or chain labels differ from native CIF")


def _check_asym_ids(tokens):
    """A native asym ID names one chain and one chain has one native asym ID."""
    by_chain: dict[str, Any] = {}
    for token in tokens:
        asym = token.get("native_asym_id")
        if asym is not None and by_chain.setdefault(token["chain"], asym) != asym:
            raise ValueError("ESMFold2 chain carries multiple native asym IDs")
    if len(set(by_chain.values())) != len(by_chain):
        raise ValueError("ESMFold2 native asym ID is shared by multiple chains")


def _check_role_labels(tokens, roles, instance_roles=None):
    """Every token carries a role label, and the label agrees with the request.

    `roles` maps reader keys to chain IDs and `instance_roles` maps instance IDs to the
    biological roles of the request; the two are different namespaces. With `instance_roles`
    the label of a token must be the role of its instance, so a role that is spelled like the
    instance ID of another instance is still the role. Without it the label is checked against
    the reader keys: a label that is a key must map to the chain of its token, so exchanged
    labels are refused. Repeated roles are addressed by instance ID (every key equals its
    chain); a label that is not a key is then a molecular role, which the instance map of
    `read_confidence` and `collect` checks. A label that is absent, null, not a string or
    empty is refused in every mode: a token without a role would silently drop out of every
    role selection.
    """
    by_instance = all(key == chain for key, chain in roles.items())
    for token in tokens:
        label = token.get("role")
        if not isinstance(label, str) or not label:
            known = False
        elif instance_roles is not None:
            known = instance_roles.get(token.get("chain")) == label
        elif label in roles:
            known = roles[label] == token.get("chain")
        else:
            known = by_instance
        if not known:
            raise ValueError(
                f"Native role label differs from the requested role on {token.get('chain')}"
            )

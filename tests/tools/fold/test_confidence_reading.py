"""Draw-level confidence reading: identity, evidence and definitions on fixture files."""

import json
from pathlib import Path

import numpy as np
import pytest

from protrelay.contracts import Component, Molecule
from protrelay.tools.fold import esmfold2


def two_proteins(binder="binder", target="target"):
    return Molecule(
        (
            Component("A", "protein", "A", binder),
            Component("B", "protein", "A", target),
        )
    )


def write_cif(path, plddt=0.8):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"""data_fixture
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
ATOM 1 C CA ALA A A 1 1 2 3 {plddt * 100:.2f}
ATOM 2 C CA ALA B B 1 1 3 3 {plddt * 100:.2f}
""")


def esmfold2_sidecar(roles=("binder", "target"), chains=("A", "B")):
    return {
        "schema_version": 2,
        "token_schema": "esmfold2-native-chaininfo-v1",
        "plddt_scale": "0-1",
        "pae_units": "angstrom",
        "tokens": [
            {
                "chain": chain,
                "role": role,
                "polymer": "protein",
                "residue": 1,
                "ccd": "ALA",
                "native_token_index": index,
                "native_asym_id": index,
                "atom_start": index,
                "atom_count": 1,
            }
            for index, (chain, role) in enumerate(zip(chains, roles, strict=True))
        ],
        "ptm": 0.7,
        "iptm": 0.6,
        "pair_chains_iptm": None,
    }


def esmfold2_group(tmp_path, molecule, sidecar=None, pae=True):
    inv = esmfold2.prepare({"molecule": molecule.to_dict(), "name": "fold"}, tmp_path)
    write_cif(Path(inv.expected["structure"]))
    Path(inv.expected["confidence"]).write_text(json.dumps(sidecar or esmfold2_sidecar()))
    arrays = {"plddt": np.full(2, 0.8)}
    if pae:
        arrays["pae"] = np.array([[1.0, 5.0], [6.0, 2.0]])
    np.savez(inv.expected["confidence_arrays"], **arrays)
    return inv


@pytest.mark.parametrize(
    "exchange",
    [
        {"roles": ("target", "binder")},
        {"chains": ("B", "A")},
        {"roles": ("target", "binder"), "chains": ("B", "A")},
    ],
    ids=["roles", "chains", "both"],
)
def test_esmfold2_sidecar_with_exchanged_labels_is_not_complete(tmp_path, exchange):
    inv = esmfold2_group(tmp_path, two_proteins())
    assert esmfold2.collect(inv, "m").state == "complete"
    swapped = esmfold2_sidecar(**exchange)
    Path(inv.expected["confidence"]).write_text(json.dumps(swapped))
    result = esmfold2.collect(inv, "m")
    assert result.state == "failed"
    assert result.metadata["draws"][0]["error"]

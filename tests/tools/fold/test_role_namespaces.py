"""Instance IDs and biological roles are separate namespaces in ESMFold2 role labels."""

import json
from pathlib import Path

import numpy as np
import pytest

from protrelay.tools.fold.esmfold2.confidence import read_esmfold2_confidence
from protrelay.analysis.confidence import confidence_metrics_from_reading
from protrelay.analysis.measurement import project_confidence
from protrelay.contracts import Artifact, Component, Molecule, ToolResult
from protrelay.tools.fold import esmfold2, read_confidence


def cif_of(chains):
    atoms = "\n".join(
        f"ATOM {i} C CA ALA {chain} {chain} 1 {i} 2 3 80.00" for i, chain in enumerate(chains, 1)
    )
    return f"""data_fixture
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
{atoms}
"""


def sidecar_of(chains, labels):
    """The record the native writer emits: each chain labeled with the role it was given."""
    return {
        "schema_version": 2,
        "token_schema": "esmfold2-native-chaininfo-v1",
        "plddt_scale": "0-1",
        "pae_units": "angstrom",
        "tokens": [
            {
                "chain": chain,
                "role": label,
                "polymer": "protein",
                "residue": 1,
                "ccd": "ALA",
                "native_token_index": index,
                "native_asym_id": index,
                "atom_start": index,
                "atom_count": 1,
            }
            for index, (chain, label) in enumerate(zip(chains, labels, strict=True))
        ],
        "ptm": 0.7,
        "iptm": 0.6,
        "pair_chains_iptm": None,
    }


def group(tmp_path, roles, labels=None, chains="AB"):
    """Prepare, write native files labeled `labels` (default: the roles) and collect."""
    molecule = Molecule(
        tuple(Component(c, "protein", "A", r) for c, r in zip(chains, roles, strict=True))
    )
    inv = esmfold2.prepare({"molecule": molecule.to_dict(), "name": "fold"}, tmp_path)
    Path(inv.expected["structure"]).parent.mkdir(parents=True, exist_ok=True)
    Path(inv.expected["structure"]).write_text(cif_of(chains))
    Path(inv.expected["confidence"]).write_text(json.dumps(sidecar_of(chains, labels or roles)))
    pae = np.arange(len(chains) ** 2, dtype=float).reshape(len(chains), -1) / 2
    np.savez(inv.expected["confidence_arrays"], plddt=np.full(len(chains), 0.8), pae=pae)
    return molecule, inv, esmfold2.collect(inv, "m")


@pytest.mark.parametrize("roles", [("enzyme", "enzyme"), ("B", "B"), ("A", "A")])
def test_repeated_roles_may_spell_the_instance_id_of_another_instance(tmp_path, roles):
    molecule, _, result = group(tmp_path, roles)
    assert result.state == "complete", result.metadata["draws"]
    reading = read_confidence(result, 0, instances=molecule)
    assert reading.addressing == "instance"
    assert dict(reading.instances) == {"A": roles[0], "B": roles[1]}
    assert [t["role"] for t in reading.native.tokens] == ["A", "B"]
    # The instances are the labels of the measurement, whatever role they hold.
    metrics = confidence_metrics_from_reading(
        reading, binder_role="A", target_role="B", pae_cutoff=10.0, low_confidence_threshold=70.0
    )
    rows = {row.name: row for row in project_confidence(metrics)}
    selection = rows["ipsae_forward"].parameters["selection"]
    assert selection["instances"] == {"A": roles[0], "B": roles[1]}
    assert selection["binder"]["instances"] == ["A"]
    assert rows["ipsae_forward"].value is not None


@pytest.mark.parametrize("roles", [("A", "B"), ("B", "A")])
def test_unique_roles_that_spell_instance_ids_keep_their_instance(tmp_path, roles):
    molecule, _, result = group(tmp_path, roles)
    assert result.state == "complete", result.metadata["draws"]
    reading = read_confidence(result, 0, instances=molecule)
    assert reading.addressing == "role"
    assert dict(reading.instances) == {"A": roles[0], "B": roles[1]}
    assert [t["role"] for t in reading.native.tokens] == list(roles)


def test_a_label_that_is_the_role_of_another_instance_is_refused(tmp_path):
    # Chain A holds the role "B"; the sidecar labels it "z", the role of chain C.
    roles, labels = ("B", "B", "z"), ("z", "B", "B")
    result = group(tmp_path, roles, labels, chains="ABC")[2]
    assert result.state == "failed"
    assert "role label" in result.metadata["draws"][0]["error"]
    good = group(tmp_path / "good", roles, chains="ABC")[2]
    assert good.state == "complete"


def test_a_label_that_is_only_the_instance_id_of_another_instance_is_refused(tmp_path):
    # Chain A holds the role "enzyme"; "B" is the instance ID of the other chain, not a role.
    _, _, result = group(tmp_path, ("enzyme", "enzyme"), ("B", "enzyme"))
    assert result.state == "failed"
    assert "role label" in result.metadata["draws"][0]["error"]


def test_exchanged_labels_are_refused_when_roles_repeat_and_when_they_do_not(tmp_path):
    for index, (roles, labels) in enumerate(
        [(("B", "B", "z"), ("B", "z", "B")), (("x", "y"), ("y", "x")), (("B", "A"), ("A", "B"))]
    ):
        chains = "ABC"[: len(roles)]
        _, _, result = group(tmp_path / str(index), roles, labels, chains=chains)
        assert result.state == "failed", (roles, labels)
        assert "role label" in result.metadata["draws"][0]["error"]


def test_read_confidence_refuses_a_forged_complete_result_with_an_exchanged_label(tmp_path):
    molecule, inv, result = group(tmp_path, ("B", "B", "z"), chains="ABC")
    assert read_confidence(result, 0, instances=molecule).addressing == "instance"
    forged = sidecar_of("ABC", ("z", "B", "B"))
    Path(inv.expected["confidence"]).write_text(json.dumps(forged))
    again = ToolResult(
        result.member_id,
        result.tool,
        "complete",
        tuple(Artifact.from_path(a.role, Path(a.path)) for a in result.artifacts),
        result.metadata,
    )
    with pytest.raises(ValueError, match="role label"):
        read_confidence(again, 0, instances=molecule)


def test_the_direct_reader_resolves_the_names_only_with_an_instance_role_map(tmp_path):
    _, inv, _ = group(tmp_path, ("B", "B"))
    files = (
        Path(inv.expected["structure"]),
        Path(inv.expected["confidence_arrays"]),
        Path(inv.expected["confidence"]),
    )
    keys = {"A": "A", "B": "B"}
    # Reader keys alone cannot say whether "B" is the instance B or the role B.
    with pytest.raises(ValueError, match="role label"):
        read_esmfold2_confidence(*files, keys)
    native = read_esmfold2_confidence(*files, keys, instance_roles={"A": "B", "B": "B"})
    assert [t["role"] for t in native.tokens] == ["B", "B"]
    with pytest.raises(ValueError, match="role label"):
        read_esmfold2_confidence(*files, keys, instance_roles={"A": "x", "B": "B"})

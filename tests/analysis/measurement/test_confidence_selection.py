"""A confidence Measurement records which instances, direction and token axes it was computed on."""

import copy
import json
from dataclasses import replace
from math import isclose
from pathlib import Path

import numpy as np
import pytest

from protrelay.analysis.confidence import confidence_metrics_from_reading
from protrelay.analysis.measurement import (
    measurement_document,
    project_confidence,
    read_measurement_document,
    restore_selection,
)
from protrelay.contracts import Component, Molecule, wire
from protrelay.tools.fold import boltz, read_confidence

FIXTURES = Path(__file__).parents[2] / "fixtures" / "measurement"

CIF = """data_fixture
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
ATOM 1 C CA ALA A A 1 1 2 3 60.00
ATOM 2 C CA ALA B B 1 1 3 3 60.00
"""
# Rows are alignment frames and columns are partners: a binder on chain A scores the A->B block
# [0][1] = 1.0, a binder on chain B scores the B->A block [1][0] = 6.0.
PAE = np.array([[0.0, 1.0], [6.0, 0.0]])
SLOTS = 18


def molecule_of(binder="A", roles=None):
    """Chains A and B; the named chain is the binder, the other one the target."""
    if roles is not None:
        return Molecule(
            tuple(Component(chain, "protein", "A", role) for chain, role in roles.items())
        )
    return Molecule(
        tuple(
            Component(chain, "protein", "A", "binder" if chain == binder else "target")
            for chain in ("A", "B")
        )
    )


def reading_of(workdir, molecule):
    """Prepare, write native Boltz files, collect and read draw 0 through the public entries."""
    inv = boltz.prepare({"molecule": molecule.to_dict(), "seed": 7}, workdir)
    files = {role: Path(locator) for role, locator in inv.expected.items()}
    files["structure"].parent.mkdir(parents=True, exist_ok=True)
    files["structure"].write_text(CIF)
    files["confidence"].write_text(json.dumps({"pair_chains_iptm": {}}))
    np.savez(files["plddt"], plddt=np.array([0.6, 0.6]))
    np.savez(files["pae"], pae=PAE)
    result = boltz.collect(inv, "two-chain-fixture")
    assert result.state == "complete", result.metadata
    return read_confidence(result, 0, instances=molecule)


def rows_of(reading, binder_role, target_role, **arguments):
    metrics = confidence_metrics_from_reading(
        reading,
        binder_role=binder_role,
        target_role=target_role,
        pae_cutoff=10.0,
        low_confidence_threshold=70.0,
        **arguments,
    )
    return {row.name: row for row in project_confidence(metrics)}


def persisted(rows):
    """Write the records as the sidecar document and read them back from its text."""
    text = json.dumps(measurement_document(rows.values()), sort_keys=True, allow_nan=False)
    return {row.name: row for row in read_measurement_document(text)}


@pytest.fixture
def pair(tmp_path):
    """The same native bytes read with chain A, then chain B, named as the binder."""
    left = reading_of(tmp_path / "ab", molecule_of("A"))
    right = reading_of(tmp_path / "ba", molecule_of("B"))
    return (left, rows_of(left, "binder", "target")), (right, rows_of(right, "binder", "target"))


def test_the_opposite_binder_instance_gives_records_that_differ_in_more_than_the_value(pair):
    (left_reading, left), (right_reading, right) = pair
    # Same native group, same role names, same cutoffs: only the instance behind "binder" moves.
    assert left_reading.group_digest == right_reading.group_digest
    assert isclose(left["ipsae_forward"].value, 0.5)
    assert isclose(right["ipsae_forward"].value, 1.0 / 37)
    assert left["ipsae_forward"].inputs == right["ipsae_forward"].inputs
    assert len(left) == len(right) == SLOTS
    for name in left:
        a, b = left[name], right[name]
        assert (a.name, a.units, a.evaluator, a.inputs) == (b.name, b.units, b.evaluator, b.inputs)
        assert a.parameters != b.parameters, f"{name} does not record its instance selection"
    forward = {"left": left["ipsae_forward"], "right": right["ipsae_forward"]}
    assert forward["left"].parameters["row_instances"] == ["A"]
    assert forward["left"].parameters["column_instances"] == ["B"]
    assert forward["right"].parameters["row_instances"] == ["B"]
    assert forward["right"].parameters["column_instances"] == ["A"]
    reverse = left["ipsae_reverse"].parameters
    assert (reverse["row_instances"], reverse["column_instances"]) == (["B"], ["A"])
    assert reverse["direction"] == "reverse"


def test_the_persisted_record_alone_names_the_instances_and_the_token_axes(pair):
    (_, left), (_, right) = pair
    for rows, binder, target in ((left, "A", "B"), (right, "B", "A")):
        selection = persisted(rows)["ipsae_forward"].parameters["selection"]
        assert selection["addressing"] == "role"
        assert selection["instances"] == {binder: "binder", target: "target"}
        assert selection["binder"]["label"] == "binder"
        assert selection["binder"]["instances"] == [binder]
        assert selection["target"]["instances"] == [target]
        assert selection["binder"]["token_count"] == selection["target"]["token_count"] == 1
        digests = {
            side["token_indices_sha256"] for side in (selection["binder"], selection["target"])
        }
        assert len(digests) == 2
    assert (
        persisted(left)["ipsae_forward"].parameters["selection"]["binder"]["token_indices_sha256"]
        != persisted(right)["ipsae_forward"].parameters["selection"]["binder"][
            "token_indices_sha256"
        ]
    )


def test_every_directed_or_selection_dependent_record_carries_the_selection(pair):
    (_, left), _ = pair
    directed = [n for n in left if n.startswith(("ipsae", "pair_pae")) and n != "ipsae_min"]
    assert len(directed) == 12
    for name in directed:
        parameters = left[name].parameters
        assert "selection" in parameters and "row_instances" in parameters, name
    # The minimum names both directions and the binder and target sides; the means, the low
    # confidence fraction and the interface count depend on the binder or target side.
    assert left["ipsae_min"].parameters["direction"] == "min"
    for name in ("binder_plddt", "target_plddt", "binder_low_confidence_fraction"):
        assert left[name].parameters["selection"]["binder"]["instances"] == ["A"], name
        assert "row_instances" not in left[name].parameters, name
    selections = {json.dumps(row.parameters["selection"], sort_keys=True) for row in left.values()}
    assert len(selections) == 1


def test_the_same_selection_twice_gives_equal_records_and_equal_documents(tmp_path):
    first = rows_of(reading_of(tmp_path / "one", molecule_of("A")), "binder", "target")
    second = rows_of(reading_of(tmp_path / "two", molecule_of("A")), "binder", "target")
    assert first == second
    assert json.dumps(measurement_document(first.values()), sort_keys=True) == json.dumps(
        measurement_document(second.values()), sort_keys=True
    )


def test_a_record_survives_the_document_round_trip_with_its_selection(pair):
    (_, left), (_, right) = pair
    for rows in (left, right):
        assert persisted(rows) == rows
    assert persisted(left)["ipsae_forward"] != persisted(right)["ipsae_forward"]


def test_the_selection_is_restored_from_the_record_and_the_native_group(pair):
    (left_reading, left), (right_reading, right) = pair
    assert restore_selection(persisted(left)["ipsae_forward"], left_reading) == {
        "binder": [0],
        "target": [1],
        "rows": [0],
        "columns": [1],
    }
    assert restore_selection(persisted(right)["ipsae_forward"], right_reading) == {
        "binder": [1],
        "target": [0],
        "rows": [1],
        "columns": [0],
    }
    assert restore_selection(persisted(right)["ipsae_reverse"], right_reading)["rows"] == [0]
    assert restore_selection(persisted(left)["binder_plddt"], left_reading) == {
        "binder": [0],
        "target": [1],
    }
    minimum = restore_selection(persisted(left)["ipsae_min"], left_reading)
    assert (minimum["binder"], minimum["target"]) == ([0], [1])
    # The selection of one reading does not restore on the other: the instance map differs.
    with pytest.raises(ValueError, match="instance map"):
        restore_selection(left["ipsae_forward"], right_reading)
    with pytest.raises(ValueError, match="instance map"):
        restore_selection(right["ipsae_forward"], left_reading)


def test_a_restored_selection_must_reproduce_the_recorded_token_axes(pair):
    (left_reading, left), _ = pair
    forged = copy.deepcopy(left["ipsae_forward"].parameters)
    forged["selection"]["binder"]["token_indices_sha256"] = "0" * 64
    record = replace(left["ipsae_forward"], parameters=forged)
    with pytest.raises(ValueError, match="token axis"):
        restore_selection(record, left_reading)
    other = replace(left_reading, group_digest="e" * 64)
    with pytest.raises(ValueError, match="group digest"):
        restore_selection(left["ipsae_forward"], other)
    shorter = copy.deepcopy(left["ipsae_forward"].parameters)
    shorter["selection"]["binder"]["instances"] = ["Z"]
    with pytest.raises(ValueError, match="Z"):
        restore_selection(replace(left["ipsae_forward"], parameters=shorter), left_reading)


def test_a_record_without_a_selection_cannot_be_restored(pair):
    (left_reading, left), _ = pair
    parameters = {k: v for k, v in left["ipsae_forward"].parameters.items() if k != "selection"}
    with pytest.raises(ValueError, match="no instance selection"):
        restore_selection(replace(left["ipsae_forward"], parameters=parameters), left_reading)


def test_the_residue_selection_of_the_interface_is_scoped_to_its_instance(pair):
    (left_reading, _), (right_reading, _) = pair
    left = rows_of(left_reading, "binder", "target", interface_residues=["1"])
    right = rows_of(right_reading, "binder", "target", interface_residues=["1"])
    for name in ("binder_interface_plddt", "binder_interface_residue_count"):
        assert left[name].parameters["interface_residues"] == ["1"], name
        assert left[name].parameters["interface_instance"] == "A", name
        assert right[name].parameters["interface_instance"] == "B", name
        assert left[name].parameters != right[name].parameters
    assert left["binder_interface_residue_count"].value == 1
    for name in ("binder_plddt", "ipsae_forward"):
        assert "interface_instance" not in left[name].parameters, name
    without = rows_of(left_reading, "binder", "target")
    assert "interface_instance" not in without["binder_interface_plddt"].parameters


def test_repeated_roles_are_addressed_by_instance_and_recorded_so(tmp_path):
    molecule = molecule_of(roles={"A": "enzyme", "B": "enzyme"})
    reading = reading_of(tmp_path, molecule)
    assert reading.addressing == "instance"
    forward = rows_of(reading, "A", "B")
    swapped = rows_of(reading, "B", "A")
    assert isclose(forward["ipsae_forward"].value, 0.5)
    assert isclose(swapped["ipsae_forward"].value, 1.0 / 37)
    selection = forward["ipsae_forward"].parameters["selection"]
    assert selection["addressing"] == "instance"
    assert selection["instances"] == {"A": "enzyme", "B": "enzyme"}
    assert selection["binder"] == {
        "label": "A",
        "instances": ["A"],
        "token_count": 1,
        "token_indices_sha256": selection["binder"]["token_indices_sha256"],
    }
    assert forward["ipsae_forward"].parameters["row_instances"] == ["A"]
    assert swapped["ipsae_forward"].parameters["row_instances"] == ["B"]
    assert restore_selection(persisted(swapped)["ipsae_forward"], reading)["rows"] == [1]


def test_a_result_that_lost_the_instance_map_of_its_reading_is_not_projected(pair):
    (reading, _), _ = pair
    result = confidence_metrics_from_reading(
        reading,
        binder_role="binder",
        target_role="target",
        pae_cutoff=10.0,
        low_confidence_threshold=70.0,
    )
    assert len(project_confidence(result)) == SLOTS
    for member in ("instances", "addressing"):
        forged = copy.deepcopy(result)
        del forged["confidence_source"][member]
        with pytest.raises(ValueError, match="instance map"):
            project_confidence(forged)
    forged = copy.deepcopy(result)
    forged["confidence_source"]["instances"] = {"A": "binder", "B": "binder"}
    with pytest.raises(ValueError, match="instance map"):
        project_confidence(forged)
    forged = copy.deepcopy(result)
    del forged["binder_token_indices"]
    with pytest.raises(ValueError, match="binder_token_indices"):
        project_confidence(forged)


@pytest.mark.parametrize(
    "name", ["confidence_verified", "confidence_unverified", "confidence_instance"]
)
def test_historical_documents_read_and_re_emit_byte_identically(name):
    data = (FIXTURES / f"{name}.json").read_bytes()
    rows = read_measurement_document(data)
    assert len(rows) == SLOTS
    document = json.loads(data)
    assert wire.check(document, "measurement_set").tagged is True
    again = measurement_document(rows, source=document.get("source"))
    assert json.dumps(again, sort_keys=True, allow_nan=False).encode() == data
    # The historical records carry no selection and say so when asked for one.
    for row in rows:
        assert "selection" not in row.parameters
    with pytest.raises(ValueError, match="no instance selection"):
        restore_selection(rows[0], None)


def test_a_member_the_record_does_not_declare_is_refused_not_dropped(pair):
    (_, left), _ = pair
    document = measurement_document(left.values())
    document["measurements"][0]["selection"] = {"binder": ["A"]}
    with pytest.raises(wire.WireError, match="selection"):
        read_measurement_document(document)


def with_parameters(record, change):
    parameters = copy.deepcopy(record.parameters)
    change(parameters)
    return replace(record, parameters=parameters)


def bad_binder(key, value):
    def change(parameters):
        if value is MISSING:
            del parameters["selection"]["binder"][key]
        else:
            parameters["selection"]["binder"][key] = value

    return change


MISSING = object()
MALFORMED = {
    "selection is an empty mapping": lambda p: p.__setitem__("selection", {}),
    "selection is a list": lambda p: p.__setitem__("selection", []),
    "selection is text": lambda p: p.__setitem__("selection", "binder"),
    "selection without instances": lambda p: p["selection"].pop("instances"),
    "instances is a list": lambda p: p["selection"].__setitem__("instances", ["A", "B"]),
    "instances is empty": lambda p: p["selection"].__setitem__("instances", {}),
    "instances name a number": lambda p: p["selection"].__setitem__("instances", {"A": 1}),
    "selection without binder": lambda p: p["selection"].pop("binder"),
    "target is a list": lambda p: p["selection"].__setitem__("target", ["B"]),
    "binder without token_count": bad_binder("token_count", MISSING),
    "binder token_count is text": bad_binder("token_count", "1"),
    "binder token_count is bool": bad_binder("token_count", True),
    "binder token_count is negative": bad_binder("token_count", -1),
    "binder without instances": bad_binder("instances", MISSING),
    "binder instances is text": bad_binder("instances", "A"),
    "binder instances holds a number": bad_binder("instances", [1]),
    "binder without digest": bad_binder("token_indices_sha256", MISSING),
    "binder digest is a number": bad_binder("token_indices_sha256", 3),
    "rows without columns": lambda p: p.pop("column_instances"),
    "columns is text": lambda p: p.__setitem__("column_instances", "B"),
    "rows is a mapping": lambda p: p.__setitem__("row_instances", {"A": 1}),
    "rows without a direction": lambda p: p.pop("direction"),
    "rows with the direction min": lambda p: p.__setitem__("direction", "min"),
}


@pytest.mark.parametrize("label", list(MALFORMED))
def test_a_malformed_persisted_selection_is_a_value_error(pair, label):
    (reading, left), _ = pair
    record = with_parameters(left["ipsae_forward"], MALFORMED[label])
    with pytest.raises(ValueError, match="selection|rows|columns|direction"):
        restore_selection(record, reading)


def test_a_persisted_selection_that_went_through_a_document_is_still_checked(pair):
    (reading, left), _ = pair
    text = json.dumps(measurement_document(left.values()), sort_keys=True)
    document = json.loads(text)
    forward = next(m for m in document["measurements"] if m["name"] == "ipsae_forward")
    forward["parameters"]["selection"]["binder"].pop("token_count")
    record = next(m for m in read_measurement_document(document) if m.name == "ipsae_forward")
    with pytest.raises(ValueError, match="token_count"):
        restore_selection(record, reading)


def test_a_record_without_a_group_digest_input_is_not_restored_against_any_reading(pair):
    (left_reading, left), (right_reading, _) = pair
    bare = replace(left["ipsae_forward"], inputs=())
    for reading in (left_reading, right_reading, replace(left_reading, group_digest=None)):
        with pytest.raises(ValueError, match="confidence_group_digest"):
            restore_selection(bare, reading)
    other_inputs = replace(left["ipsae_forward"], inputs=("something_else=" + "0" * 64,))
    with pytest.raises(ValueError, match="confidence_group_digest"):
        restore_selection(other_inputs, left_reading)
    empty = replace(left["ipsae_forward"], inputs=("confidence_group_digest=",))
    with pytest.raises(ValueError, match="confidence_group_digest"):
        restore_selection(empty, left_reading)
    # The digest of the reading still has to be the digest of the record.
    assert restore_selection(left["ipsae_forward"], left_reading)["rows"] == [0]


def test_a_measurement_of_a_reading_without_draw_evidence_cannot_be_restored(pair):
    (reading, _), _ = pair
    unverified = replace(reading, group_digest=None)
    rows = rows_of(unverified, "binder", "target")
    assert rows["ipsae_forward"].inputs == ()
    assert "selection" in rows["ipsae_forward"].parameters
    with pytest.raises(ValueError, match="cannot be verified"):
        restore_selection(rows["ipsae_forward"], unverified)
    with pytest.raises(ValueError, match="cannot be verified"):
        restore_selection(rows["ipsae_forward"], reading)

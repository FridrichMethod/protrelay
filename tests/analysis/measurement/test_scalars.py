"""Measurement records of geometry, TM-align, RMSD and persisted score outcomes."""

import copy
import json

import gemmi
import pytest

from protrelay.analysis.measurement import (
    project_outcome,
    project_pair_geometry,
    project_rmsd,
    project_tmalign,
)
from protrelay.analysis.structure import pair_geometry
from protrelay.contracts import Measurement
from protrelay.pipeline import ParentOutcome, read_scores, write_scores


def chain(name, positions):
    result = gemmi.Chain(name)
    for index, value in enumerate(positions):
        residue = gemmi.Residue()
        residue.name = "GLY"
        residue.seqid = gemmi.SeqId(5 + index, " ")
        atom = gemmi.Atom()
        atom.name, atom.element, atom.pos = "CA", gemmi.Element("C"), gemmi.Position(*value)
        atom.occ = 1.0
        residue.add_atom(atom)
        result.add_residue(residue)
    return result


def by_name(rows):
    return {row.name: row for row in rows}


def test_pair_geometry_scalars_become_records_and_the_contact_set_stays():
    record = pair_geometry(chain("U", [(0, 0, 0)]), chain("V", [(4.5, 0, 0), (0, 0, 2)]))
    before = copy.deepcopy(record)
    rows = by_name(project_pair_geometry(record, inputs={"first": "a" * 64, "second": "b" * 64}))
    assert list(rows) == [
        "min_distance_A",
        "max_vdw_overlap_A",
        "contact_atom_pairs",
        "severe_overlap_atom_pairs",
    ]
    assert rows["min_distance_A"].value == 2
    assert rows["min_distance_A"].units == "angstrom"
    assert rows["contact_atom_pairs"].value == 1 and rows["contact_atom_pairs"].units == "count"
    assert {row.evaluator for row in rows.values()} == {"heavy-atom-vdw-v1"}
    parameters = rows["contact_atom_pairs"].parameters
    assert parameters["contact_cutoff_A"] == 4.5
    assert parameters["contact_comparison"] == "<"
    assert parameters["chains"] == ["U", "V"] and parameters["atom_names"] == "heavy"
    assert rows["severe_overlap_atom_pairs"].parameters["severe_overlap_comparison"] == ">"
    assert rows["min_distance_A"].inputs == ("first=" + "a" * 64, "second=" + "b" * 64)
    # The categorical contact set is not a scalar and is not projected.
    assert "contact_residue_pairs" not in rows
    assert record == before
    json.dumps([row.parameters for row in rows.values()])


def test_a_zero_count_is_a_measured_zero():
    record = pair_geometry(chain("U", [(0, 0, 0)]), chain("V", [(30, 0, 0)]))
    rows = by_name(project_pair_geometry(record, inputs={"first": "a", "second": "b"}))
    assert rows["contact_atom_pairs"].value == 0
    assert rows["contact_atom_pairs"].availability == "measured"
    assert rows["min_distance_A"].value == 30


def test_a_geometry_record_without_input_identities_is_refused():
    record = pair_geometry(chain("U", [(0, 0, 0)]), chain("V", [(30, 0, 0)]))
    with pytest.raises(ValueError, match="input"):
        project_pair_geometry(record, inputs={})
    with pytest.raises(ValueError, match="input"):
        project_pair_geometry(record, inputs={"first": ""})


TMALIGN = {
    "tm_scores": [0.8, 0.4],
    "lengths": [2, 4],
    "coverage": [1, 0.5],
    "aligned_length": 2,
    "software_version": "20220412",
    "inputs": [
        {"sha256": "l" * 64, "chain": "U", "author_residues": ["7", "8"]},
        {"sha256": "r" * 64, "chain": "V", "author_residues": ["11", "12", "13", "14"]},
    ],
    "executable_sha256": "e" * 64,
    "evaluator": "tmalign-chain-ca-v1",
}


def test_tmalign_scores_and_coverages_keep_their_left_and_right_normalization():
    before = copy.deepcopy(TMALIGN)
    rows = by_name(project_tmalign(TMALIGN))
    assert list(rows) == [
        "tm_score_left",
        "tm_score_right",
        "coverage_left",
        "coverage_right",
        "aligned_length",
    ]
    assert (rows["tm_score_left"].value, rows["tm_score_right"].value) == (0.8, 0.4)
    assert (rows["coverage_left"].value, rows["coverage_right"].value) == (1, 0.5)
    assert rows["tm_score_left"].units == "dimensionless"
    assert rows["coverage_right"].units == "fraction"
    assert rows["aligned_length"].value == 2 and rows["aligned_length"].units == "count"
    assert rows["tm_score_left"].evaluator == "tmalign-chain-ca-v1"
    parameters = rows["tm_score_left"].parameters
    assert parameters["normalized_by"] == "left_chain_length"
    assert parameters["chains"] == ["U", "V"]
    assert parameters["software_version"] == "20220412"
    assert rows["tm_score_right"].parameters["normalized_by"] == "right_chain_length"
    assert rows["tm_score_left"].inputs == (
        "executable_sha256=" + "e" * 64,
        "left=" + "l" * 64,
        "right=" + "r" * 64,
    )
    assert TMALIGN == before


def test_a_malformed_tmalign_record_is_refused():
    with pytest.raises(ValueError, match="tm_scores"):
        project_tmalign({**TMALIGN, "tm_scores": [0.8]})
    with pytest.raises(ValueError, match="outside"):
        project_tmalign({**TMALIGN, "tm_scores": [0.8, 1.4]})
    with pytest.raises(ValueError, match="finite number"):
        project_tmalign({**TMALIGN, "tm_scores": [True, 0.4]})


@pytest.mark.parametrize(
    ("mode", "evaluator"),
    [
        ("aligned", "kabsch-rmsd-v1"),
        ("fixed", "fixed-frame-rmsd-v1"),
        ("fitted_pose", "fitted-pose-rmsd-v1"),
    ],
)
def test_rmsd_is_an_angstrom_record_of_its_named_evaluator(mode, evaluator):
    row = project_rmsd(1.25, mode=mode, inputs={"model": "m" * 64, "reference": "r" * 64})
    assert (row.name, row.value, row.units, row.evaluator) == (
        "rmsd_A",
        1.25,
        "angstrom",
        evaluator,
    )
    assert row.availability == "measured"
    assert row.inputs == ("model=" + "m" * 64, "reference=" + "r" * 64)
    assert project_rmsd(0.0, mode=mode, inputs={"model": "m"}).value == 0.0


def test_rmsd_refuses_a_negative_a_bool_an_unknown_mode_and_keeps_none_missing():
    with pytest.raises(ValueError, match="outside"):
        project_rmsd(-0.5, mode="aligned", inputs={"model": "m"})
    with pytest.raises(ValueError, match="finite number"):
        project_rmsd(True, mode="aligned", inputs={"model": "m"})
    with pytest.raises(ValueError, match="mode"):
        project_rmsd(1.0, mode="best", inputs={"model": "m"})
    row = project_rmsd(None, mode="aligned", inputs={"model": "m"})
    assert (row.value, row.availability, row.reason) == (None, "unavailable", "not_measured")


def outcome(**change):
    fields = {
        "parent_id": "p1",
        "prediction_id": "pred-1",
        "disposition": "advance",
        "measurements": {"ipsae_min": 0.5, "delta_G": -3.0, "clashes": 0, "rmsd_A": None},
        "evaluator": "screen-v1",
        "parameters": {"cutoff": 10.0},
        "inputs": {"scores": "s" * 64, "structure": "t" * 64},
    }
    return ParentOutcome(**{**fields, **change})


def test_every_outcome_measurement_stays_a_record_including_missing_negative_and_zero():
    record = outcome()
    rows = project_outcome(record, units={"ipsae_min": "dimensionless", "rmsd_A": "angstrom"})
    assert [row.name for row in rows] == ["clashes", "delta_G", "ipsae_min", "rmsd_A"]
    named = by_name(rows)
    assert named["delta_G"].value == -3.0 and named["delta_G"].availability == "measured"
    assert named["clashes"].value == 0 and named["clashes"].availability == "measured"
    assert named["rmsd_A"].value is None
    assert named["rmsd_A"].availability == "unavailable"
    assert named["rmsd_A"].reason == "missing_in_outcome"
    assert named["ipsae_min"].units == "dimensionless" and named["rmsd_A"].units == "angstrom"
    assert named["delta_G"].units == "unspecified"
    assert {row.evaluator for row in rows} == {"screen-v1"}
    assert named["delta_G"].parameters == {"cutoff": 10.0}
    assert named["delta_G"].inputs == (
        "parent_id=p1",
        "prediction_id=pred-1",
        "scores=" + "s" * 64,
        "structure=" + "t" * 64,
    )
    assert len(rows) == len(record.measurements)


def test_an_outcome_projection_does_not_change_the_score_or_its_receipt(tmp_path):
    record = outcome()
    score_id = record.score_id
    project_outcome(record)
    assert record.score_id == score_id
    path = tmp_path / "scores.json"
    write_scores([record], path)
    before = path.read_bytes()
    (read,) = read_scores(path)
    rows = project_outcome(read)
    assert [row.value for row in rows] == [0, -3.0, 0.5, None]
    assert path.read_bytes() == before and read.score_id == score_id


def test_an_outcome_with_unknown_units_for_a_name_is_refused():
    with pytest.raises(ValueError, match="units"):
        project_outcome(outcome(), units={"not_a_measurement": "count"})
    with pytest.raises(ValueError, match="units"):
        project_outcome(outcome(), units={"ipsae_min": ""})


def test_records_are_measurements():
    row = project_rmsd(1.0, mode="aligned", inputs={"model": "m"})
    assert isinstance(row, Measurement)


def test_projected_score_cannot_substitute_another_parent_identity():
    score = ParentOutcome("p", "f", "control", {"x": 1.0}, "e", {}, {"parent_id": "other"})
    with pytest.raises(ValueError, match="parent_id"):
        project_outcome(score)

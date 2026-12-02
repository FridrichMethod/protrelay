"""Public scalar functions keep their return types and keys beside the Measurement projection."""

import gemmi
import numpy as np
import pytest

from protrelay.analysis.diversity import _tmalign_output, single_linkage
from protrelay.analysis.measurement import project_outcome
from protrelay.analysis.structure import fitted_pose_rmsd, pair_geometry, rmsd
from protrelay.contracts import Measurement
from protrelay.pipeline import ParentOutcome


def chain(name, positions):
    result = gemmi.Chain(name)
    for index, value in enumerate(positions):
        residue = gemmi.Residue()
        residue.name = "GLY"
        residue.seqid = gemmi.SeqId(1 + index, " ")
        atom = gemmi.Atom()
        atom.name, atom.element, atom.pos = "CA", gemmi.Element("C"), gemmi.Position(*value)
        atom.occ = 1.0
        residue.add_atom(atom)
        result.add_residue(residue)
    return result


def test_pair_geometry_keeps_its_keys_and_scalar_types():
    record = pair_geometry(chain("U", [(0, 0, 0)]), chain("V", [(3, 0, 0)]))
    assert set(record) == {
        "min_distance_A",
        "max_vdw_overlap_A",
        "contact_atom_pairs",
        "severe_overlap_atom_pairs",
        "contact_residue_pairs",
        "contact_cutoff_A",
        "severe_overlap_cutoff_A",
        "chains",
        "atom_names",
        "evaluator",
    }
    assert type(record["min_distance_A"]) is float and type(record["contact_atom_pairs"]) is int
    assert record["contact_residue_pairs"] == [["1", "1"]]
    assert (record["contact_cutoff_A"], record["severe_overlap_cutoff_A"]) == (4.5, 1.0)


def test_rmsd_functions_return_plain_floats_in_angstroms():
    points = np.array([[0.0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3]])
    assert type(rmsd(points, points)) is float
    assert rmsd(points, points, align=False) == 0.0
    shifted = points + [3.0, 4.0, 0.0]
    assert rmsd(points, shifted, align=False) == pytest.approx(5.0)
    assert rmsd(points, shifted) == pytest.approx(0.0, abs=1e-12)
    assert type(fitted_pose_rmsd(points, shifted, points, shifted)) is float


def test_tmalign_parsing_keeps_its_keys_and_orientation():
    text = (
        "TM-align (Version 20220412)\nLength of Chain_1: 2 residues\nLength of Chain_2: 4 residues\n"
        "Aligned length= 2, RMSD= 0.6\nTM-score= 0.4 (if normalized by length of Chain_2)\n"
        "TM-score= 0.8 (if normalized by length of Chain_1)\n"
    )
    record = _tmalign_output(text, [2, 4])
    assert set(record) == {"tm_scores", "lengths", "coverage", "aligned_length", "software_version"}
    assert record["tm_scores"] == [0.8, 0.4] and record["coverage"] == [1.0, 0.5]


def test_single_linkage_returns_a_plain_member_to_representative_map():
    pair = {"tm_scores": [0.9, 0.9], "coverage": [1.0, 1.0]}
    result = single_linkage("AB", {("A", "B"): pair}, minimum_tm=0.5, minimum_coverage=0.5)
    assert type(result) is dict and result == {"A": "A", "B": "A"}


def test_bool_and_nonfinite_values_are_refused_where_they_always_were():
    outcome = {
        "parent_id": "p",
        "prediction_id": "f",
        "disposition": "keep",
        "evaluator": "e",
        "parameters": {},
        "inputs": {"x": "y"},
    }
    for bad in (True, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite scalar"):
            ParentOutcome(measurements={"a": bad}, **outcome)
        with pytest.raises(ValueError, match="finite number"):
            Measurement("a", bad, "count", "e", {}, ())
    kept = ParentOutcome(measurements={"zero": 0, "gap": None, "below": -1.5}, **outcome)
    assert kept.measurements == {"zero": 0, "gap": None, "below": -1.5}
    rows = {row.name: row for row in project_outcome(kept)}
    assert (rows["zero"].value, rows["gap"].value, rows["below"].value) == (0, None, -1.5)
    assert len(rows) == 3

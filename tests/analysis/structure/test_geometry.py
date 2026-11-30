import gemmi
import numpy as np
import pytest

from protrelay.analysis.structure import (
    backbone_coordinates,
    coordinates,
    fitted_pose_rmsd,
    kabsch_fit,
    pair_geometry,
    rmsd,
)


def test_self_fit_and_target_fit_separate_displaced_pose():
    anchors = np.array(
        [[1.0, 2.0, 0.0], [3.0, 0.0, 4.0], [0.0, 5.0, 6.0], [1.0, 3.0, 7.0]]
    )
    rotation = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    observed = anchors @ rotation.T + [20, 30, 15]
    r, t = kabsch_fit(anchors, observed)
    np.testing.assert_allclose(anchors @ r.T + t, observed)
    assert np.linalg.det(r) == pytest.approx(1.0)
    # Self alignment cannot detect a pure translation of the measured selection.
    ligand = anchors + [1, 1, 1]
    shifted = ligand @ rotation.T + [21, 30, 15]
    assert rmsd(ligand, shifted) == pytest.approx(0, abs=1e-12)
    assert fitted_pose_rmsd(anchors, observed, ligand, shifted) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="noncollinear"):
        fitted_pose_rmsd(anchors[:2], observed[:2], ligand, shifted)
    assert rmsd(anchors, anchors * [-1, 1, 1]) > 0.1


def _chain(name, positions, *, insertion=False):
    chain = gemmi.Chain(name)
    for index, value in enumerate(positions):
        res = gemmi.Residue()
        res.name = "GLY"
        res.seqid = gemmi.SeqId(5 + index, "A" if insertion else " ")
        atom = gemmi.Atom()
        atom.name, atom.element, atom.pos = (
            "CA",
            gemmi.Element("C"),
            gemmi.Position(*value),
        )
        atom.occ = 1.0
        res.add_atom(atom)
        chain.add_residue(res)
    return chain


def test_contacts_and_correspondence_preserve_insertion_code_and_boundaries():
    left = _chain("U", [(0, 0, 0)], insertion=True)
    right = _chain("V", [(4.5, 0, 0), (0, 0, 2)])
    record = pair_geometry(left, right)
    assert record["contact_residue_pairs"] == [["5A", "6"]]
    assert record["contact_atom_pairs"] == record["severe_overlap_atom_pairs"] == 1
    assert record["min_distance_A"] == 2
    assert record["chains"] == ["U", "V"]
    np.testing.assert_array_equal(
        coordinates(right, ["6", "5"]), [[0, 0, 2], [4.5, 0, 0]]
    )
    with pytest.raises(ValueError, match="Missing required residue"):
        coordinates(left, ["5"])
    with pytest.raises(ValueError, match="Missing required atom"):
        backbone_coordinates(right)
    with pytest.raises(ValueError, match="finite"):
        pair_geometry(left, right, contact_cutoff=np.nan)


def test_incomplete_or_ambiguous_input():
    with pytest.raises(ValueError, match="equal-length"):
        rmsd([[0, 0, 0]], [[0, 0, 0], [1, 2, 3]])
    chain = _chain("X", [(0, 0, 0)])
    chain[0][0].altloc = "A"
    with pytest.raises(ValueError, match="alternate"):
        coordinates(chain)

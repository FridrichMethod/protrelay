import math

import gemmi
import numpy as np
import pytest

from protrelay.analysis.structure import (
    backbone_coordinates,
    coordinates,
    fitted_pose_rmsd,
    kabsch_fit,
    mmcif_document,
    pair_geometry,
    pdb_text,
    read_structure,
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


def _cif(path, rows):
    tags = (
        "group_PDB id type_symbol label_atom_id label_alt_id label_comp_id label_asym_id "
        "label_entity_id label_seq_id pdbx_PDB_ins_code Cartn_x Cartn_y Cartn_z occupancy "
        "B_iso_or_equiv auth_seq_id auth_asym_id pdbx_PDB_model_num"
    ).split()
    atoms = [
        f"ATOM {serial} C CA . GLY A 1 {index} ? {index}.0 0 0 1.00 {b} {index} {chain} 1"
        for index, (serial, chain, b) in enumerate(rows, 1)
    ]
    path.write_text("\n".join(["data_x", "loop_", *(f"_atom_site.{t}" for t in tags), *atoms]) + "\n")
    return path


def test_a_missing_b_factor_stays_missing_through_read_and_write(tmp_path):
    # gemmi alone reads "." and "?" as 20.0, which no source states.
    rows = [(7, "A", "."), (3, "A", "12.50"), (9, "B", "?"), (4, "B", "nan")]
    structure = read_structure(_cif(tmp_path / "x.cif", rows))

    values = [a.b_iso for c in structure[0] for r in c for a in r]
    assert [math.isnan(v) for v in values] == [True, False, True, True]
    assert values[1] == 12.5
    block = mmcif_document(structure).sole_block()
    assert list(block.find_values("_atom_site.B_iso_or_equiv")) == [".", "12.5", ".", "."]
    records = [line for line in pdb_text(structure).split("\n") if line.startswith("ATOM")]
    assert [line[60:66] for line in records] == [" " * 6, " 12.50", " " * 6, " " * 6]
    assert {len(line) for line in records} == {80}


def test_a_missing_b_factor_must_belong_to_one_atom(tmp_path):
    with pytest.raises(ValueError, match="_atom_site.id"):
        read_structure(_cif(tmp_path / "x.cif", [(1, "A", "."), (1, "A", "12.50")]))

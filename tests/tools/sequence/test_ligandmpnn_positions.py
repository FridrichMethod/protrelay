"""Placing FASTA positions on PDB residues and the native selector grammar.

The numbering tables come from the real converter and the PDB reader on the handoff fixtures;
the expected positions are written out by hand from the fixture README.
"""

from pathlib import Path

import pytest

from protrelay.tools.sequence.ligandmpnn import _positions as positions
from protrelay.tools.sequence.ligandmpnn._structure import convert_to_pdb, read_numbering

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "handoff"


def table(tmp_path, name, **options):
    conversion = convert_to_pdb(FIXTURES / name, tmp_path / "out.pdb", **options)
    return conversion.numbering, conversion.chain_sequences


def test_every_position_is_placed_on_the_residue_that_spells_it(tmp_path):
    numbering, sequences = table(tmp_path, "negative_insertion.cif")
    placed = positions.place(numbering, sequences)
    sites = placed["A"]
    assert [s.name for s in sites] == ["A-2", "A-1", "A0", "A1", "A1A", "A1B", "A2"]
    assert [s.index for s in sites] == list(range(7))
    assert all(s.source == s.name for s in sites)


def test_a_chain_map_is_reported_as_the_source_residue(tmp_path):
    numbering, sequences = table(tmp_path, "multichar_chains.cif", chain_map={"AA": "B", "BB": "C"})
    placed = positions.place(numbering, sequences)
    assert [s.label for s in placed["B"]] == [
        "B1, source AA:1",
        "B2, source AA:2",
        "B3, source AA:3",
    ]
    assert [s.label for s in placed["A"]] == ["A1", "A2"]
    assert [s.name for s in placed["C"]] == ["C1", "C2"]


def test_a_pdb_is_read_into_the_same_table_without_writing_anything(tmp_path):
    rows, sequences = read_numbering(FIXTURES / "design_clean.pdb")
    assert dict(sequences) == {"A": "AGS", "B": "AGS"}
    placed = positions.place(rows, sequences)
    assert [s.name for s in placed["B"]] == ["B1", "B2", "B3"]
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("sequence", "message"),
    [
        ("AG", "3 protein residues in the numbering table but 2 in the native sequence"),
        ("AGT", "spell 'AGS', not the native sequence 'AGT'"),
    ],
)
def test_positions_that_cannot_be_placed_are_refused(tmp_path, sequence, message):
    numbering, _ = table(tmp_path, "identical_chains.cif")
    with pytest.raises(positions.PositionError, match=message):
        positions.place(numbering, [("A", sequence)])


def test_only_the_named_chains_are_placed(tmp_path):
    numbering, _ = table(tmp_path, "identical_chains.cif")
    sequences = [("A", "AGS"), ("B", "AG")]  # chain B has a residue the vendor does not read
    with pytest.raises(positions.PositionError, match="Chain B has 3 protein residues"):
        positions.place(numbering, sequences)
    placed = positions.place(numbering, sequences, chains=["A"])
    assert list(placed) == ["A"] and [s.name for s in placed["A"]] == ["A1", "A2", "A3"]
    with pytest.raises(positions.PositionError, match="Chain B has 3 protein residues"):
        positions.place(numbering, sequences, chains=["A", "B"])
    assert positions.place(numbering, sequences, chains=[]) == {}


def test_a_ligand_does_not_shift_the_positions_of_a_chain(tmp_path):
    numbering, sequences = table(tmp_path, "ligand_mg.cif")
    placed = positions.place(numbering, sequences)
    assert [s.name for s in placed["A"]] == ["A1", "A2"]


@pytest.mark.parametrize(
    ("fixed", "redesigned", "held"),
    [
        ((), (), []),
        (("A1A",), (), [4]),
        (("A1A", "A-2", "Z9"), (), [0, 4]),
        ((), ("A0",), [0, 1, 3, 4, 5, 6]),
        ((), ("A0", "A1B", "A9"), [0, 1, 3, 4, 6]),
        ((), ("A9",), [0, 1, 2, 3, 4, 5, 6]),
    ],
)
def test_the_native_selector_grammar_decides_which_positions_are_held(
    tmp_path, fixed, redesigned, held
):
    numbering, sequences = table(tmp_path, "negative_insertion.cif")
    placed = positions.place(numbering, sequences)
    result = positions.fixed_positions(placed, ["A"], fixed, redesigned)
    assert [i for _, pairs in result for i, _ in pairs] == held


def test_only_the_designed_chains_carry_positions(tmp_path):
    numbering, sequences = table(tmp_path, "identical_chains.cif")
    placed = positions.place(numbering, sequences)
    assert positions.fixed_positions(placed, ["A"], ["B2"]) == ()
    assert positions.fixed_positions(placed, ["A", "B"], ["B2"]) == (("B", ((1, "B2"),)),)
    assert positions.fixed_positions(placed, ["B"], [], ["A1"]) == (
        ("B", ((0, "B1"), (1, "B2"), (2, "B3"))),
    )


def test_a_changed_fixed_position_is_named_and_an_unchanged_one_passes():
    fixed = (("A", ((0, "A1"), (2, "A3, source X:9"))),)
    positions.check_fixed(fixed, {"A": "AGS"}, {"A": "ACS"}, "draw 1")
    with pytest.raises(
        positions.PositionError, match=r"draw 1: chain A position 3 \(A3, source X:9\)"
    ):
        positions.check_fixed(fixed, {"A": "AGS"}, {"A": "AGT"}, "draw 1")


def test_the_statement_a_result_carries_reads_back_for_the_designed_chains():
    fixed = (("A", ((0, "A1"), (3, "A4"))),)
    statement = positions.as_statement(fixed)
    assert statement == {"A": [[0, "A1"], [3, "A4"]]}
    assert positions.stated(statement, ["A", "B"], ["A"]) == fixed
    assert positions.stated(statement, ["A", "B"], ["B"]) == ()

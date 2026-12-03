"""A PDB call whose selectors cannot be placed on residues is refused by `prepare`.

LigandMPNN lists a residue in its FASTA only when the residue has a CA atom of occupancy above 0
on a blank or `A` alternate location. A chain that holds a protein residue without one cannot be
placed on residues, so a selector that names it can never be checked in a draw. The numbering
table is read from the input PDB, which `prepare` has at hand, so the refusal does not depend on
the native run: `collect` would refuse every draw of such a call, and `prepare` refuses it before
the run (an mmCIF call is refused by `prepare` too). The calls are the real `prepare` and
`collect`; the native FASTA files are stand-ins. Fixture evidence for the readers only: no native
tool ran.
"""

import pytest

from protrelay.pipeline import sequence_view

ONE = [{"count": 1, "temperature": 0.1, "seed_offset": 0}]
ROWS = [("A", i, "", n) for i, n in enumerate(["ALA", "GLY", "SER", "VAL"], 1)] + [
    ("B", i, "", n) for i, n in enumerate(["LEU", "GLY", "TRP"], 1)
]
COUNT = "Chain A has 4 protein residues in the numbering table but 3 in the native sequence"
PREFIX = "Residue selectors cannot be checked in the draws"
BEFORE = "refused before the native run"


def structure(selection, tmp_path, how):
    """Chains A (ALA GLY SER VAL) and B (LEU GLY TRP); `how` spoils the CA atom of A2."""
    path = selection.write_pdb(tmp_path / "s.pdb", ROWS)
    if how == "missing":
        selection.edit_ca(path, "A", 2)
    elif how == "occupancy 0":
        selection.edit_ca(path, "A", 2, 0.0)
    elif how == "altloc B":
        text = path.read_text().splitlines()
        text = [
            line[:16] + "B" + line[17:] if line[12:26] == " CA  GLY A   2" else line
            for line in text
        ]
        path.write_text("\n".join(text) + "\n")
    else:
        assert how == "intact"
    return path


def prepare(selection, tmp_path, path, **selectors):
    return selection.prepare(tmp_path, str(path), chains=["A", "B"], plan=ONE, **selectors)


@pytest.mark.parametrize("how", ["missing", "occupancy 0", "altloc B"])
@pytest.mark.parametrize(
    "selectors",
    [
        {"fixed_residues": ["A1"]},
        {"fixed_residues": ["B1", "A4"]},
        {"redesigned_residues": ["A3"]},
        {"redesigned_residues": ["B2", "A1"]},
    ],
)
def test_a_selector_on_a_chain_with_a_residue_without_ca_is_refused_by_prepare(
    tmp_path, selection, how, selectors
):
    path = structure(selection, tmp_path, how)
    with pytest.raises(ValueError, match=PREFIX) as error:
        prepare(selection, tmp_path, path, **selectors)
    assert COUNT in str(error.value) and BEFORE in str(error.value), str(error.value)
    assert not (tmp_path / "lm" / "native").exists()


@pytest.mark.parametrize("how", ["missing", "occupancy 0", "altloc B"])
def test_the_calls_the_vendor_run_can_check_are_still_prepared_and_collected(
    tmp_path, selection, how
):
    """The unchanged positive controls: no selector, or selectors on the other chain only."""
    path = structure(selection, tmp_path, how)
    plain = prepare(selection, tmp_path / "plain", path)
    assert selection.collect(plain, "ASV:LGW", [["WWW:LGW"]], temperature=0.1).state == "complete"

    named_b = prepare(selection, tmp_path / "b", path, fixed_residues=["B1"])
    result = selection.collect(named_b, "ASV:LGW", [["WWW:LGW"]], temperature=0.1)
    assert result.state == "complete", result.metadata
    assert result.metadata["fixed_positions"] == {"B": [[0, "B1"]]}
    (draw,) = sequence_view(result, chain_order=["A", "B"], designed_chains=["A", "B"]).draws
    assert draw.fixed_positions == (("B", ((0, "B1"),)),)

    other = prepare(selection, tmp_path / "other", path, redesigned_residues=["B2"])
    result = selection.collect(other, "ASV:LGW", [["ASV:LAW"]], temperature=0.1)
    assert result.state == "complete", result.metadata


def test_an_intact_structure_with_selectors_is_prepared_and_collected(tmp_path, selection):
    path = structure(selection, tmp_path, "intact")
    call = prepare(selection, tmp_path, path, fixed_residues=["A1"])
    result = selection.collect(call, "AGSV:LGW", [["AWSV:LGW"]], temperature=0.1)
    assert result.state == "complete", result.metadata
    assert result.metadata["fixed_positions"] == {"A": [[0, "A1"]]}


def test_a_chain_with_a_gap_that_no_selector_names_does_not_matter(tmp_path, selection):
    """Chain A has the gap and is not designed: it is compared whole, B1 stays fixed."""
    path = structure(selection, tmp_path, "missing")
    call = selection.prepare(tmp_path, str(path), chains=["B"], plan=ONE, fixed_residues=["B1"])
    assert selection.collect(call, "ASV:LGW", [["ASV:LWW"]], temperature=0.1).state == "complete"
    assert selection.collect(call, "ASV:LGW", [["ASV:WGW"]], temperature=0.1).state == "failed"
    assert selection.collect(call, "ASV:LGW", [["WSV:LGW"]], temperature=0.1).state == "failed"


def two_ca_atoms(selection, tmp_path):
    """Residue 3 as SER on blank locations and CYS on `A`, both with CA: two FASTA positions."""
    both = [
        ("A", 1, "ALA", selection.conformer()),
        ("A", 2, "GLY", selection.conformer()),
        ("A", 3, "SER", selection.conformer(" ", 1.0)),
        ("A", 3, "CYS", selection.conformer("A", 0.5)),
    ]
    return selection.write_conformers(tmp_path / "s.pdb", both)


def test_a_table_the_input_cannot_give_is_refused_by_prepare_when_selectors_are_stated(
    tmp_path, selection
):
    """The table of this file raises, whatever the draw: `collect` would fail every call."""
    path = two_ca_atoms(selection, tmp_path)
    with pytest.raises(ValueError, match=PREFIX) as error:
        selection.prepare(tmp_path, str(path), plan=ONE, fixed_residues=["A1"])
    assert "has conflicting residues after conformer selection" in str(error.value)
    assert BEFORE in str(error.value)
    call = selection.prepare(tmp_path / "plain", str(path), plan=ONE)
    assert selection.collect(call, "AGSC", [["AWSC"]], temperature=0.1).state == "complete"


@pytest.mark.parametrize("content", [b"ATOM  caf\xc3\xa9\n", b"\x1f\x8b not a gzip stream"])
def test_an_input_the_table_cannot_read_is_refused_by_prepare_when_selectors_are_stated(
    tmp_path, selection, content
):
    path = tmp_path / "s.pdb"
    path.write_bytes(content)
    with pytest.raises(ValueError, match=PREFIX) as error:
        selection.prepare(tmp_path, str(path), plan=ONE, fixed_residues=["A1"])
    assert BEFORE in str(error.value)
    with pytest.raises(ValueError, match="Structure text must be ASCII|Invalid gzip structure"):
        selection.prepare(tmp_path / "plain", str(path), plan=ONE)


@pytest.mark.parametrize("selectors", [{"fixed_residues": ["A1"]}, {"redesigned_residues": ["A3"]}])
def test_an_mmcif_call_is_refused_by_prepare_as_before(tmp_path, selection, selectors):
    path = selection.write_cif(tmp_path / "s.cif", ROWS)
    selection.edit_ca(path, "A", 2)
    with pytest.raises(ValueError, match=PREFIX) as error:
        prepare(selection, tmp_path, path, **selectors)
    assert COUNT in str(error.value)

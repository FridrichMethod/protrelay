"""The residues LigandMPNN reads decide which positions a call can check.

LigandMPNN reads its input with ProDy's `protein` selection: a residue is a position of the FASTA
sequence when its name is one of the twenty standard amino acids or one of ProDy's modified amino
acids (the `NONSTANDARD` table of the pinned ProDy 2.4.1) and it has a CA atom, on ATOM and on
HETATM records alike. Any other residue (UNK, HYP, PCA, ORN, DAL and most modified amino acids)
is context, not a position. The native records below are what that selection leaves of each
structure; the vendor environment confirmed them. A call with `fixed_residues` or
`redesigned_residues` must keep checking positions for such structures, on the PDB route and on
the mmCIF route, through the real prepare, collect, sequence_view and apply_draw. Fixture
evidence for the readers only: no native tool ran.
"""

import dataclasses

import pytest

from protrelay.contracts import Component, Molecule
from protrelay.pipeline import apply_draw, sequence_view

ONE = [{"count": 1, "temperature": 0.1, "seed_offset": 0}]


class Structure:
    """`ALA GLY <odd> VAL LEU` in chain A (author numbers 1..5) as a PDB or an mmCIF."""

    def __init__(self, selection, tmp_path, kind, odd, *, hetero=False, **selectors):
        self.selection, self.tmp_path, self.kind = selection, tmp_path, kind
        names = ["ALA", "GLY", odd, "VAL", "LEU"]
        rows = [("A", i, "", name, hetero and i == 3) for i, name in enumerate(names, 1)]
        write = selection.write_pdb if kind == "pdb" else selection.write_cif
        path = write(tmp_path / f"s.{'pdb' if kind == 'pdb' else 'cif'}", rows)
        self.invocation = selection.prepare(tmp_path, str(path), plan=ONE, **selectors)
        self.view_kwargs = {"chain_order": ["A"], "designed_chains": ["A"]} if kind == "pdb" else {}

    def collect(self, native, draw):
        return self.selection.collect(self.invocation, native, [[draw]], temperature=0.1)

    def view(self, result):
        return sequence_view(result, **self.view_kwargs)

    def forge(self, result, native, draw):
        text = self.selection.fasta_text(
            native, [draw], temperature=0.1, seed=self.invocation.settings["seed"]
        )
        forged = self.selection.reregister(result, self.tmp_path, {"sequences": text})
        return dataclasses.replace(forged, metadata={**forged.metadata, "draws": [draw]})


@pytest.fixture(params=["pdb", "cif"])
def kind(request):
    return request.param


def refused(result, *fragments):
    assert result.state == "failed", (result.state, result.metadata)
    for fragment in fragments:
        assert fragment in result.metadata["reason"], result.metadata["reason"]


@pytest.mark.parametrize("odd", ["UNK", "HYP", "PCA", "ORN", "DAL"])
def test_an_atom_record_residue_that_prody_does_not_select_is_not_a_position(
    tmp_path, selection, kind, odd
):
    """The vendor writes AGVL: the fifth table row is not a FASTA position, A1 stays fixed."""
    call = Structure(selection, tmp_path, kind, odd, fixed_residues=["A1"])
    native = "AGVL"

    refused(
        call.collect(native, "WGVL"),
        "chain A position 1 (A1)",
        "is not released for design",
        "changed from A to W",
    )
    good = call.collect(native, "ASVA")
    assert good.state == "complete", good.metadata
    (draw,) = call.view(good).draws
    assert draw.sequences == {"A": "ASVA"}
    assert draw.fixed_positions == (("A", ((0, "A1"),)),)
    molecule = Molecule((Component("A", "protein", "AGVL", "binder"),))
    assert apply_draw(molecule, draw, {"A": "A"}).components[0].value == "ASVA"
    forged = call.forge(good, native, "WGVL")
    with pytest.raises(ValueError, match=r"chain A position 1 \(A1\)"):
        call.view(forged)
    tampered = dataclasses.replace(draw, chains=(("A", "WGVL"),), designed=(("A", "WGVL"),))
    with pytest.raises(ValueError, match=r"Designed chain A position 1 \(A1\)"):
        apply_draw(molecule, tampered, {"A": "A"})


@pytest.mark.parametrize("odd", ["UNK", "HYP"])
def test_a_redesigned_set_is_placed_on_the_residues_the_vendor_reads(
    tmp_path, selection, kind, odd
):
    call = Structure(selection, tmp_path, kind, odd, redesigned_residues=["A4"])
    native = "AGVL"
    refused(call.collect(native, "WGVL"), "chain A position 1 (A1)", "outside redesigned_residues")
    refused(call.collect(native, "AGVA"), "chain A position 4 (A5)")
    ok = call.collect(native, "AGWL")  # A4 (VAL) is the third letter of the vendor sequence
    assert ok.state == "complete", ok.metadata
    assert [i for i, _ in dict(call.view(ok).draws[0].fixed_positions)["A"]] == [0, 1, 3]


@pytest.mark.parametrize(
    ("name", "hetero"),
    [("HID", False), ("CYX", False), ("HIE", True), ("CME", True), ("MSE", True)],
)
def test_a_residue_that_prody_selects_is_a_position_read_as_x(
    tmp_path, selection, kind, name, hetero
):
    """ProDy selects these names (X in the sequence) whatever the record type, in place."""
    call = Structure(selection, tmp_path, kind, name, hetero=hetero, fixed_residues=["A1"])
    native = "AGXVL"
    refused(call.collect(native, "WGXVL"), "chain A position 1 (A1)", "changed from A to W")
    good = call.collect(native, "AGSVL")  # the residue is designed: X becomes a letter
    assert good.state == "complete", good.metadata
    (draw,) = call.view(good).draws
    assert draw.sequences == {"A": "AGSVL"} and draw.fixed_positions == (("A", ((0, "A1"),)),)

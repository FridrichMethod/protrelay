"""Alternate locations and occupancy decide which residues LigandMPNN reads of a PDB.

LigandMPNN reads a PDB with ProDy 2.4.1 (`parsePDB` keeps the atoms with a blank or `A` alternate
location, then atoms of occupancy above 0 are selected and the `protein` residues with a CA atom
are the FASTA positions). A residue whose atoms all carry another alternate location (`B`, `1`)
is not read, and of two residues that share a number (microheterogeneity) the one on `A` atoms is
read, whichever the file lists first. The native records below are what the vendor environment
(ProDy 2.4.1, the real `parse_PDB`) read from these files. A call with `fixed_residues` or
`redesigned_residues` must place its positions on the residues the vendor reads, through the real
prepare, collect, sequence_view and apply_draw. Fixture evidence for the readers only: no native
tool ran.
"""

import dataclasses
import random

import pytest

from protrelay.contracts import Component, Molecule
from protrelay.pipeline import apply_draw, sequence_view
from protrelay.tools.sequence.ligandmpnn import _structure
from protrelay.tools.sequence.ligandmpnn._structure import (
    StructureConversionError,
    convert_to_pdb,
    read_numbering,
)

ONE = [{"count": 1, "temperature": 0.1, "seed_offset": 0}]
NAMES = ["ALA", "GLY", "SER", "VAL", "LEU"]


class Call:
    """`ALA GLY SER VAL LEU` (chain A, numbers 1..5) with `edits` replacing residues by number."""

    def __init__(self, selection, tmp_path, kind, edits, **selectors):
        self.selection, self.tmp_path, self.kind = selection, tmp_path, kind
        items = []
        for number, name in enumerate(NAMES, 1):
            items.extend(edits.get(number, [("A", number, name, selection.conformer())]))
        suffix = "pdb" if kind == "pdb" else "cif"
        path = selection.write_conformers(tmp_path / f"s.{suffix}", items)
        self.invocation = selection.prepare(tmp_path, str(path), plan=ONE, **selectors)
        self.view_kwargs = {"chain_order": ["A"], "designed_chains": ["A"]} if kind == "pdb" else {}

    def collect(self, native, draw):
        return self.selection.collect(self.invocation, native, [[draw]], temperature=0.1)

    def view(self, result):
        return sequence_view(result, **self.view_kwargs)


def residue(number, name, *conformers):
    """One residue item whose atoms are the rows of the given conformers, in order."""
    return ("A", number, name, [row for rows in conformers for row in rows])


def refused(result, *fragments):
    assert result.state == "failed", (result.state, result.metadata)
    for fragment in fragments:
        assert fragment in result.metadata["reason"], result.metadata["reason"]


@pytest.mark.parametrize("label", ["B", "1", "C", "a"])
def test_a_residue_whose_atoms_all_carry_another_altloc_is_not_a_position(
    tmp_path, selection, label
):
    """The vendor writes AGVL: A3 is no position, A1 stays fixed and a draw cannot change it."""
    only = selection.conformer(label, 0.5)
    call = Call(selection, tmp_path, "pdb", {3: [residue(3, "SER", only)]}, fixed_residues=["A1"])
    native = "AGVL"

    refused(
        call.collect(native, "WGVL"),
        "chain A position 1 (A1)",
        "is not released for design",
        "changed from A to W",
    )
    good = call.collect(native, "AWVA")
    assert good.state == "complete", good.metadata
    assert good.metadata["fixed_positions"] == {"A": [[0, "A1"]]}
    (draw,) = call.view(good).draws
    assert draw.sequences == {"A": "AWVA"} and draw.fixed_positions == (("A", ((0, "A1"),)),)
    molecule = Molecule((Component("A", "protein", "AGVL", "binder"),))
    assert apply_draw(molecule, draw, {"A": "A"}).components[0].value == "AWVA"
    tampered = dataclasses.replace(draw, chains=(("A", "WGVL"),), designed=(("A", "WGVL"),))
    with pytest.raises(ValueError, match=r"Designed chain A position 1 \(A1\)"):
        apply_draw(molecule, tampered, {"A": "A"})


def test_the_positions_after_a_dropped_residue_carry_the_vendor_numbering(tmp_path, selection):
    only = selection.conformer("B", 1.0)
    call = Call(
        selection, tmp_path, "pdb", {3: [residue(3, "SER", only)]}, redesigned_residues=["A4"]
    )
    refused(call.collect("AGVL", "AGVA"), "chain A position 4 (A5)", "outside redesigned_residues")
    good = call.collect("AGVL", "AGWL")  # A4 (VAL) is the third letter of the vendor sequence
    assert good.state == "complete", good.metadata
    assert good.metadata["fixed_positions"] == {"A": [[0, "A1"], [1, "A2"], [3, "A5"]]}


@pytest.mark.parametrize("b_first", [True, False])
def test_microheterogeneity_is_read_from_the_a_conformer_whatever_the_file_order(
    tmp_path, selection, b_first
):
    """SER on A atoms and CYS on B atoms at A3: the vendor reads SER in both file orders."""
    ser = residue(3, "SER", selection.conformer("A", 0.5))
    cys = residue(3, "CYS", selection.conformer("B", 0.5))
    call = Call(
        selection,
        tmp_path,
        "pdb",
        {3: [cys, ser] if b_first else [ser, cys]},
        fixed_residues=["A1"],
    )
    native = "AGSVL"

    refused(call.collect(native, "WGSVL"), "chain A position 1 (A1)", "changed from A to W")
    good = call.collect(native, "AGCVL")  # the designed A3 may become C
    assert good.state == "complete", good.metadata
    (draw,) = call.view(good).draws
    assert draw.fixed_positions == (("A", ((0, "A1"),)),)


def test_a_ca_atom_on_another_altloc_leaves_a_residue_the_call_cannot_place(tmp_path, selection):
    """The vendor reads no CA for A3, so it is no FASTA position and the table cannot place it.

    The input PDB decides it, so `prepare` refuses the call before the native run.
    """
    backbone = selection.conformer(" ", 1.0, ("N", "C", "O"))
    ca = selection.conformer("B", 1.0, ("CA",))
    items = {3: [residue(3, "SER", backbone[:1], ca, backbone[1:])]}
    with pytest.raises(ValueError, match="cannot be checked in the draws") as error:
        Call(selection, tmp_path, "pdb", items, fixed_residues=["A1"])
    for fragment in (
        "Chain A has 5 protein residues in the numbering table but 4 in the native sequence",
        "refused before the native run",
    ):
        assert fragment in str(error.value), str(error.value)


def test_a_conformer_pair_on_a_and_b_is_read_from_a_in_either_order(tmp_path, selection):
    """The unchanged positive control: A and B conformers of one residue name, B listed first."""
    both = [*selection.conformer("B", 0.4), *selection.conformer("A", 0.6)]
    call = Call(selection, tmp_path, "pdb", {3: [("A", 3, "SER", both)]}, fixed_residues=["A1"])
    native = "AGSVL"
    refused(call.collect(native, "WGSVL"), "chain A position 1 (A1)")
    good = call.collect(native, "AWSVL")
    assert good.state == "complete", good.metadata
    assert good.metadata["fixed_positions"] == {"A": [[0, "A1"]]}


def test_a_call_without_selectors_places_nothing_whatever_the_altlocs(tmp_path, selection):
    only = selection.conformer("B", 1.0)
    call = Call(selection, tmp_path, "pdb", {3: [residue(3, "SER", only)]})
    good = call.collect("AGVL", "WGVL")
    assert good.state == "complete" and not good.metadata.get("fixed_positions")


@pytest.mark.parametrize(
    ("policy", "first", "second", "native"),
    [("first", 0.4, 0.6, "AGCVL"), ("highest-occupancy", 0.3, 0.7, "AGSVL")],
)
def test_the_mmcif_route_places_positions_on_the_conformer_its_policy_keeps(
    tmp_path, selection, policy, first, second, native
):
    """The converter writes one conformer, so ProDy reads what the table lists (the oracle run)."""
    cys = residue(3, "CYS", selection.conformer("B", first))
    ser = residue(3, "SER", selection.conformer("A", second))
    call = Call(
        selection,
        tmp_path,
        "cif",
        {3: [cys, ser]},
        fixed_residues=["A1"],
        structure={"altloc": policy},
    )
    refused(
        call.collect(native, "W" + native[1:]), "chain A position 1 (A1)", "changed from A to W"
    )
    good = call.collect(native, "AW" + native[2:])
    assert good.state == "complete", good.metadata
    (draw,) = call.view(good).draws
    assert draw.sequences == {"A": "AW" + native[2:]}
    assert draw.fixed_positions == (("A", ((0, "A1"),)),)


def prody_reading(text):
    """What ProDy 2.4.1 reads from PDB text, written from its rules and independent of gemmi.

    `parsePDB` keeps the atoms whose alternate location is blank or `A`; a residue (chain,
    number, insertion code) is `protein` when a kept CA atom bears a name ProDy selects; the
    FASTA lists the kept CA atoms of such residues whose occupancy is above 0, in file order.
    Returns `{chain: [(number + icode, residue name)]}`.
    """
    atoms = [
        (line[21], int(line[22:26]), line[26].strip(), line[17:20].strip(), float(line[54:60]))
        for line in text.splitlines()
        if line[:6].strip() in ("ATOM", "HETATM") and line[16] in " A" and line[12:16] == " CA "
    ]
    protein = {(c, n, i) for c, n, i, name, _ in atoms if name in _structure.PRODY_PROTEIN}
    reading = {}
    for chain, number, icode, name, occupancy in atoms:
        if (chain, number, icode) in protein and occupancy > 0:
            reading.setdefault(chain, []).append((f"{number}{icode}", name))
    return reading


def random_residues(rng, selection):
    """A seeded structure: altloc patterns, microheterogeneity, zero occupancies, two chains."""
    names = ["ALA", "GLY", "SER", "VAL", "LEU", "CYS", "MSE", "UNK"]
    items = []
    for chain in rng.sample("ABC", rng.randint(1, 2)):
        for number in range(1, rng.randint(4, 8)):
            name = rng.choice(names)
            kind = rng.choice(
                ["plain", "plain", "both", "single", "ca", "micro", "zero_ca", "zero_conformer"]
            )
            rows = selection.conformer()
            if kind == "both":
                order = rng.sample(["A", "B"], 2)
                rows = [r for label in order for r in selection.conformer(label, 0.5)]
            elif kind == "single":
                rows = selection.conformer(rng.choice("ABC1a"), 0.5)
            elif kind == "ca":
                label = rng.choice("AB1")
                rows = [
                    *selection.conformer(" ", 1.0, ("N",)),
                    *selection.conformer(label, 0.5, ("CA",)),
                    *selection.conformer(" ", 1.0, ("C", "O")),
                ]
            elif kind == "zero_ca":
                rows = [
                    *selection.conformer(" ", 1.0, ("N",)),
                    *selection.conformer(" ", 0.0, ("CA",)),
                    *selection.conformer(" ", 1.0, ("C", "O")),
                ]
            elif kind == "zero_conformer":
                order = rng.sample([("A", 0.0), ("B", 0.5)], 2)
                rows = [r for label, occ in order for r in selection.conformer(label, occ)]
            if kind == "micro":
                other = rng.choice([n for n in names if n != name])
                pair = [
                    (chain, number, name, selection.conformer("A", 0.5)),
                    (chain, number, other, selection.conformer("B", 0.5)),
                ]
                items.extend(rng.sample(pair, 2))
            else:
                items.append((chain, number, name, rows))
    return items


@pytest.mark.parametrize("seed", range(60))
def test_the_table_of_the_vendor_reading_equals_prodys_on_random_structures(
    tmp_path, selection, seed
):
    """`read_numbering(altloc="prody")` lists the residues and sequences ProDy reads."""
    items = random_residues(random.Random(seed), selection)
    path = selection.write_conformers(tmp_path / "s.pdb", items)
    expected = prody_reading(path.read_text())
    rows, sequences = read_numbering(path, altloc=_structure.VENDOR_ALTLOC)
    assert dict(sequences) == {
        chain: "".join(_structure._ONE_LETTER.get(name, "X") for _, name in reading)
        for chain, reading in expected.items()
    }
    for chain, reading in expected.items():
        named = [
            f"{row.pdb_number}{row.pdb_icode}"
            for row in rows
            if row.kind == "protein" and row.pdb_chain == chain
        ]
        # Rows of a residue without a CA the vendor reads are extra, never missing.
        assert [number for number, _ in reading] == [n for n in named if n in dict(reading)]


def test_the_vendor_reading_is_not_a_conversion_policy(tmp_path, selection):
    path = selection.write_conformers(
        tmp_path / "s.pdb", [("A", 1, "ALA", selection.conformer("B", 1.0))]
    )
    assert read_numbering(path, altloc=_structure.VENDOR_ALTLOC)[1] == ()
    assert dict(read_numbering(path, altloc="first")[1]) == {"A": "A"}
    with pytest.raises(StructureConversionError, match="altloc must be one of"):
        convert_to_pdb(path, tmp_path / "out.pdb", altloc=_structure.VENDOR_ALTLOC)
    with pytest.raises(StructureConversionError, match="altloc must be one of"):
        read_numbering(path, altloc="last")

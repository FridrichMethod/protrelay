"""One residue whose kept atoms bear several residue names is read under the name of its CA atom.

LigandMPNN reads a PDB with ProDy 2.4.1: `parsePDB` keeps the atoms with a blank or `A`
alternate location, the `protein` selection takes every atom whose residue name ProDy knows, and
the FASTA lists the CA atoms of occupancy above 0, each under the residue name of that CA atom.
A backbone on blank locations whose side chain sits on `A` with another residue name (SER N CA C
O, CYS CB SG: a microheterogeneity with a shared backbone) is therefore one residue, named by its
CA atom. The native records below are what the real `parse_PDB` of the vendor environment (ProDy
2.4.1) read from these layouts. A call with `fixed_residues` or `redesigned_residues` places its
positions on that residue through the real prepare, collect, sequence_view and apply_draw. A
layout the table cannot hold as one residue (two CA atoms, no CA, a name ProDy does not select,
no alternate location to explain the second name, a repeated atom name) stays refused. Fixture
evidence for the readers only: no native tool ran.
"""

import dataclasses
import random
import re

import pytest

from protrelay.contracts import Component, Molecule
from protrelay.pipeline import apply_draw, sequence_view
from protrelay.tools.sequence.ligandmpnn import _structure
from protrelay.tools.sequence.ligandmpnn._structure import (
    StructureConversionError,
    read_numbering,
)

ONE = [{"count": 1, "temperature": 0.1, "seed_offset": 0}]
NAMES = ["ALA", "GLY", "SER", "VAL", "LEU"]
BACKBONE = ("N", "CA", "C", "O")
CONFLICT = "Residue identity 'A' 3 has conflicting residues after conformer selection"
SEVERAL = "Residue identity 'A' 3 is used by several residues"


class Call:
    """Chain A `ALA GLY SER VAL LEU` with residue 3 replaced by `items` (see `write_conformers`)."""

    def __init__(self, selection, tmp_path, items, **selectors):
        self.selection, self.tmp_path = selection, tmp_path
        residues = []
        for number, name in enumerate(NAMES, 1):
            residues.extend(items if number == 3 else [("A", number, name, selection.conformer())])
        self.path = selection.write_conformers(tmp_path / "s.pdb", residues)
        self.invocation = selection.prepare(tmp_path, str(self.path), plan=ONE, **selectors)

    def collect(self, native, draw):
        return self.selection.collect(self.invocation, native, [[draw]], temperature=0.1)

    def view(self, result):
        return sequence_view(result, chain_order=["A"], designed_chains=["A"])


def layouts(selection):
    """Residue 3 as `(items, vendor letter)`: the layouts ProDy reads as one residue."""
    conformer = selection.conformer
    backbone = ("A", 3, "SER", conformer(" ", 1.0, BACKBONE))
    side_chain = ("A", 3, "CYS", conformer("A", 0.5, ("CB", "SG")))
    other_side_chain = ("A", 3, "THR", conformer("B", 0.5, ("CB", "OG")))
    blank_side_chain = ("A", 3, "SER", conformer(" ", 1.0, ("CB", "OG")))
    cys_backbone = ("A", 3, "CYS", conformer("A", 0.5, BACKBONE))
    modified = ("A", 3, "MSE", conformer(" ", 1.0, BACKBONE))
    return {
        "blank backbone then A side chain": ([backbone, side_chain], "S"),
        "A side chain then blank backbone": ([side_chain, backbone], "S"),
        "blank side chain then CA on A": ([blank_side_chain, cys_backbone], "C"),
        "CA on A then blank side chain": ([cys_backbone, blank_side_chain], "C"),
        "a B side chain is not read": ([backbone, side_chain, other_side_chain], "S"),
        "a modified name on the CA is X": ([modified, side_chain], "X"),
    }


LAYOUT_NAMES = [
    "blank backbone then A side chain",
    "A side chain then blank backbone",
    "blank side chain then CA on A",
    "CA on A then blank side chain",
    "a B side chain is not read",
    "a modified name on the CA is X",
]


def refused(result, *fragments):
    assert result.state == "failed", (result.state, result.metadata)
    for fragment in fragments:
        assert fragment in result.metadata["reason"], result.metadata["reason"]


@pytest.mark.parametrize("label", LAYOUT_NAMES)
def test_the_table_names_the_residue_by_its_ca_atom(tmp_path, selection, label):
    items, letter = layouts(selection)[label]
    path = selection.write_conformers(
        tmp_path / "s.pdb",
        [("A", 1, "ALA", selection.conformer()), *items, ("A", 4, "VAL", selection.conformer())],
    )
    rows, sequences = read_numbering(path, altloc=_structure.VENDOR_ALTLOC)
    assert dict(sequences) == {"A": "A" + letter + "V"}
    held = [row for row in rows if row.pdb_number == 3]
    assert len(held) == 1 and held[0].kind == "protein"
    assert _structure._ONE_LETTER.get(held[0].residue_name, "X") == letter


@pytest.mark.parametrize("label", LAYOUT_NAMES)
def test_a_call_that_fixes_residues_places_them_on_the_residue_the_ca_names(
    tmp_path, selection, label
):
    """The vendor writes A, G, <letter>, V, L; A1 stays fixed and a draw cannot change it."""
    items, letter = layouts(selection)[label]
    call = Call(selection, tmp_path, items, fixed_residues=["A1"])
    native = f"AG{letter}VL"

    refused(
        call.collect(native, "W" + native[1:]),
        "chain A position 1 (A1)",
        "is not released for design",
        "changed from A to W",
    )
    good = call.collect(native, "AGWVL")  # A3, the mixed residue, is designed
    assert good.state == "complete", good.metadata
    assert good.metadata["fixed_positions"] == {"A": [[0, "A1"]]}
    (draw,) = call.view(good).draws
    assert draw.sequences == {"A": "AGWVL"} and draw.fixed_positions == (("A", ((0, "A1"),)),)
    molecule = Molecule((Component("A", "protein", native, "binder"),))
    assert apply_draw(molecule, draw, {"A": "A"}).components[0].value == "AGWVL"
    tampered = dataclasses.replace(draw, chains=(("A", "WGWVL"),), designed=(("A", "WGWVL"),))
    with pytest.raises(ValueError, match=r"Designed chain A position 1 \(A1\)"):
        apply_draw(molecule, tampered, {"A": "A"})


@pytest.mark.parametrize("label", LAYOUT_NAMES)
def test_the_mixed_residue_is_one_numbered_position_under_redesigned_residues(
    tmp_path, selection, label
):
    """Only A2 is released: A3 is the third position and a draw cannot change it."""
    items, letter = layouts(selection)[label]
    call = Call(selection, tmp_path, items, redesigned_residues=["A2"])
    native = f"AG{letter}VL"

    refused(
        call.collect(native, "AGWVL"),
        "chain A position 3 (A3)",
        "outside redesigned_residues",
        f"changed from {letter} to W",
    )
    good = call.collect(native, "AW" + native[2:])  # A2 changes, nothing else does
    if letter == "X":
        refused(good, "unknown residue", "position 3")
        return
    assert good.state == "complete", good.metadata
    assert good.metadata["fixed_positions"] == {"A": [[0, "A1"], [2, "A3"], [3, "A4"], [4, "A5"]]}


def test_a_call_without_selectors_compares_a_chain_it_does_not_design(tmp_path, selection):
    """The table of a PDB that holds a mixed residue is readable, so chain B is compared whole."""
    chain_b = [
        ("B", 1, "ALA", selection.conformer()),
        ("B", 2, "GLY", selection.conformer()),
        ("B", 3, "SER", selection.conformer(" ", 1.0, BACKBONE)),
        ("B", 3, "CYS", selection.conformer("A", 0.5, ("CB", "SG"))),
    ]
    residues = [("A", 1, "ALA", selection.conformer()), ("A", 2, "GLY", selection.conformer())]
    path = selection.write_conformers(tmp_path / "s.pdb", residues + chain_b)
    call = selection.prepare(tmp_path, str(path), plan=ONE)
    native = "AG:AGS"
    refused(
        selection.collect(call, native, [["AG:AGW"]], temperature=0.1),
        "fixed chain B differs from the native record",
    )
    assert selection.collect(call, native, [["WG:AGS"]], temperature=0.1).state == "complete"


def mixed(selection, kind):
    """Residue 3 laid out so that the table cannot hold it as one residue: `(items, error)`.

    `error` is a regular expression for the refusal of `read_numbering` and of `collect`.
    """
    conformer = selection.conformer
    blank = ("A", 3, "SER", conformer(" ", 1.0, BACKBONE))
    return {
        "two CA atoms": (
            [blank, ("A", 3, "CYS", conformer("A", 0.5, BACKBONE))],
            re.escape(CONFLICT),
        ),
        "no CA of positive occupancy": (
            [
                ("A", 3, "SER", [("N", " ", 1.0), ("CA", " ", 0.0), ("C", " ", 1.0)]),
                ("A", 3, "CYS", conformer("A", 0.5, ("CB", "SG"))),
            ],
            re.escape(CONFLICT),
        ),
        "a name ProDy does not select": (
            [blank, ("A", 3, "LIG", conformer("A", 0.5, ("CB", "SG")))],
            re.escape(CONFLICT),
        ),
        "no alternate location": (
            [blank, ("A", 3, "CYS", conformer(" ", 1.0, ("CB", "SG")))],
            re.escape(SEVERAL + " (CYS, SER)"),
        ),
        "a repeated atom name": (
            [
                ("A", 3, "SER", conformer(" ", 1.0, (*BACKBONE, "CB"))),
                ("A", 3, "CYS", conformer("A", 0.5, ("CB", "SG"))),
            ],
            "conflicting residues after conformer selection|Duplicate atom names in residue 'A' 3",
        ),
    }[kind]


MIXED = [
    "two CA atoms",
    "no CA of positive occupancy",
    "a name ProDy does not select",
    "no alternate location",
    "a repeated atom name",
]


@pytest.mark.parametrize("kind", MIXED)
def test_a_layout_the_table_cannot_hold_as_one_residue_stays_refused(tmp_path, selection, kind):
    """The table raises, so `prepare` refuses a call that states selectors before the native run."""
    items, error = mixed(selection, kind)
    path = selection.write_conformers(
        tmp_path / "s.pdb",
        [("A", 1, "ALA", selection.conformer()), *items, ("A", 4, "VAL", selection.conformer())],
    )
    with pytest.raises(StructureConversionError, match=error):
        read_numbering(path, altloc=_structure.VENDOR_ALTLOC)
    with pytest.raises(ValueError, match="cannot be checked in the draws") as refusal:
        Call(selection, tmp_path, items, fixed_residues=["A1"])
    assert re.search(error, str(refusal.value)), str(refusal.value)
    assert "refused before the native run" in str(refusal.value)


@pytest.mark.parametrize("kind", MIXED)
def test_a_call_without_selectors_keeps_native_ca_order_on_every_layout(tmp_path, selection, kind):
    items, _ = mixed(selection, kind)
    call = Call(selection, tmp_path, items)
    expected = {
        "two CA atoms": "AGSCVL",
        "no CA of positive occupancy": "AGVL",
    }.get(kind, "AGSVL")
    good = call.collect(expected, "W" + expected[1:])
    assert good.state == "complete", good.metadata
    assert good.metadata["fixed_positions"] == {}


# ---- randomized layouts against an independent reading of the PDB text ---------------------------

KEPT = " A"


def vendor_reading(text):
    """What ProDy 2.4.1 reads: the kept CA atoms of occupancy above 0, each under its own name."""
    reading = {}
    for line in text.splitlines():
        if line[:6].strip() not in ("ATOM", "HETATM") or line[16] not in KEPT:
            continue
        name = line[17:20].strip()
        if line[12:16] == " CA " and float(line[54:60]) > 0 and name in _structure.PRODY_PROTEIN:
            reading.setdefault(line[21], []).append((int(line[22:26]), name))
    return reading


def refusal_expected(text):
    """Whether the table must refuse the file: an identity it cannot hold as one residue."""
    groups = {}
    for line in text.splitlines():
        if line[:6].strip() in ("ATOM", "HETATM"):
            key = (line[21], int(line[22:26]), line[26].strip())
            groups.setdefault(key, []).append(
                (line[16], line[17:20].strip(), line[12:16].strip(), float(line[54:60]))
            )
    for atoms in groups.values():
        if len({name for _, name, _, _ in atoms}) > 1 and all(alt == " " for alt, *_ in atoms):
            return True
        kept = [(name, atom, occupancy) for alt, name, atom, occupancy in atoms if alt in KEPT]
        if not kept:
            continue
        if len([atom for _, atom, _ in kept]) != len({atom for _, atom, _ in kept}):
            return True
        names = {name for name, _, _ in kept}
        carriers = [name for name, atom, occupancy in kept if atom == "CA" and occupancy > 0]
        if len(names) > 1 and (len(carriers) != 1 or not names <= _structure.PRODY_PROTEIN):
            return True
    return False


def random_residues(rng, selection):
    """A seeded chain A whose residues are plain or share one identity between residue names."""
    conformer = selection.conformer
    names = ["ALA", "GLY", "SER", "VAL", "LEU", "CYS", "MSE", "THR"]
    items = []
    for number in range(1, rng.randint(4, 8)):
        name, other = rng.sample(names, 2)
        kind = rng.choice(
            ["plain", "plain", "shared", "shared", "shared", "second_backbone", "ligand"]
        )
        if kind == "plain":
            items.append(("A", number, name, conformer()))
            continue
        label = rng.choice("ABC1 ")
        occupancy = rng.choice([1.0, 0.5, 0.0])
        if kind == "shared":
            backbone = conformer(" ", rng.choice([1.0, 1.0, 0.0]), BACKBONE)
            if rng.random() < 0.3:
                backbone = [r for r in backbone if r[0] != "CA"]
            first = ("A", number, name, backbone)
            second = ("A", number, other, conformer(label, occupancy, ("CB", "SG")))
        elif kind == "second_backbone":
            first = ("A", number, name, conformer(" ", 1.0, BACKBONE))
            second = ("A", number, other, conformer(label, occupancy, BACKBONE))
        else:
            first = ("A", number, name, conformer(" ", 1.0, BACKBONE))
            second = ("A", number, "LIG", conformer(label, occupancy, ("CB", "SG")))
        pair = [first, second]
        if rng.random() < 0.5:
            pair.reverse()
        items.extend(pair)
    return items


@pytest.mark.parametrize("seed", range(80))
def test_the_table_reads_random_shared_backbone_layouts_as_the_vendor_does(
    tmp_path, selection, seed
):
    items = random_residues(random.Random(seed), selection)
    path = selection.write_conformers(tmp_path / "s.pdb", items)
    text = path.read_text()
    if refusal_expected(text):
        with pytest.raises(StructureConversionError):
            read_numbering(path, altloc=_structure.VENDOR_ALTLOC)
        return
    rows, sequences = read_numbering(path, altloc=_structure.VENDOR_ALTLOC)
    expected = vendor_reading(text)
    assert dict(sequences) == {
        chain: "".join(_structure._ONE_LETTER.get(name, "X") for _, name in reading)
        for chain, reading in expected.items()
    }
    named = {
        (row.pdb_chain, row.pdb_number): row.residue_name for row in rows if row.kind == "protein"
    }
    for chain, reading in expected.items():
        for number, name in reading:
            assert named[(chain, number)] == name

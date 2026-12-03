"""The numbering table lists the residues in the file order of their CA atoms, as LigandMPNN reads them.

LigandMPNN reads a PDB with ProDy 2.4.1 and lists one FASTA position per CA atom it keeps, in the
order the file writes those atoms. A residue whose CA atom is written after a later residue (the
`A` conformer of a residue written after the blank-location atoms of the next residues, or the
conformers of a whole chain grouped at the end of the file) is therefore a later position than its
number says. The native records below are what the real `parse_PDB` of the vendor environment
(ProDy 2.4.1) read from these layouts. A call with `fixed_residues` or `redesigned_residues` must
place its positions on the residues in that order, through the real prepare, collect,
sequence_view and apply_draw: a fixed residue is never changed without a refusal, and a released
one is never refused. Fixture evidence for the readers only: no native tool ran.
"""

import dataclasses
import random
from pathlib import Path

import gemmi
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
BACKBONE = ("N", "CA", "C", "O")
SIDE = {"ALA": ("CB",), "SER": ("CB", "OG"), "CYS": ("CB", "SG"), "GLY": (), "VAL": ("CB",)}
_GEOMETRY = {"N": (-1.0, 0.0), "CA": (0.0, 0.0), "C": (1.0, 0.0), "O": (1.0, 1.0)}
_ELEMENT = {"SG": "S", "SE": "SE"}


def block(number, name, atoms, altloc=" ", occupancy=1.0, *, chain="A", icode="", hetero=False):
    """One run of atom records of a residue: `(chain, number, icode, name, rows, hetero)`."""
    rows = [(atom, altloc, occupancy) for atom in atoms]
    return (chain, number, icode, name, rows, hetero)


def pdb_text(blocks, *, models=1):
    """PDB text whose atom records follow `blocks` in order (a repeated identity is split)."""
    lines, serial = [], 0
    for model in range(1, models + 1):
        if models > 1:
            lines.append(f"MODEL     {model:4d}")
        for chain, number, icode, name, rows, hetero in blocks if model == 1 else reversed(blocks):
            for atom, altloc, occupancy in rows:
                serial += 1
                dx, dy = _GEOMETRY.get(atom, (0.0, -1.5))
                x, y = 3.8 * number + dx, 10.0 * (ord(chain) % 64) + dy + 0.001 * (serial % 1000)
                element = _ELEMENT.get(atom, atom[0])
                lines.append(
                    f"{'HETATM' if hetero else 'ATOM  '}{serial % 100000:5d} {atom:^4s}{altloc}{name:>3s} "
                    f"{chain}{number:4d}{icode or ' '}   {x:8.3f}{y:8.3f}{0.0:8.3f}"
                    f"{occupancy:6.2f} 20.00          {element:>2s}  "
                )
        if models > 1:
            lines.append("ENDMDL")
    return "\n".join([*lines, "END", ""])


def vendor_rows(text):
    """The positions ProDy 2.4.1 reads from the first model: `[(chain, number + icode, name)]`.

    `parsePDB` keeps the atoms with a blank or `A` alternate location, a residue (chain, number,
    insertion code) is protein when a kept CA atom bears a name ProDy selects, and the FASTA lists
    the CA atoms of occupancy above 0 of such residues in the order the file writes them. Written
    from those rules and independent of gemmi and of the table.
    """
    atoms = []
    for line in text.splitlines():
        if line.startswith("ENDMDL"):
            break
        if line[:6].strip() in ("ATOM", "HETATM") and line[16] in " A" and line[12:16] == " CA ":
            atoms.append(
                (line[21], f"{int(line[22:26])}{line[26].strip()}", line[17:20].strip(), line)
            )
    protein = {
        (chain, ident) for chain, ident, name, _ in atoms if name in _structure.PRODY_PROTEIN
    }
    return [
        (chain, ident, name)
        for chain, ident, name, line in atoms
        if (chain, ident) in protein and float(line[54:60]) > 0
    ]


def by_chain(rows):
    out = {}
    for chain, ident, name in rows:
        out.setdefault(chain, []).append((ident, name))
    return out


def native_record(rows):
    """The native record the vendor writes: the one-letter sequences of the chains, sorted."""
    chains = by_chain(rows)
    return ":".join(
        "".join(_structure._ONE_LETTER.get(name, "X") for _, name in chains[chain])
        for chain in sorted(chains)
    )


def table_vendor_rows(path):
    """The rows of the table the vendor lists, in table order: `[(chain, number + icode, name)]`.

    The positions of one chain follow the table order; the order of the chains' rows among each
    other is not a position and is compared per chain (`by_chain`).
    """
    rows, _ = read_numbering(path, altloc=_structure.VENDOR_ALTLOC)
    listed = {(c, i) for c, i, _ in vendor_rows(path.read_text())}
    return [
        (row.pdb_chain, f"{row.pdb_number}{row.pdb_icode}", row.residue_name)
        for row in rows
        if row.kind == "protein" and (row.pdb_chain, f"{row.pdb_number}{row.pdb_icode}") in listed
    ]


def first_appearance(text):
    """The identities of `vendor_rows` in the order of the first atom record of each identity."""
    order = {}
    for line in text.splitlines():
        if line[:6].strip() in ("ATOM", "HETATM"):
            order.setdefault((line[21], f"{int(line[22:26])}{line[26].strip()}"), len(order))
    return sorted(vendor_rows(text), key=lambda row: order[(row[0], row[1])])


def layouts():
    """Named layouts whose CA atoms are not in the order of the residues' first atoms."""
    one = ("N", "C", "O")
    return {
        # ALA1, SER2 without CA, ALA3, then the CA of residue 2 on A: the vendor reads 1, 3, 2.
        "late CA on A, same letters": [
            block(1, "ALA", BACKBONE),
            block(2, "SER", one),
            block(3, "ALA", BACKBONE),
            block(2, "ALA", ("CA", "SG"), "A"),
        ],
        "late CA on A, different letters": [
            block(1, "ALA", BACKBONE),
            block(2, "SER", one),
            block(3, "GLY", BACKBONE),
            block(2, "CYS", ("CA", "SG"), "A"),
        ],
        "late CA, same name, blank location": [
            block(1, "ALA", BACKBONE),
            block(2, "GLY", one),
            block(3, "SER", BACKBONE),
            block(2, "GLY", ("CA",)),
            block(4, "VAL", BACKBONE),
        ],
        "late CA and CB, same name, on A": [
            block(1, "ALA", BACKBONE),
            block(2, "SER", one),
            block(3, "GLY", BACKBONE),
            block(4, "VAL", BACKBONE),
            block(2, "SER", ("CA", "CB"), "A"),
        ],
        "conformers grouped at the end, even residues late": [
            *[block(n, "ALA" if n % 2 else "GLY", BACKBONE if n % 2 else one) for n in range(1, 7)],
            *[block(n, "GLY", ("CA",), "A") for n in (2, 4, 6)],
        ],
        "conformers grouped at the end, in reverse": [
            *[block(n, "ALA" if n % 2 else "SER", one) for n in range(1, 5)],
            *[block(n, "ALA" if n % 2 else "SER", ("CA", "CB"), "A") for n in (4, 3, 2, 1)],
        ],
        "B conformer first, A conformer late": [
            block(1, "ALA", BACKBONE),
            block(2, "SER", one),
            block(3, "GLY", BACKBONE),
            block(2, "SER", ("CA", "SG"), "B", 0.5),
            block(2, "SER", ("CA", "CB"), "A", 0.5),
        ],
        "insertion codes": [
            block(1, "ALA", BACKBONE),
            block(1, "SER", one, icode="A"),
            block(2, "GLY", BACKBONE),
            block(1, "ALA", ("CA", "CB"), "A", icode="A"),
        ],
        "a ligand and a residue without CA keep their rows": [
            block(1, "ALA", BACKBONE),
            block(9, "LIG", ("C1",), hetero=True),
            block(2, "SER", one),
            block(3, "GLY", BACKBONE),
            block(2, "ALA", ("CA", "CB"), "A"),
        ],
        "two chains, both interleaved": [
            block(1, "ALA", BACKBONE),
            block(1, "GLY", BACKBONE, chain="B"),
            block(2, "SER", one),
            block(2, "VAL", one, chain="B"),
            block(3, "ALA", BACKBONE),
            block(3, "SER", BACKBONE, chain="B"),
            block(2, "ALA", ("CA", "CB"), "A"),
            block(2, "VAL", ("CA", "CB"), "A", chain="B"),
        ],
    }


LAYOUT_NAMES = list(layouts())
#: The identity a stated selector names in each layout: the one whose CA is written late.
LATE = {name: "A2" for name in LAYOUT_NAMES}
LATE["conformers grouped at the end, even residues late"] = "A4"
LATE["conformers grouped at the end, in reverse"] = "A3"
LATE["insertion codes"] = "A1A"


@pytest.mark.parametrize("name", LAYOUT_NAMES)
def test_the_table_lists_the_residues_in_the_order_the_vendor_reads_them(tmp_path, name):
    text = pdb_text(layouts()[name])
    path = tmp_path / "s.pdb"
    path.write_text(text)
    expected = vendor_rows(text)
    assert expected != first_appearance(text), "the layout is not out of order"
    assert by_chain(table_vendor_rows(path)) == by_chain(expected)
    _, sequences = read_numbering(path, altloc=_structure.VENDOR_ALTLOC)
    assert ":".join(seq for _, seq in sorted(sequences)) == native_record(expected)


@pytest.mark.parametrize("models", [1, 2])
def test_a_second_model_does_not_change_the_order(tmp_path, models):
    text = pdb_text(layouts()["late CA on A, same letters"], models=models)
    path = tmp_path / "s.pdb"
    path.write_text(text)
    assert [(c, i) for c, i, _ in table_vendor_rows(path)] == [("A", "1"), ("A", "3"), ("A", "2")]


def test_rows_that_are_not_vendor_rows_keep_their_places(tmp_path):
    """The vendor's residues are permuted among their own rows; the ligand row does not move."""
    path = tmp_path / "s.pdb"
    path.write_text(pdb_text(layouts()["a ligand and a residue without CA keep their rows"]))
    rows, sequences = read_numbering(path, altloc=_structure.VENDOR_ALTLOC)
    assert [(row.pdb_number, row.kind) for row in rows] == [
        (1, "protein"),
        (9, "hetero"),
        (3, "protein"),
        (2, "protein"),
    ]
    assert dict(sequences) == {"A": "AGA"}


def test_a_structure_already_in_ca_order_keeps_every_row(tmp_path):
    """Conformers grouped at the end in residue order: the order of the identities is the CA order."""
    path = tmp_path / "s.pdb"
    blocks = [
        *[block(n, "ALA", ("N", "C", "O")) for n in range(1, 5)],
        *[block(n, "ALA", ("CA", "CB"), "A") for n in range(1, 5)],
    ]
    path.write_text(pdb_text(blocks))
    rows, sequences = read_numbering(path, altloc=_structure.VENDOR_ALTLOC)
    assert [(row.pdb_chain, row.pdb_number, row.kind) for row in rows] == [
        ("A", n, "protein") for n in range(1, 5)
    ]
    assert dict(sequences) == {"A": "AAAA"}


# ---- the file order is the order of the records, whatever the serial numbers say ----------------


def with_serials(text, serials):
    """The text with the serial number of its atom records replaced, in order, by `serials`."""
    out, numbers = [], iter(serials)
    for line in text.split("\n"):
        out.append(
            f"{line[:6]}{next(numbers):5d}{line[11:]}" if line[:4] in ("ATOM", "HETA") else line
        )
    return "\n".join(out)


@pytest.mark.parametrize("serials", ["reversed", "constant", "shifted"])
def test_the_order_is_that_of_the_records_not_of_their_serial_numbers(tmp_path, serials):
    text = pdb_text(layouts()["late CA on A, same letters"])
    count = sum(line[:4] == "ATOM" for line in text.split("\n"))
    numbers = {
        "reversed": range(count, 0, -1),
        "constant": [7] * count,
        "shifted": range(50000, 50000 + count),
    }[serials]
    path = tmp_path / "s.pdb"
    path.write_text(with_serials(text, numbers))
    assert [i for _, i, _ in table_vendor_rows(path)] == ["1", "3", "2"]
    assert dict(read_numbering(path, altloc=_structure.VENDOR_ALTLOC)[1]) == {"A": "AAA"}


@pytest.mark.parametrize(
    "position", [1, 99999, 100000, 100001, 1_000_000, 43_770_015], ids=lambda n: f"serial-{n}"
)
def test_a_serial_number_past_99999_is_read_back_as_the_place(position):
    """Beyond five decimal digits the place is written in hybrid-36, which gemmi reads."""
    line = f"ATOM  {_structure._serial(position)}  CA  ALA A   1       0.000   0.000   0.000"
    structure = gemmi.read_pdb_string(f"{line}  1.00 20.00           C  \nEND\n")
    assert [atom.serial for chain in structure[0] for r in chain for atom in r] == [position]


def test_a_structure_of_more_than_99999_atoms_is_ordered_to_its_last_record(tmp_path):
    """Chains of 900 residues: the CA atom of residue 5 of chain A is the last of 108001 records."""
    blocks = []
    for chain in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcd"[:30]:
        for number in range(1, 901):
            if chain == "A" and number == 5:
                blocks.append(block(number, "ALA", ("N", "C", "O"), chain=chain))
            else:
                blocks.append(block(number, "ALA", BACKBONE, chain=chain))
    blocks.append(block(5, "ALA", ("CA",), "A", chain="A"))
    text = pdb_text(blocks)
    assert text.count("\n") > 108000
    path = tmp_path / "s.pdb"
    path.write_text(text)
    rows, _ = read_numbering(path, altloc=_structure.VENDOR_ALTLOC)
    chain_a = [row.pdb_number for row in rows if row.pdb_chain == "A" and row.kind == "protein"]
    assert chain_a[-1] == 5 and chain_a[:4] == [1, 2, 3, 4] and len(chain_a) == 900


def test_an_unreadable_pdb_is_reported_as_written(tmp_path):
    """The numbered text is never shown: a line too short for gemmi is quoted as the file has it."""
    path = tmp_path / "s.pdb"
    path.write_text("ATOM     42  CA  ALA A   1\nEND\n")
    for altloc in (_structure.VENDOR_ALTLOC, "first"):
        with pytest.raises(
            StructureConversionError, match=r"(?s)Unreadable PDB.*ATOM     42  CA"
        ) as e:
            read_numbering(path, altloc=altloc)
        assert "ATOM      1" not in str(e.value)


# ---- the conversion route: the table of the file the vendor reads -------------------------------

CONVERTED = [
    "late CA, same name, blank location",  # no alternate location: the PDB is published as it is
    "late CA and CB, same name, on A",
    "B conformer first, A conformer late",
    "conformers grouped at the end, in reverse",
]


@pytest.mark.parametrize("policy", ["first", "highest-occupancy"])
@pytest.mark.parametrize("name", CONVERTED)
def test_a_converted_pdb_lists_the_positions_in_the_order_of_the_file_it_publishes(
    tmp_path, name, policy
):
    """The vendor reads the published file: its CA atoms, in file order, are the table's rows."""
    text = pdb_text(layouts()[name])
    source = tmp_path / "s.pdb"
    source.write_text(text)
    conversion = convert_to_pdb(source, tmp_path / "out" / "s.pdb", altloc=policy)
    published = Path(conversion.output_path).read_text()
    assert conversion.converted == (published != text)
    expected = vendor_rows(published)
    listed = {(chain, ident) for chain, ident, _ in expected}
    rows = [
        (row.pdb_chain, f"{row.pdb_number}{row.pdb_icode}", row.residue_name)
        for row in conversion.numbering
        if row.kind == "protein" and (row.pdb_chain, f"{row.pdb_number}{row.pdb_icode}") in listed
    ]
    assert by_chain(rows) == by_chain(expected)
    assert dict(conversion.chain_sequences) == {
        chain: "".join(_structure._ONE_LETTER.get(n, "X") for _, n in reading)
        for chain, reading in by_chain(expected).items()
    }


def test_a_pdb_without_alternate_locations_is_published_as_it_is_and_listed_in_file_order(tmp_path):
    text = pdb_text(layouts()["late CA, same name, blank location"])
    source = tmp_path / "s.pdb"
    source.write_text(text)
    conversion = convert_to_pdb(source, tmp_path / "out" / "s.pdb")
    assert not conversion.converted
    assert Path(conversion.output_path).read_text() == text
    assert [row.pdb_number for row in conversion.numbering] == [1, 3, 2, 4]
    assert dict(conversion.chain_sequences) == {"A": "ASGV"}


def test_an_mmcif_with_interleaved_rows_is_published_with_each_residue_in_one_block(tmp_path):
    """The converter writes a residue's atoms together, so the PDB the vendor reads is in table order."""
    header = (
        "data_t\nloop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n"
        "_atom_site.label_atom_id\n_atom_site.label_alt_id\n_atom_site.label_comp_id\n"
        "_atom_site.label_asym_id\n_atom_site.label_entity_id\n_atom_site.label_seq_id\n"
        "_atom_site.pdbx_PDB_ins_code\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n"
        "_atom_site.Cartn_z\n_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n"
        "_atom_site.auth_seq_id\n_atom_site.auth_asym_id\n_atom_site.pdbx_PDB_model_num\n"
    )
    atoms = [(1, "N"), (1, "CA"), (1, "C"), (2, "N"), (2, "C"), (3, "N"), (3, "CA"), (3, "C")]
    atoms.append((2, "CA"))  # the CA of residue 2, written after residue 3
    rows = "".join(
        f"ATOM {serial} {atom[0]} {atom} . ALA A 1 {number} ? {3.8 * number:.3f} {0.1 * serial:.3f}"
        f" 0.000 1.00 20.00 {number} A 1\n"
        for serial, (number, atom) in enumerate(atoms, 1)
    )
    cif = tmp_path / "s.cif"
    cif.write_text(header + rows + "#\n")
    conversion = convert_to_pdb(cif, tmp_path / "out" / "s.pdb")
    assert conversion.converted
    assert [row.pdb_number for row in conversion.numbering] == [1, 2, 3]
    published = Path(conversion.output_path).read_text()
    assert [ident for _, ident, _ in vendor_rows(published)] == ["1", "2", "3"]
    assert dict(conversion.chain_sequences) == {"A": "AAA"}


# ---- the public chain: prepare, collect, sequence_view and apply_draw ---------------------------


class Call:
    """A prepared call on `blocks` whose native record is the vendor's reading of the file."""

    def __init__(self, selection, tmp_path, blocks, designed=("A",), **selectors):
        self.selection, self.tmp_path = selection, tmp_path
        self.text = pdb_text(blocks)
        path = tmp_path / "s.pdb"
        path.write_text(self.text)
        self.rows = vendor_rows(self.text)
        self.native = native_record(self.rows)
        self.designed = list(designed)
        self.invocation = selection.prepare(
            tmp_path, str(path), plan=ONE, chains=designed, **selectors
        )
        self.chains = sorted(by_chain(self.rows))

    def collect(self, draw):
        return self.selection.collect(self.invocation, self.native, [[draw]], temperature=0.1)

    def draw_changing(self, chain, index):
        """The native record with the letter of position `index` of `chain` changed to W (or Y)."""
        parts = self.native.split(":")
        which = self.chains.index(chain)
        letters = list(parts[which])
        letters[index] = "W" if letters[index] != "W" else "Y"
        parts[which] = "".join(letters)
        return ":".join(parts)

    def view(self, result):
        return sequence_view(result, chain_order=self.chains, designed_chains=self.designed)

    def forge(self, result, draw):
        text = self.selection.fasta_text(
            self.native, [draw], temperature=0.1, seed=self.invocation.settings["seed"]
        )
        forged = self.selection.reregister(result, self.tmp_path, {"sequences": text})
        return dataclasses.replace(forged, metadata={**forged.metadata, "draws": [draw]})


def fixed_by_vendor(rows, chain, selected, mode):
    """The 0-based positions of `chain` the vendor fixes, from the FASTA rows and the selectors."""
    positions = [(index, ident) for index, (ident, _) in enumerate(by_chain(rows)[chain])]
    if mode == "fixed":
        return [(i, f"{chain}{ident}") for i, ident in positions if f"{chain}{ident}" in selected]
    return [(i, f"{chain}{ident}") for i, ident in positions if f"{chain}{ident}" not in selected]


@pytest.mark.parametrize("mode", ["fixed", "redesigned"])
@pytest.mark.parametrize("name", LAYOUT_NAMES)
def test_every_draw_is_checked_against_the_residues_the_vendor_fixes(
    tmp_path, selection, name, mode
):
    """No invalid draw completes and no valid draw is refused, whichever position it changes."""
    late = LATE[name]
    selectors = {f"{mode}_residues": [late]}
    if mode == "redesigned":
        selectors = {"redesigned_residues": [late]}
    call = Call(selection, tmp_path, layouts()[name], **selectors)
    fixed = fixed_by_vendor(call.rows, "A", {late}, mode)
    assert fixed, "the call fixes nothing"
    fixed_indexes = {index for index, _ in fixed}
    length = len(by_chain(call.rows)["A"])
    expected = {"A": [[index, label] for index, label in fixed]}
    native = dict(zip(call.chains, call.native.split(":"), strict=True))
    molecule = Molecule(tuple(Component(c, "protein", native[c], "binder") for c in call.chains))
    instances = {chain: chain for chain in call.chains}
    for index in range(length):
        result = call.collect(call.draw_changing("A", index))
        label = dict(fixed).get(index)
        if index in fixed_indexes:
            assert result.state == "failed", (index, label, result.metadata)
            assert f"chain A position {index + 1} ({label})" in result.metadata["reason"]
            continue
        assert result.state == "complete", (index, result.metadata)
        assert result.metadata["fixed_positions"] == expected
        (draw,) = call.view(result).draws
        assert draw.fixed_positions == (("A", tuple((i, lab) for i, lab in fixed)),)
        applied = apply_draw(molecule, draw, instances).components[0].value
        assert applied == call.draw_changing("A", index).split(":")[0]
    good = call.collect(call.native)
    assert good.state == "complete", good.metadata
    for index, label in fixed:
        forged = call.forge(good, call.draw_changing("A", index))
        with pytest.raises(ValueError, match=rf"chain A position {index + 1} \({label}\)"):
            call.view(forged)
        (draw,) = call.view(good).draws
        changed = call.draw_changing("A", index).split(":")[0]
        chains = tuple((c, changed if c == "A" else seq) for c, seq in draw.chains)
        tampered = dataclasses.replace(draw, chains=chains, designed=(("A", changed),))
        with pytest.raises(ValueError, match=rf"Designed chain A position {index + 1} "):
            apply_draw(molecule, tampered, instances)


def test_the_reviewer_layout_is_placed_on_the_residue_it_names(tmp_path, selection):
    """ALA1 (N CA C O), SER2 (N C O), ALA3 (N CA C O), then the CA of residue 2 on A: AAA."""
    call = Call(selection, tmp_path, layouts()["late CA on A, same letters"], fixed_residues=["A2"])
    assert call.native == "AAA"
    assert call.collect("WAA").metadata["fixed_positions"] == {"A": [[2, "A2"]]}
    assert call.collect("AWA").metadata["fixed_positions"] == {"A": [[2, "A2"]]}
    refused = call.collect("AAW")  # the third vendor position is residue 2
    assert refused.state == "failed"
    assert "chain A position 3 (A2)" in refused.metadata["reason"]
    assert "changed from A to W" in refused.metadata["reason"]


def test_different_letters_are_placed_instead_of_left_unchecked(tmp_path, selection):
    """The vendor writes AGC: the table spells it, so the call is checked, not unplaced."""
    call = Call(
        selection, tmp_path, layouts()["late CA on A, different letters"], fixed_residues=["A2"]
    )
    assert call.native == "AGC"
    for draw in ("WGC", "AWC"):
        assert call.collect(draw).metadata["fixed_positions"] == {"A": [[2, "A2"]]}
    assert call.collect("AGW").state == "failed"


def test_a_chain_that_is_not_designed_is_compared_whole(tmp_path, selection):
    """Chain B is interleaved too; a draw that changes it is refused, a draw of chain A is not."""
    call = Call(
        selection, tmp_path, layouts()["two chains, both interleaved"], fixed_residues=["A2"]
    )
    assert call.native == "AAA:GSV"
    for index in range(len(by_chain(call.rows)["B"])):
        refused = call.collect(call.draw_changing("B", index))
        assert refused.state == "failed"
        assert "fixed chain B differs from the native record" in refused.metadata["reason"]
    assert call.collect(call.draw_changing("A", 0)).state == "complete"
    assert call.collect(call.draw_changing("A", 2)).state == "failed"


# ---- the layouts the table and the vendor read differently, and a non-ASCII PDB -----------------


def written(selection, tmp_path, edit):
    """`ALA GLY SER` of chain A written by `selection.write_pdb`, each line passed through `edit`."""
    path = selection.write_pdb(
        tmp_path / "s.pdb", [("A", i, "", n) for i, n in enumerate(["ALA", "GLY", "SER"], 1)]
    )
    path.write_text("\n".join(edit(line) for line in path.read_text().split("\n")))
    return path


def set_record(record):
    """An edit that writes the atom records of residue 2 with the record type `record`."""
    return lambda line: line.replace("ATOM  ", record) if line[22:26] == "   2" else line


@pytest.mark.parametrize("record", ["atom  ", "ATOMXX"])
def test_a_record_type_gemmi_reads_and_prody_skips_leaves_the_call_unplaced(
    tmp_path, selection, record
):
    """ProDy reads two residues where the table lists three, so the native record spells AS."""
    path = written(selection, tmp_path / "w", set_record(record))
    table, _ = read_numbering(path, altloc=_structure.VENDOR_ALTLOC)
    assert [row.pdb_number for row in table] == [1, 2, 3]
    call = selection.prepare(tmp_path / "a", str(path), plan=ONE, fixed_residues=["A1"])
    result = selection.collect(call, "AS", [["GS"]], temperature=0.1)
    assert result.state == "complete" and "fixed_positions" not in result.metadata


def test_a_blank_occupancy_column_is_no_position_and_is_refused_at_prepare(tmp_path, selection):
    """ProDy drops the atoms whose occupancy is blank; the table reads 0 and refuses the chain."""

    def blank(line):
        return line[:54] + " " * 6 + line[60:] if line[22:26] == "   2" else line

    path = written(selection, tmp_path / "w", blank)
    with pytest.raises(ValueError, match="cannot be checked in the draws.*3 protein residues"):
        selection.prepare(tmp_path / "a", str(path), plan=ONE, fixed_residues=["A1"])


def test_a_pdb_with_a_non_ascii_byte_is_refused_at_prepare_once_selectors_are_stated(
    tmp_path, selection
):
    """ProDy reads a UTF-8 REMARK line; the numbering reader and the conversion do not."""
    path = written(selection, tmp_path / "w", lambda line: line)
    path.write_bytes("REMARK   1 Gr\u00fcnewald lab\n".encode() + path.read_bytes())
    with pytest.raises(ValueError, match="cannot be checked in the draws: Structure text must be"):
        selection.prepare(tmp_path / "a", str(path), plan=ONE, fixed_residues=["A1"])
    with pytest.raises(ValueError, match="cannot be checked in the draws: Structure text must be"):
        selection.prepare(tmp_path / "c", str(path), plan=ONE, redesigned_residues=["A1"])
    plain = selection.prepare(tmp_path / "b", str(path), plan=ONE)
    assert selection.collect(plain, "AGS", [["AGS"]], temperature=0.1).state == "complete"


# ---- random layouts against an independent reading of the PDB text ------------------------------


def random_blocks(rng, *, chains=None, with_zero_ca=False):
    """A seeded structure whose identities are split into blocks written out of order.

    A residue is plain, or its CA atom (and the side chain) is written later on `A` or on a blank
    location, under its own name or another one, or it has `A` and `B` conformers in either order.
    The late blocks are written after some later residue, grouped at the end of the chain or at
    the end of the file, in the order they were set aside or another one. The chains are written
    one after the other or in alternating runs. A same-name late block on a blank location stays
    in its chain's run (gemmi keeps the two blocks of another chain run apart, a layout the table
    refuses).
    """
    names = ["ALA", "GLY", "SER", "VAL", "CYS"]
    chains = chains or rng.sample("ABC", rng.randint(1, 2))
    runs, tail, blank_tail = [], [], False
    for chain in chains:
        main, pool = [], []  # `pool` holds the blocks of this chain that are set aside
        for number in range(1, rng.randint(5, 9)):
            icode = rng.choice(["A", ""]) if rng.random() < 0.25 else ""
            name = rng.choice(names)
            other = rng.choice([n for n in names if n != name])
            form = rng.choice(
                ["plain", "late_same", "late_blank", "late_mixed", "late_mixed", "split"]
                + (["zero_ca"] if with_zero_ca else [])
            )
            if form == "plain":
                main.append(block(number, name, BACKBONE, chain=chain, icode=icode))
            elif form == "zero_ca":
                rows = [("N", " ", 1.0), ("CA", " ", 0.0), ("C", " ", 1.0), ("O", " ", 1.0)]
                main.append((chain, number, icode, name, rows, False))
            elif form == "split":
                first, second = rng.sample("AB", 2)
                for label in (first, second):
                    item = block(number, name, BACKBONE, label, 0.5, chain=chain, icode=icode)
                    (tail if label == "A" and rng.random() < 0.7 else main).append(item)
            else:
                main.append(block(number, name, ("N", "C", "O"), chain=chain, icode=icode))
                label = " " if form == "late_blank" else "A"
                late_name = other if form == "late_mixed" else name
                late = block(
                    number, late_name, ("CA", *SIDE[late_name]), label, chain=chain, icode=icode
                )
                pool.append(late)
                blank_tail = blank_tail or form == "late_blank"
            if pool and rng.random() < 0.4:  # write some of the blocks set aside now
                for _ in range(rng.randint(1, len(pool))):
                    main.append(pool.pop(rng.randrange(len(pool))))
        if pool:
            blank = [item for item in pool if item[4][0][1] == " "]
            rest = [item for item in pool if item[4][0][1] != " "]
            main.extend(rng.sample(blank, len(blank)))
            if rng.random() < 0.5:
                main.extend(rng.sample(rest, len(rest)) if rng.random() < 0.5 else rest[::-1])
            else:
                tail.extend(rest)
        runs.append(main)
    order = []
    while any(runs):
        run = rng.choice([run for run in runs if run])
        count = len(run) if blank_tail or rng.random() < 0.4 else rng.randint(1, 3)
        order.extend(run[:count])
        del run[:count]
    return order + (tail if rng.random() < 0.5 else rng.sample(tail, len(tail)))


SEEDS = range(120)


def out_of_order(text):
    return vendor_rows(text) != first_appearance(text)


def test_the_random_layouts_reach_the_interleaved_class_on_most_seeds():
    """A generator that rarely interleaves cannot guard the order: most seeds must not be in order."""
    hits = sum(out_of_order(pdb_text(random_blocks(random.Random(seed)))) for seed in SEEDS)
    assert hits >= 0.7 * len(SEEDS), hits


@pytest.mark.parametrize("seed", SEEDS)
def test_the_table_reads_random_interleaved_layouts_in_the_vendor_order(tmp_path, seed):
    text = pdb_text(random_blocks(random.Random(seed), with_zero_ca=True))
    path = tmp_path / "s.pdb"
    path.write_text(text)
    expected = vendor_rows(text)
    assert by_chain(table_vendor_rows(path)) == by_chain(expected)
    _, sequences = read_numbering(path, altloc=_structure.VENDOR_ALTLOC)
    assert dict(sequences) == {
        chain: "".join(_structure._ONE_LETTER.get(name, "X") for _, name in reading)
        for chain, reading in by_chain(expected).items()
    }


@pytest.mark.parametrize("seed", range(40))
def test_random_interleaved_layouts_never_accept_an_invalid_draw(tmp_path, selection, seed):
    """Through prepare and collect: each position of chain A is refused exactly when it is fixed."""
    rng = random.Random(1000 + seed)
    blocks = random_blocks(rng, chains=["A"])
    rows = vendor_rows(pdb_text(blocks))
    idents = [f"A{ident}" for ident, _ in by_chain(rows)["A"]]
    mode = rng.choice(["fixed", "redesigned"])
    chosen = rng.sample(idents, rng.randint(1, max(1, len(idents) - 1)))
    call = Call(selection, tmp_path, blocks, **{f"{mode}_residues": chosen})
    fixed = dict(fixed_by_vendor(rows, "A", set(chosen), mode))
    for index in range(len(idents)):
        result = call.collect(call.draw_changing("A", index))
        if index in fixed:
            assert result.state == "failed", (index, fixed[index], result.metadata)
            assert f"chain A position {index + 1} ({fixed[index]})" in result.metadata["reason"]
        else:
            assert result.state == "complete", (index, result.metadata)
            assert result.metadata.get("fixed_positions") == (
                {"A": [[i, lab] for i, lab in sorted(fixed.items())]} if fixed else None
            )

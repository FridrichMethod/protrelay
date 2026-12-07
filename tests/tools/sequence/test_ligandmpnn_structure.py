import gzip
import hashlib
import inspect
import json
import tracemalloc
from pathlib import Path

import gemmi
import pytest

from protrelay.contracts import DEFAULT_MAX_DECOMPRESSED_BYTES
from protrelay.tools.sequence.ligandmpnn import _structure
from protrelay.tools.sequence.ligandmpnn._structure import (
    COORDINATE_TOLERANCE,
    StructureConversion,
    StructureConversionError,
    choose_altloc,
    convert_to_pdb,
    inspect_structure,
    read_numbering,
    residue_kind,
)

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "handoff"
CIF_HEADER = (
    "data_t\nloop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n"
    "_atom_site.label_atom_id\n_atom_site.label_alt_id\n_atom_site.label_comp_id\n"
    "_atom_site.label_asym_id\n_atom_site.label_entity_id\n_atom_site.label_seq_id\n"
    "_atom_site.pdbx_PDB_ins_code\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
    "_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n_atom_site.auth_seq_id\n"
    "_atom_site.auth_asym_id\n_atom_site.pdbx_PDB_model_num\n"
)


def mini_cif(residues, x="0.000"):
    """residues: (auth_chain, auth_number, name) rows, one CA atom each."""
    rows = [
        f"ATOM {i} C CA . {name} {chr(65 + i % 26)} 1 {i + 1} ? {x} 0.000 0.000 1.00 20.00 "
        f"{number} {chain} 1\n"
        for i, (chain, number, name) in enumerate(residues)
    ]
    return CIF_HEADER + "".join(rows) + "#\n"


def convert(tmp_path, name, **kwargs):
    return convert_to_pdb(FIXTURES / name, tmp_path / (Path(name).stem + ".pdb"), **kwargs)


def atoms(path, source_chain_of=lambda chain: chain):
    """(source chain, number, icode, name, atom, x, y, z) for every atom of the first model."""
    structure = gemmi.read_structure(str(path))
    return [
        (source_chain_of(chain.name), r.seqid.num, r.seqid.icode.strip(), r.name, a.name)
        + tuple(round(v, 6) for v in (a.pos.x, a.pos.y, a.pos.z))
        for chain in structure[0]
        for r in chain
        for a in r
    ]


def assert_same_atoms(source, conversion):
    """Every source atom (first model, author IDs) is present in the PDB within PDB precision."""
    reverse = conversion.reverse_chains
    want = {a[:5]: a[5:] for a in atoms(FIXTURES / source)}
    got = {a[:5]: a[5:] for a in atoms(conversion.output_path, reverse.__getitem__)}
    assert want.keys() == got.keys()
    for key, xyz in want.items():
        assert max(abs(p - q) for p, q in zip(xyz, got[key], strict=True)) <= COORDINATE_TOLERANCE


def test_multicharacter_chains_use_an_explicit_reversible_map(tmp_path):
    result = convert(tmp_path, "multichar_chains.cif")
    assert result.chain_map == (("AA", "B"), ("A", "A"), ("BB", "C"))
    assert result.reverse_chains == {"B": "AA", "A": "A", "C": "BB"}
    assert result.pdb_chains(["AA", "BB"]) == ["B", "C"]
    assert result.fasta_chain_order == ("A", "B", "C")
    assert dict(result.chain_sequences) == {"B": "AGS", "A": "VL", "C": "KD"}
    assert result.to_pdb_selector("AA:2") == "B2"
    assert result.to_pdb_selector("AA2") == "B2"
    assert result.to_pdb_selector("A2") == "A2"
    assert result.to_source_selector("B2") == "AA:2"
    assert result.to_source_selector("A2") == "A2"
    assert_same_atoms("multichar_chains.cif", result)
    text = Path(result.output_path).read_text()
    assert "REMARK 999 CHAIN AA -> B" in text and result.converted


def test_negative_numbers_and_insertion_codes_are_distinct_residues(tmp_path):
    result = convert(tmp_path, "negative_insertion.cif")
    keys = [(r.pdb_chain, r.pdb_number, r.pdb_icode) for r in result.numbering]
    assert keys == [("A", n, i) for n, i in [(-2, ""), (-1, ""), (0, ""), (1, ""), (1, "A")]] + [
        ("A", 1, "B"),
        ("A", 2, ""),
    ]
    assert result.to_pdb_selectors(["A-2", "A0", "A1", "A1A", "A1B"]) == [
        "A-2",
        "A0",
        "A1",
        "A1A",
        "A1B",
    ]
    assert result.to_source_selector("A1B") == "A1B"
    assert result.to_source_selector("A-1") == "A-1"
    lines = Path(result.output_path).read_text().splitlines()
    assert any(line[22:27] == "  -2 " for line in lines) and any(
        line[22:27] == "   1B" for line in lines
    )
    assert_same_atoms("negative_insertion.cif", result)
    with pytest.raises(StructureConversionError, match="No source residue"):
        result.to_pdb_selector("A3")


def test_chains_with_identical_sequences_stay_distinct_instances(tmp_path):
    result = convert(tmp_path, "identical_chains.cif")
    assert result.chain_sequences == (("A", "AGS"), ("B", "AGS"))
    assert [r.pdb_chain for r in result.numbering].count("A") == 3
    assert result.to_pdb_selector("A2") == "A2" and result.to_pdb_selector("B2") == "B2"
    assert {r.auth_chain for r in result.numbering} == {"A", "B"}
    assert_same_atoms("identical_chains.cif", result)


def test_ligand_and_magnesium_are_kept_as_hetatm(tmp_path):
    result = convert(tmp_path, "ligand_mg.cif")
    assert result.atoms_in == result.atoms_out == 13
    assert [(r.residue_name, r.kind) for r in result.numbering] == [
        ("ALA", "protein"),
        ("GLY", "protein"),
        ("ACT", "hetero"),
        ("MG", "hetero"),
    ]
    lines = Path(result.output_path).read_text().splitlines()
    hetero = [line for line in lines if line.startswith("HETATM")]
    assert len(hetero) == 5 and hetero[-1][12:16] == "MG  " and hetero[-1][76:78] == "MG"
    assert result.fasta_chain_order == ("A",)
    assert_same_atoms("ligand_mg.cif", result)


def test_label_and_author_identifiers_are_both_tracked(tmp_path):
    result = convert(tmp_path, "label_auth.cif")
    first = result.numbering[0]
    assert (first.auth_chain, first.auth_number, first.label_asym_id, first.label_seq_id) == (
        "P",
        10,
        "A",
        1,
    )
    magnesium = next(r for r in result.numbering if r.residue_name == "MG")
    assert (magnesium.auth_chain, magnesium.auth_number, magnesium.label_asym_id) == ("P", 300, "C")
    assert magnesium.label_seq_id is None
    assert result.to_pdb_selector("P10") == "P10"
    assert result.to_pdb_selector("A:1", scheme="label") == "P10"
    assert result.to_pdb_selector("B:2", scheme="label") == "Q21"
    with pytest.raises(StructureConversionError, match="No label residue"):
        result.to_pdb_selector("C:1", scheme="label")
    with pytest.raises(StructureConversionError, match="No source residue"):
        result.to_pdb_selector("P1")
    assert_same_atoms("label_auth.cif", result)


def test_model_and_altloc_policies_are_deterministic_and_reported(tmp_path):
    best = convert_to_pdb(FIXTURES / "altloc_models.cif", tmp_path / "best.pdb")
    first = convert_to_pdb(FIXTURES / "altloc_models.cif", tmp_path / "first.pdb", altloc="first")
    assert best.model_policy == first.model_policy == "model 1 of 2"
    assert (best.altloc_policy, first.altloc_policy) == ("highest-occupancy", "first")
    assert best.provenance["conformers_present"] is True
    assert best.atoms_in == 9 and best.atoms_out == 8 and best.atoms_dropped_by_altloc == 1

    def ca(result):
        return next(a for a in atoms(result.output_path) if a[4] == "CA" and a[1] == 2)

    assert ca(best)[6] == 0.5 and ca(first)[6] == 0.0
    second = convert_to_pdb(FIXTURES / "altloc_models.cif", tmp_path / "m2.pdb", model=2)
    assert second.model_policy == "model 2 of 2"
    assert min(a[5] for a in atoms(second.output_path)) == 49.0
    assert convert_to_pdb(FIXTURES / "altloc_models.cif", tmp_path / "best2.pdb").output_sha256 == (
        best.output_sha256
    )
    for bad in (0, 3):
        with pytest.raises(StructureConversionError, match="model"):
            convert_to_pdb(FIXTURES / "altloc_models.cif", tmp_path / "x.pdb", model=bad)
    with pytest.raises(StructureConversionError, match="altloc"):
        convert_to_pdb(FIXTURES / "altloc_models.cif", tmp_path / "x.pdb", altloc="last")
    assert not (tmp_path / "x.pdb").exists()


def test_highest_occupancy_ranks_conformers_by_the_mean_occupancy_of_their_atoms(tmp_path):
    # Residue 2 is ARG (listed first, occupancy 0.40, 11 atoms) and SER (0.60, 6 atoms): the
    # summed occupancy would favor ARG (4.4 against 3.6), the mean favors SER.
    best = convert(tmp_path, "altloc_size.cif")
    first = convert_to_pdb(FIXTURES / "altloc_size.cif", tmp_path / "first.pdb", altloc="first")
    assert best.chain_sequences == (("A", "GSG"),)
    assert first.chain_sequences == (("A", "GRG"),)
    assert [r.residue_name for r in best.numbering] == ["GLY", "SER", "GLY"]
    assert best.atoms_dropped_by_altloc == 11 and first.atoms_dropped_by_altloc == 6
    assert best.atoms_in == first.atoms_in == 25


def test_the_conformer_rule_is_one_function_with_stated_ties():
    ranked = {"A": [0.4] * 11, "B": [0.6] * 6}
    assert choose_altloc(ranked, "highest-occupancy") == "B"
    assert choose_altloc(ranked, "first") == "A"
    # equal means tie to the lowest identifier, however many atoms and whatever the file order
    assert choose_altloc({"B": [0.3] * 3, "A": [0.3] * 2}, "highest-occupancy") == "A"
    assert choose_altloc({"B": [0.5, 0.5], "A": [0.25, 0.75, 0.5]}, "highest-occupancy") == "A"
    assert choose_altloc({"B": [0.5], "A": [0.5, 0.0]}, "highest-occupancy") == "B"
    # means that differ only by float noise (0.2 against 0.19999999999999998) are equal
    noisy = {"B": [0.2], "A": [0.1, 0.2, 0.3]}
    assert choose_altloc(noisy, "highest-occupancy") == "A"
    assert choose_altloc({}, "highest-occupancy") is None
    with pytest.raises(StructureConversionError, match="altloc"):
        choose_altloc(ranked, "last")


def test_a_modified_residue_written_as_hetatm_stays_in_the_polymer_in_place(tmp_path):
    # ProDy's `protein` selection (what LigandMPNN reads) takes any residue with a CA atom whose
    # name is a standard or listed modified amino acid, HETATM or not. MSE is listed, HYP is not.
    result = convert(tmp_path, "modified_residue.cif")
    assert [(r.residue_name, r.kind) for r in result.numbering] == [
        ("ALA", "protein"),
        ("MSE", "protein"),
        ("HYP", "hetero"),
        ("GLY", "protein"),
        ("MG", "hetero"),
    ]
    assert result.chain_sequences == (("A", "AXG"),)
    lines = Path(result.output_path).read_text().splitlines()
    rows = [(line[:6].strip(), line[17:20].strip()) for line in lines if line[:6] != "REMARK"]
    order = [item for index, item in enumerate(rows) if item != rows[index - 1]]
    assert order == [
        ("ATOM", "ALA"),
        ("HETATM", "MSE"),
        ("ATOM", "GLY"),
        ("TER", "GLY"),
        ("HETATM", "HYP"),
        ("HETATM", "MG"),
        ("END", ""),
    ]
    assert_same_atoms("modified_residue.cif", result)
    # the PDB it wrote is itself a valid input that is published unchanged and reads the same
    again = convert_to_pdb(result.output_path, tmp_path / "again.pdb")
    assert again.converted is False and again.chain_sequences == result.chain_sequences
    assert {(r.auth_number, r.residue_name, r.kind) for r in again.numbering} == {
        (r.auth_number, r.residue_name, r.kind) for r in result.numbering
    }


def hetatm_pdb(*residues):
    """A PDB with ALA, one HETATM residue per `residues` row (name, atom names) and GLY."""
    lines = [pdb_atom(1, "CA", "ALA", "A", 1, 0.0)]
    serial = 2
    for number, (name, atom_names) in enumerate(residues, 2):
        for atom in atom_names:
            line = pdb_atom(serial, atom, name, "A", number, float(serial))
            lines.append("HETATM" + line[6:])
            serial += 1
    lines.append(pdb_atom(serial, "CA", "GLY", "A", len(residues) + 2, float(serial)))
    return "".join(lines) + "END\n"


@pytest.mark.parametrize(
    ("name", "atom_names", "kind"),
    [
        ("MSE", ("N", "CA", "C"), "protein"),  # listed modified amino acid with a CA atom
        ("MSE", ("N", "C"), "hetero"),  # listed, but no CA atom
        ("ALA", ("N", "C"), "hetero"),  # standard name, HETATM, no CA atom
        ("ALA", ("CA",), "protein"),
        ("HYP", ("N", "CA", "C"), "hetero"),  # CA atom, but not a listed amino acid
        ("MG", ("MG",), "hetero"),
    ],
)
def test_a_hetatm_residue_is_protein_only_when_listed_and_it_has_a_ca_atom(
    tmp_path, name, atom_names, kind
):
    assert residue_kind(name, True, atom_names) == kind
    source = tmp_path / "het.pdb"
    source.write_text(hetatm_pdb((name, atom_names)))
    result = convert_to_pdb(source, tmp_path / "out.pdb")
    assert [(r.residue_name, r.kind) for r in result.numbering][1] == (name, kind)
    # a residue on ATOM records is classified by name alone, with or without a CA atom
    assert residue_kind("ALA", False, ("N",)) == "protein"


#: ProDy 2.4.1 (`requirements.txt` of the pinned LigandMPNN source) `NONSTANDARD`, which its
#: `protein` selection adds to the twenty standard amino acids.
PRODY_2_4_1_MODIFIED = {
    "ASX", "GLX", "CSO", "CYX", "HIP", "HID", "HIE", "HSD", "HSE", "HSP", "MSE", "CME",
    "SEC", "SEP", "TPO", "PTR", "PHD", "XLE", "XAA", "MEN", "CSB",
}  # fmt: skip


def test_the_names_ligandmpnn_reads_as_protein_are_those_of_the_pinned_prody():
    assert _structure.PRODY_PROTEIN - set(_structure._ONE_LETTER) == PRODY_2_4_1_MODIFIED
    assert len(set(_structure._ONE_LETTER)) == 20


@pytest.mark.parametrize(
    "name", ["UNK", "HYP", "PCA", "ORN", "DAL", "MLY", "ALY", "ASH", "LYN", "HOH", "MG"]
)
def test_a_name_prody_does_not_select_is_not_protein_on_any_record_type(name):
    for hetero in (False, True):
        kind = residue_kind(name, hetero, ("N", "CA", "C", "O"))
        assert kind in ("hetero", "water"), (name, hetero, kind)


@pytest.mark.parametrize("name", sorted(PRODY_2_4_1_MODIFIED))
def test_a_modified_amino_acid_prody_selects_is_protein_on_either_record_type(name):
    assert residue_kind(name, True, ("N", "CA", "C")) == "protein"
    assert residue_kind(name, True, ("N", "C")) == "hetero"  # HETATM needs the CA atom
    assert residue_kind(name, False, ("N", "CA", "C")) == "protein"


def test_atom_record_amino_acids_that_prody_does_not_select_are_context_in_every_table(tmp_path):
    source = tmp_path / "odd.cif"
    names = ["ALA", "UNK", "HYP", "GLY", "ORN", "VAL", "HID"]
    source.write_text(mini_cif([("A", i, name) for i, name in enumerate(names, 1)]))
    result = convert_to_pdb(source, tmp_path / "odd.pdb")
    assert [(r.residue_name, r.kind) for r in result.numbering] == [
        ("ALA", "protein"),
        ("UNK", "hetero"),
        ("HYP", "hetero"),
        ("GLY", "protein"),
        ("ORN", "hetero"),
        ("VAL", "protein"),
        ("HID", "protein"),
    ]
    assert result.chain_sequences == (("A", "AGVX"),)
    assert read_numbering(result.output_path)[1] == result.chain_sequences
    # the polymer stays one block in file order: ATOM residues are never moved behind the TER
    lines = Path(result.output_path).read_text().splitlines()
    assert [line[17:20] for line in lines if line.startswith("ATOM")] == names


def test_the_first_altloc_policy_keeps_the_first_identifier_listed_in_the_file(tmp_path):
    # Identifiers listed out of sorted order: B first. The file order decides, not the sort.
    listed = {"B": [0.4, 0.4], "A": [0.6, 0.6]}
    assert choose_altloc(listed, "first") == "B"
    assert choose_altloc(listed, "highest-occupancy") == "A"
    source = tmp_path / "order.pdb"
    source.write_text(
        models_pdb(
            [
                pdb_atom(1, "N", "ALA", "A", 1, 0.0),
                pdb_atom(2, "CA", "ALA", "A", 1, 1.0, 0.4, "B"),
                pdb_atom(3, "CA", "ALA", "A", 1, 2.0, 0.6, "A"),
            ]
        )
    )
    first = convert_to_pdb(source, tmp_path / "first.pdb", altloc="first")
    xs = [float(x[30:38]) for x in output_lines(first) if x.startswith("ATOM")]
    assert xs == [0.0, 1.0]  # the conformer B, listed first, although A sorts first
    best = convert_to_pdb(source, tmp_path / "best.pdb")
    xs = [float(x[30:38]) for x in output_lines(best) if x.startswith("ATOM")]
    assert xs == [0.0, 2.0]
    # the same rule for mmCIF: ARG (identifier B) is listed first, SER (identifier A) second
    text = (FIXTURES / "altloc_size.cif").read_text()
    swapped = "".join(_swap_alt(line) for line in text.splitlines(keepends=True))
    cif = tmp_path / "swapped.cif"
    cif.write_text(swapped)
    first = convert_to_pdb(cif, tmp_path / "cif_first.pdb", altloc="first")
    best = convert_to_pdb(cif, tmp_path / "cif_best.pdb")
    assert first.chain_sequences == (("A", "GRG"),)
    assert best.chain_sequences == (("A", "GSG"),)


def _swap_alt(line):
    """Exchange the alternate location identifiers of ARG (A) and SER (B) in a fixture row."""
    fields = line.split()
    if len(fields) > 5 and fields[0] == "ATOM" and fields[5] in ("ARG", "SER"):
        fields[4] = {"A": "B", "B": "A"}[fields[4]]
        return " ".join(fields) + "\n"
    return line


def test_coordinates_round_trip_within_pdb_precision(tmp_path):
    result = convert(tmp_path, "precision.cif")
    want = {a[:5]: a[5:] for a in atoms(FIXTURES / "precision.cif")}
    got = {a[:5]: a[5:] for a in atoms(result.output_path)}
    assert want.keys() == got.keys()
    shifts = [abs(p - q) for key in want for p, q in zip(want[key], got[key], strict=True)]
    assert 0 < max(shifts) <= COORDINATE_TOLERANCE


def test_input_and_output_digests_and_record_round_trip(tmp_path):
    result = convert(tmp_path, "ligand_mg.cif")
    source = (FIXTURES / "ligand_mg.cif").read_bytes()
    assert result.input_sha256 == hashlib.sha256(source).hexdigest()
    assert result.output_sha256 == hashlib.sha256(Path(result.output_path).read_bytes()).hexdigest()
    assert result.input_format == "mmcif" and result.provenance["converter_version"] == 2
    restored = StructureConversion.from_dict(json.loads(json.dumps(result.to_dict())))
    assert restored == result
    assert restored.to_source_selector("A101") == "A101"
    with pytest.raises(StructureConversionError, match="schema"):
        StructureConversion.from_dict({**result.to_dict(), "schema_version": 2})


def test_clean_pdb_is_published_unchanged(tmp_path):
    source = FIXTURES / "design_clean.pdb"
    result = convert_to_pdb(source, tmp_path / "out" / "design.pdb")
    assert result.converted is False and result.provenance["passthrough"] is True
    assert Path(result.output_path).read_bytes() == source.read_bytes()
    assert result.input_sha256 == result.output_sha256
    assert result.input_format == "pdb" and result.chain_map == (("A", "A"), ("B", "B"))
    assert result.to_pdb_selector("B3") == "B3"


def test_pdb_with_conformers_or_models_is_rewritten_under_the_policy(tmp_path):
    pdb = tmp_path / "alt.pdb"
    pdb.write_text(
        "MODEL        1\n"
        "ATOM      1  CA AALA A   1       0.000   0.000   0.000  0.40 20.00           C\n"
        "ATOM      2  CA BALA A   1       0.000   1.000   0.000  0.60 20.00           C\n"
        "ENDMDL\nMODEL        2\n"
        "ATOM      1  CA  ALA A   1       9.000   9.000   9.000  1.00 20.00           C\n"
        "ENDMDL\nEND\n"
    )
    result = convert_to_pdb(pdb, tmp_path / "out.pdb")
    assert result.converted and result.model_policy == "model 1 of 2"
    assert result.atoms_dropped_by_altloc == 1
    assert [a[6] for a in atoms(result.output_path)] == [1.0]


def test_gzip_input_and_existing_destination(tmp_path):
    compressed = tmp_path / "x.cif.gz"
    compressed.write_bytes(gzip.compress((FIXTURES / "ligand_mg.cif").read_bytes(), mtime=0))
    result = convert_to_pdb(compressed, tmp_path / "x.pdb")
    assert result.input_sha256 == hashlib.sha256(compressed.read_bytes()).hexdigest()
    assert convert_to_pdb(compressed, tmp_path / "x.pdb").output_sha256 == result.output_sha256
    (tmp_path / "other.pdb").write_text("not the same\n")
    with pytest.raises(FileExistsError):
        convert_to_pdb(compressed, tmp_path / "other.pdb")
    assert (tmp_path / "other.pdb").read_text() == "not the same\n"
    assert sorted(p.name for p in tmp_path.iterdir() if p.name.startswith(".pdb-")) == []


def gzip_stream(tmp_path, megabytes, name="bomb.cif"):
    """A file named like an mmCIF whose bytes are gzip and expand to `megabytes` MiB of spaces."""
    path = tmp_path / name
    block = b" " * (1 << 20)
    with gzip.GzipFile(path, "wb", compresslevel=9, mtime=0) as stream:
        for _ in range(megabytes):
            stream.write(block)
    return path


def test_structure_reads_default_to_the_contract_decompression_limit():
    for reader in (inspect_structure, read_numbering, convert_to_pdb):
        default = inspect.signature(reader).parameters["max_decompressed_bytes"].default
        assert default == DEFAULT_MAX_DECOMPRESSED_BYTES


def test_a_gzip_stream_over_the_limit_is_refused_before_it_is_expanded(tmp_path):
    bomb = gzip_stream(tmp_path, 64)
    assert bomb.stat().st_size < 1 << 17
    destination = tmp_path / "out" / "bomb.pdb"
    tracemalloc.start()
    try:
        with pytest.raises(StructureConversionError, match=r"exceeds the limit of 1048576 bytes"):
            convert_to_pdb(bomb, destination, max_decompressed_bytes=1 << 20)
        with pytest.raises(StructureConversionError, match=r"exceeds the limit of 1048576 bytes"):
            inspect_structure(bomb, max_decompressed_bytes=1 << 20)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 8 << 20  # a few chunks, nowhere near the 64 MiB the stream expands to
    assert not destination.exists()


def test_a_plain_file_over_the_limit_is_refused_and_one_at_the_limit_is_read(tmp_path):
    source = FIXTURES / "ligand_mg.cif"
    size = source.stat().st_size
    result = convert_to_pdb(source, tmp_path / "ok.pdb", max_decompressed_bytes=size)
    assert result.atoms_in == 13
    with pytest.raises(StructureConversionError, match=f"exceeds the limit of {size - 1} bytes"):
        convert_to_pdb(source, tmp_path / "no.pdb", max_decompressed_bytes=size - 1)
    assert not (tmp_path / "no.pdb").exists()
    unlimited = convert_to_pdb(source, tmp_path / "all.pdb", max_decompressed_bytes=None)
    assert unlimited.output_sha256 == result.output_sha256


def test_the_compressed_file_is_bounded_too_and_corrupt_streams_are_named(tmp_path):
    packed = gzip.compress((FIXTURES / "ligand_mg.cif").read_bytes(), mtime=0)
    path = tmp_path / "x.cif"
    path.write_bytes(packed)
    with pytest.raises(StructureConversionError, match="exceeds the limit"):
        inspect_structure(path, max_decompressed_bytes=len(packed) - 1)
    for broken in (packed[: len(packed) // 2], packed[:20] + bytes(10) + packed[30:]):
        path.write_bytes(broken)
        with pytest.raises(StructureConversionError, match="Invalid gzip structure"):
            inspect_structure(path)
    assert inspect_structure(FIXTURES / "ligand_mg.cif").models == 1


def test_the_input_digest_is_that_of_the_bytes_that_were_parsed(tmp_path, monkeypatch):
    source = tmp_path / "x.cif"
    source.write_bytes((FIXTURES / "ligand_mg.cif").read_bytes())
    real = hashlib.sha256(source.read_bytes()).hexdigest()
    original = Path.open
    opened = []

    def reading(self, *args, **kwargs):
        if self == source:  # a writer replaces the file after the first read
            opened.append(1)
            if len(opened) > 1:
                return original(FIXTURES / "precision.cif", *args, **kwargs)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", reading)
    result = convert_to_pdb(source, tmp_path / "x.pdb")
    assert len(opened) == 1
    assert result.input_sha256 == real
    assert result.atoms_in == 13


def write(tmp_path, text, name="bad.cif"):
    path = tmp_path / name
    path.write_text(text)
    return path


@pytest.mark.parametrize(
    ("residues", "message"),
    [
        ([("A", 1, "ALA"), ("A", 1, "GLY")], "used by several residues"),
        ([("A", 10000, "ALA")], "outside the PDB range"),
        ([("A", -1000, "ALA")], "outside the PDB range"),
        ([("A", 1, "ALAX")], "Residue name"),
        ([("A", 1, "HOH")], "no protein residues"),
    ],
)
def test_unrepresentable_or_conflicting_structures_write_nothing(tmp_path, residues, message):
    source = write(tmp_path, mini_cif(residues))
    destination = tmp_path / "out" / "bad.pdb"
    with pytest.raises(StructureConversionError, match=message):
        convert_to_pdb(source, destination)
    assert not destination.exists()
    assert not destination.parent.exists() or not list(destination.parent.iterdir())


def test_coordinate_overflow_and_nonfinite_values_are_rejected(tmp_path):
    for x in ("123456.000", "nan"):
        source = write(tmp_path, mini_cif([("A", 1, "ALA")], x=x))
        with pytest.raises(StructureConversionError):
            convert_to_pdb(source, tmp_path / "x.pdb")
    assert not (tmp_path / "x.pdb").exists()


def test_no_chain_map_exists_for_more_chains_than_pdb_identifiers(tmp_path):
    source = write(tmp_path, mini_cif([(f"C{i:02d}", 1, "ALA") for i in range(63)]))
    with pytest.raises(StructureConversionError, match="No chain map"):
        convert_to_pdb(source, tmp_path / "x.pdb")
    fits = write(tmp_path, mini_cif([(f"C{i:02d}", 1, "ALA") for i in range(62)]), "fits.cif")
    assert len(convert_to_pdb(fits, tmp_path / "fits.pdb").reverse_chains) == 62


def test_explicit_chain_map_is_validated_and_honored(tmp_path):
    result = convert(tmp_path, "multichar_chains.cif", chain_map={"AA": "X", "BB": "Y"})
    assert result.chain_map == (("AA", "X"), ("A", "A"), ("BB", "Y"))
    assert result.fasta_chain_order == ("A", "X", "Y")
    for bad, message in (
        ({"AA": "A"}, "one-to-one"),
        ({"ZZ": "Z"}, "unknown source chains"),
        ({"AA": "XY"}, "not a letter or digit"),
        ({"AA": "-"}, "not a letter or digit"),
    ):
        with pytest.raises(StructureConversionError, match=message):
            convert(tmp_path, "multichar_chains.cif", chain_map=bad)


def test_ambiguous_selectors_require_the_explicit_form(tmp_path):
    source = write(tmp_path, mini_cif([("A", 12, "ALA"), ("A1", 2, "GLY")]))
    result = convert_to_pdb(source, tmp_path / "x.pdb")
    assert result.chain_map == (("A", "A"), ("A1", "B"))
    with pytest.raises(StructureConversionError, match="Ambiguous"):
        result.to_pdb_selector("A12")
    assert result.to_pdb_selector("A:12") == "A12"
    assert result.to_pdb_selector("A1:2") == "B2"
    assert result.to_source_selector("B2") == "A1:2"
    with pytest.raises(StructureConversionError, match="no known source chain"):
        result.to_pdb_selector("Z4")
    with pytest.raises(StructureConversionError, match="Invalid PDB residue selector"):
        result.to_source_selector("B")


def test_mmcif_without_author_identifiers_is_rejected(tmp_path):
    text = mini_cif([("A", 1, "ALA")]).replace("_atom_site.auth_asym_id\n", "")
    text = text.replace(" 1 A 1\n", " 1 1\n")
    with pytest.raises(StructureConversionError, match="auth_asym_id"):
        convert_to_pdb(write(tmp_path, text), tmp_path / "x.pdb")


def test_more_records_than_pdb_serial_numbers_write_nothing(tmp_path):
    """One residue with 100001 uniquely named atoms overflows the 5-column atom serial."""
    digits = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    rows = ["ATOM 1 C CA . ALA A 1 1 ? 0.000 0.000 0.000 1.00 20.00 1 A 1\n"]
    for i in range(100_000):
        name = "".join(digits[i // 36**k % 36] for k in (3, 2, 1, 0))
        rows.append(f"ATOM {i + 2} C {name} . ALA A 1 1 ? 0.000 0.000 0.000 1.00 20.00 1 A 1\n")
    source = write(tmp_path, CIF_HEADER + "".join(rows) + "#\n")
    destination = tmp_path / "out" / "big.pdb"
    with pytest.raises(StructureConversionError, match="atom serial"):
        convert_to_pdb(source, destination)
    assert not destination.exists()
    assert not destination.parent.exists() or not list(destination.parent.iterdir())


def _edit_lines(edit):
    """A renderer wrapper that applies `edit` to every record line of the true rendering."""
    from protrelay.tools.sequence.ligandmpnn import _structure

    original = _structure._pdb_text

    def render(residues, chain_map, remarks):
        text, count = original(residues, chain_map, remarks)
        return "\n".join(edit(text.splitlines())) + "\n", count

    return render


def _drop_atom(lines):
    return [ln for ln in lines if " O  " not in ln[:20]]


def _drop_residue(lines):
    return [ln for ln in lines if not (ln.startswith(("ATOM", "TER")) and ln[22:26] == "   2")]


def _blank_insertion_code(lines):
    return [ln[:26] + " " + ln[27:] if ln.startswith("ATOM") else ln for ln in lines]


def _rewrite_chain(lines):
    return [
        ln[:21] + "B" + ln[22:] if ln.startswith(("ATOM", "HETATM", "TER")) else ln for ln in lines
    ]


def _rename_residue(lines):
    return [ln[:17] + "SER" + ln[20:] if ln.startswith("ATOM") else ln for ln in lines]


def _change_element(lines):
    return [
        ln[:76] + " N" + ln[78:] if ln.startswith("ATOM") and " CA " in ln else ln for ln in lines
    ]


def _change_charge(lines):
    return [ln[:78] + "1+" if ln.startswith("ATOM") and " CA " in ln else ln for ln in lines]


def _move_atom(lines):
    return [
        ln.replace("   0.000   0.000   0.000  1.00", "   0.002   0.000   0.000  1.00")
        for ln in lines
    ]


@pytest.mark.parametrize(
    ("edit", "source", "message"),
    [
        (_drop_atom, "ligand_mg.cif", "Atom loss"),
        (_move_atom, "ligand_mg.cif", "moved"),
        (_drop_residue, "ligand_mg.cif", "Residue loss"),
        (_blank_insertion_code, "negative_insertion.cif", "Residue changed"),
        (_rewrite_chain, "ligand_mg.cif", "Residue changed"),
        (_rename_residue, "ligand_mg.cif", "Residue changed"),
        (_change_element, "ligand_mg.cif", "Atom identity changed"),
        (_change_charge, "ligand_mg.cif", "Charge changed"),
    ],
    ids=lambda value: value.__name__.strip("_") if callable(value) else None,
)
def test_readback_comparison_rejects_every_kind_of_loss_or_change(
    tmp_path, monkeypatch, edit, source, message
):
    from protrelay.tools.sequence.ligandmpnn import _structure

    monkeypatch.setattr(_structure, "_pdb_text", _edit_lines(edit))
    destination = tmp_path / "out" / "x.pdb"
    with pytest.raises(StructureConversionError, match=message):
        convert_to_pdb(FIXTURES / source, destination)
    assert not destination.exists()
    assert not destination.parent.exists() or not list(destination.parent.iterdir())


def pdb_atom(serial, atom, resname, chain, number, x, occupancy=1.0, altloc=" ", element="C"):
    return (
        f"ATOM  {serial:5d} {atom:<4}{altloc}{resname:>3} {chain}{number:4d}    "
        f"{x:8.3f}   0.000   0.000{occupancy:6.2f} 20.00          {element:>2}\n"
    )


def models_pdb(*models):
    """A PDB whose model k holds the atom lines of models[k]; one model is written bare."""
    if len(models) == 1:
        return "".join(models[0]) + "END\n"
    return (
        "".join(f"MODEL     {k:4d}\n{''.join(lines)}ENDMDL\n" for k, lines in enumerate(models, 1))
        + "END\n"
    )


def output_lines(result):
    return Path(result.output_path).read_text().splitlines()


def test_a_pdb_with_alternate_locations_only_is_rewritten_never_published(tmp_path):
    source = tmp_path / "alt.pdb"
    source.write_text(
        models_pdb(
            [
                pdb_atom(1, "N", "ALA", "A", 1, 0.0),
                pdb_atom(2, "CA", "ALA", "A", 1, 1.0, 0.4, "A"),
                pdb_atom(3, "CA", "ALA", "A", 1, 2.0, 0.6, "B"),
            ]
        )
    )
    result = convert_to_pdb(source, tmp_path / "out.pdb")
    assert result.converted is True and result.provenance["passthrough"] is False
    assert result.provenance["conformers_present"] is True
    assert result.provenance["models_in_input"] == 1
    assert (result.atoms_in, result.atoms_out, result.atoms_dropped_by_altloc) == (3, 2, 1)
    assert Path(result.output_path).read_bytes() != source.read_bytes()
    atom_lines = [line for line in output_lines(result) if line.startswith("ATOM")]
    assert [line[16] for line in atom_lines] == [" ", " "]  # no alternate location column left
    assert [float(line[30:38]) for line in atom_lines] == [0.0, 2.0]  # the 0.6 conformer
    first = convert_to_pdb(source, tmp_path / "first.pdb", altloc="first")
    first_atoms = [x for x in output_lines(first) if x.startswith("ATOM")]
    assert [float(line[30:38]) for line in first_atoms] == [0.0, 1.0]
    assert first.converted is True


@pytest.mark.parametrize(("model", "x"), [(1, 1.0), (2, 9.0)])
def test_a_two_model_pdb_is_rewritten_as_the_requested_model(tmp_path, model, x):
    source = tmp_path / "models.pdb"
    source.write_text(
        models_pdb(
            [pdb_atom(1, "CA", "ALA", "A", 1, 1.0)],
            [pdb_atom(1, "CA", "ALA", "A", 1, 9.0)],
        )
    )
    result = convert_to_pdb(source, tmp_path / f"out{model}.pdb", model=model)
    assert result.converted is True and result.provenance["passthrough"] is False
    assert result.provenance["models_in_input"] == 2
    assert result.model_policy == f"model {model} of 2"
    assert result.provenance["conformers_present"] is False
    lines = output_lines(result)
    assert not [line for line in lines if line.startswith(("MODEL", "ENDMDL"))]
    assert [float(line[30:38]) for line in lines if line.startswith("ATOM")] == [x]
    assert Path(result.output_path).read_bytes() != source.read_bytes()


def test_a_single_model_pdb_without_alternate_locations_is_still_published_unchanged(tmp_path):
    source = tmp_path / "plain.pdb"
    source.write_text(models_pdb([pdb_atom(1, "CA", "ALA", "A", 1, 1.0)]))
    result = convert_to_pdb(source, tmp_path / "out.pdb")
    assert result.converted is False
    assert Path(result.output_path).read_bytes() == source.read_bytes()


def cif_rows(*atoms):
    """atoms: (chain, number, residue, atom name, occupancy, element) rows of a one-model CIF."""
    rows = [
        f"ATOM {i} {element} {name} . {residue} {chr(65 + i % 26)} 1 {i + 1} ? {i}.000 0.000 "
        f"0.000 {occupancy} 20.00 {number} {chain} 1\n"
        for i, (chain, number, residue, name, occupancy, element) in enumerate(atoms)
    ]
    return CIF_HEADER + "".join(rows) + "#\n"


@pytest.mark.parametrize("element", ["X", "?", ".", "Xx"])
def test_an_atom_without_a_known_element_is_refused(tmp_path, element):
    source = write(
        tmp_path,
        cif_rows(("A", 1, "ALA", "N", "1.00", "N"), ("A", 1, "ALA", "CA", "1.00", element)),
    )
    destination = tmp_path / "out" / "bad.pdb"
    with pytest.raises(StructureConversionError, match="Atom CA of 'A' 1 ALA has no element"):
        convert_to_pdb(source, destination)
    assert not destination.exists()
    assert convert_to_pdb(
        write(tmp_path, cif_rows(("A", 1, "ALA", "CA", "1.00", "C")), "ok.cif"), tmp_path / "ok.pdb"
    ).converted


def test_a_residue_whose_ca_has_zero_occupancy_is_left_out_of_the_sequences(tmp_path):
    source = write(
        tmp_path,
        cif_rows(
            ("A", 1, "ALA", "CA", "1.00", "C"),
            ("A", 2, "GLY", "CA", "0.00", "C"),
            ("A", 3, "SER", "CA", "1.00", "C"),
            ("B", 1, "VAL", "CA", "0.00", "C"),
            ("B", 2, "LEU", "CA", "1.00", "C"),
        ),
    )
    result = convert_to_pdb(source, tmp_path / "out.pdb")
    assert dict(result.chain_sequences) == {"A": "AS", "B": "L"}
    # the residue stays in the PDB and the numbering table; only the sequence leaves it out
    assert [(r.pdb_chain, r.pdb_number) for r in result.numbering] == [
        ("A", 1),
        ("A", 2),
        ("A", 3),
        ("B", 1),
        ("B", 2),
    ]


def test_a_chain_whose_ca_atoms_all_have_zero_occupancy_has_no_sequence(tmp_path):
    source = write(
        tmp_path,
        cif_rows(("A", 1, "ALA", "CA", "1.00", "C"), ("B", 1, "VAL", "CA", "0.00", "C")),
    )
    result = convert_to_pdb(source, tmp_path / "out.pdb")
    assert dict(result.chain_sequences) == {"A": "A"}
    assert result.fasta_chain_order == ("A",)


def test_duplicate_atom_names_in_a_residue_are_refused(tmp_path):
    source = write(
        tmp_path,
        cif_rows(
            ("A", 1, "ALA", "CA", "1.00", "C"),
            ("A", 1, "ALA", "CA", "1.00", "C"),
            ("A", 2, "GLY", "CA", "1.00", "C"),
        ),
    )
    destination = tmp_path / "out" / "bad.pdb"
    with pytest.raises(StructureConversionError, match="Duplicate atom names in residue 'A' 1"):
        convert_to_pdb(source, destination)
    assert not destination.exists()


@pytest.mark.parametrize("chain", ["\x01", "\x7f"])
def test_a_chain_id_that_is_not_printable_ascii_is_refused(tmp_path, chain):
    # a CIF value is quoted so that gemmi reads the control character as part of the name
    source = write(tmp_path, cif_rows((f"'{chain}'", 1, "ALA", "CA", "1.00", "C")))
    destination = tmp_path / "out" / "bad.pdb"
    with pytest.raises(StructureConversionError, match="is not printable ASCII"):
        convert_to_pdb(source, destination)
    assert not destination.exists()
    plain = write(tmp_path, models_pdb([pdb_atom(1, "CA", "ALA", chain, 1, 0.0)]), "c.pdb")
    with pytest.raises(StructureConversionError, match="is not printable ASCII"):
        convert_to_pdb(plain, destination)
    assert not destination.exists()


def test_a_multicharacter_author_chain_is_rendered_as_chain_colon_number(tmp_path):
    source = write(
        tmp_path,
        cif_rows(
            ("AA", 7, "ALA", "CA", "1.00", "C"),
            ("B", 7, "GLY", "CA", "1.00", "C"),
            (":", 3, "SER", "CA", "1.00", "C"),
        ),
    )
    result = convert_to_pdb(source, tmp_path / "out.pdb", chain_map={"AA": "C", ":": "D"})
    assert result.to_source_selector("C7") == "AA:7"
    assert result.to_source_selector("B7") == "B7"
    assert result.to_source_selector("D3") == "::3"


@pytest.mark.parametrize("missing", [".", "?", "nan", "NaN"])
def test_a_missing_b_factor_is_left_blank_and_not_filled(tmp_path, missing):
    # gemmi reads "." and "?" as 20.0; the PDB must not state a value that the source lacks.
    rows = mini_cif([("A", 1, "GLY"), ("A", 2, "ALA")]).split("\n")
    rows[-3] = rows[-3].replace(" 1.00 20.00 ", f" 1.00 {missing} ")
    source = tmp_path / "missing.cif"
    source.write_text("\n".join(rows))

    result = convert_to_pdb(source, tmp_path / "missing.pdb")

    records = [
        line for line in Path(result.output_path).read_text().split("\n") if line.startswith("ATOM")
    ]
    assert [line[54:66] for line in records] == ["  1.00 20.00", "  1.00      "]
    assert [len(line) for line in records] == [len(records[0])] * 2


def test_an_infinite_b_factor_is_refused(tmp_path):
    source = tmp_path / "inf.cif"
    source.write_text(mini_cif([("A", 1, "GLY")]).replace(" 1.00 20.00 ", " 1.00 inf "))

    with pytest.raises(StructureConversionError, match="B factor"):
        convert_to_pdb(source, tmp_path / "inf.pdb")

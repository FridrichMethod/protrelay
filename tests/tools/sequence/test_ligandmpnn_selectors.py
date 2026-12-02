"""Selectors in author and label terms, and the re-read of the PDB against the CIF."""

import dataclasses
from pathlib import Path

import pytest

from protrelay.tools.sequence import ligandmpnn
from protrelay.tools.sequence.ligandmpnn._handoff import verify_conversion
from protrelay.tools.sequence.ligandmpnn._structure import (
    COORDINATE_TOLERANCE,
    StructureConversionError,
    convert_to_pdb,
)

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "handoff"
MAP = {"AA": "B", "BB": "C"}


def prepare(tmp_path, name, workdir="run", **extra):
    spec = {
        "backbone": str(FIXTURES / name),
        "seed": 12,
        "chains_to_design": ["A"],
        "runtime": {"source_dir": str(tmp_path / "source"), "assets": {"checkpoint": "weights"}},
        **extra,
    }
    return ligandmpnn.prepare(spec, tmp_path / workdir)


def argument(invocation, flag):
    return invocation.argv[invocation.argv.index(flag) + 1]


def test_author_selectors_are_translated_to_the_pdb_terms(tmp_path):
    invocation = prepare(
        tmp_path,
        "multichar_chains.cif",
        chains_to_design=["AA", "BB"],
        fixed_residues=["AA:1", "A2", "BB:2"],
        structure={"chain_map": MAP},
    )
    assert argument(invocation, "--chains_to_design") == "B,C"
    assert argument(invocation, "--fixed_residues") == "B1 A2 C2"
    record = ligandmpnn.read_conversion(invocation)
    assert [
        (s["given"], s["pdb"], s["residue_name"]) for s in record.selectors["fixed_residues"]
    ] == [
        ("AA:1", "B1", "ALA"),
        ("A2", "A2", "LEU"),
        ("BB:2", "C2", "ASP"),
    ]
    assert record.selectors["fixed_residues"][0]["label"] == "A:1"
    assert record.selectors["chains_to_design"] == [
        {"given": "AA", "pdb": "B"},
        {"given": "BB", "pdb": "C"},
    ]


def test_label_selectors_are_translated_and_not_confused_with_author_chains(tmp_path):
    kwargs = {"chains_to_design": ["A"], "structure": {"chain_map": MAP, "selectors": "label"}}
    invocation = prepare(
        tmp_path, "multichar_chains.cif", redesigned_residues=["A:2", "B:2"], **kwargs
    )
    # Label asym A is author chain AA (PDB chain B); label asym B is author chain A.
    assert argument(invocation, "--chains_to_design") == "B"
    assert argument(invocation, "--redesigned_residues") == "B2 A2"
    record = ligandmpnn.read_conversion(invocation)
    assert record.policies["selectors"] == "label"
    assert [s["auth"] for s in record.selectors["redesigned_residues"]] == ["AA:2", "A:2"]
    with pytest.raises(ValueError, match="asym:seq"):
        prepare(
            tmp_path, "multichar_chains.cif", workdir="bad", redesigned_residues=["A2"], **kwargs
        )


def test_author_numbers_are_not_label_sequence_ids(tmp_path):
    invocation = prepare(
        tmp_path,
        "label_auth.cif",
        chains_to_design=["P"],
        fixed_residues=["Q21", "Q:20"],
        structure={"model": 1},
    )
    assert argument(invocation, "--fixed_residues") == "Q21 Q20"
    with pytest.raises(ValueError, match="'Q2'"):
        prepare(
            tmp_path,
            "label_auth.cif",
            workdir="bad",
            chains_to_design=["P"],
            fixed_residues=["Q2"],
        )
    labeled = prepare(
        tmp_path,
        "label_auth.cif",
        workdir="label",
        chains_to_design=["A"],
        fixed_residues=["B:2", "A:1"],
        structure={"selectors": "label"},
    )
    assert argument(labeled, "--fixed_residues") == "Q21 P10"
    assert argument(labeled, "--chains_to_design") == "P"


def test_negative_numbers_and_insertion_codes_are_selected_exactly(tmp_path):
    invocation = prepare(
        tmp_path,
        "negative_insertion.cif",
        redesigned_residues=["A-2", "A1", "A1A", "A:1B"],
    )
    assert argument(invocation, "--redesigned_residues") == "A-2 A1 A1A A1B"
    record = ligandmpnn.read_conversion(invocation)
    assert [s["label"] for s in record.selectors["redesigned_residues"]] == [
        "A:1",
        "A:4",
        "A:5",
        "A:6",
    ]
    with pytest.raises(ValueError, match="'A1C'"):
        prepare(tmp_path, "negative_insertion.cif", workdir="bad", fixed_residues=["A1C"])


def edit_cif(text, change):
    """Rewrite the whitespace-separated tokens of every atom row with `change(tokens)`."""
    lines = []
    for line in text.splitlines():
        if line.startswith(("ATOM", "HETATM")):
            tokens = line.split()
            change(tokens)
            line = " ".join(tokens)
        lines.append(line)
    return "\n".join(lines) + "\n"


def written(tmp_path, name, change):
    path = tmp_path / name
    path.write_text(edit_cif((FIXTURES / "identical_chains.cif").read_text(), change))
    return path


def own_spec(tmp_path, path, **extra):
    return {
        "backbone": str(path),
        "seed": 12,
        "chains_to_design": ["1"],
        "runtime": {"source_dir": str(tmp_path), "assets": {"checkpoint": "weights"}},
        **extra,
    }


def test_an_ambiguous_plain_selector_must_use_the_explicit_form(tmp_path):
    chains = {"A": "1", "B": "11"}

    def rename(tokens):
        tokens[-3] = chains[tokens[-3]]

    path = written(tmp_path, "digits.cif", rename)
    spec = own_spec(tmp_path, path, structure={"chain_map": {"11": "B"}})
    with pytest.raises(ValueError, match="Ambiguous selector '111'"):
        ligandmpnn.prepare({**spec, "fixed_residues": ["111"]}, tmp_path / "run")
    invocation = ligandmpnn.prepare({**spec, "fixed_residues": ["11:1", "1:1"]}, tmp_path / "ok")
    assert argument(invocation, "--fixed_residues") == "B1 11"


def test_ligand_and_metal_selectors_are_refused_by_name(tmp_path):
    for selector, name in (("A101", "ACT"), ("A102", "MG")):
        with pytest.raises(ValueError, match=f"'{selector}'.*{name}.*not a protein residue"):
            prepare(tmp_path, "ligand_mg.cif", workdir=selector, fixed_residues=[selector])
    ok = prepare(tmp_path, "ligand_mg.cif", fixed_residues=["A1", "A2"])
    record = ligandmpnn.read_conversion(ok)
    assert (
        record.verification["atoms"]["source"]
        == record.verification["atoms"]["pdb"]
        == {
            "hydrogen": 0,
            "ligand_heavy": 4,
            "metal": 1,
            "nucleic_heavy": 0,
            "protein_heavy": 8,
            "water": 0,
        }
    )
    assert record.verification["hetero"] == [
        {"auth": "A:101", "name": "ACT", "atoms": 4, "category": "ligand_heavy"},
        {"auth": "A:102", "name": "MG", "atoms": 1, "category": "metal"},
    ]
    assert record.verification["selectors"] == 2
    assert record.verification["max_coordinate_shift"] == 0.0


def test_a_residue_selected_twice_is_refused(tmp_path):
    with pytest.raises(ValueError, match="selected twice"):
        prepare(tmp_path, "identical_chains.cif", fixed_residues=["A1", "A:1"])


@pytest.mark.parametrize("number", ["10000", "-1000"])
def test_residues_the_pdb_cannot_carry_are_rejected_with_the_residue_named(tmp_path, number):
    def renumber(tokens):
        if tokens[-3] == "A" and tokens[-5] == "1":
            tokens[-5] = number

    path = written(tmp_path, "far.cif", renumber)
    spec = own_spec(tmp_path, path, chains_to_design=["A"])
    with pytest.raises(ValueError, match=rf"'A' {number} ALA is outside the PDB range|{number}"):
        ligandmpnn.prepare(spec, tmp_path / "run")
    assert not (tmp_path / "run" / "backbone").exists()
    assert not (tmp_path / "run" / "structure_conversion.json").exists()


@pytest.fixture
def converted(tmp_path):
    directory = tmp_path / "pdb"
    directory.mkdir()
    return convert_to_pdb(FIXTURES / "ligand_mg.cif", directory / "ligand_mg.pdb")


def verify(converted, selections=()):
    return verify_conversion(
        FIXTURES / "ligand_mg.cif", converted, model=1, selections=list(selections)
    )


def edited(converted, edit):
    path = Path(converted.output_path)
    lines = path.read_text().splitlines()
    path.write_text("\n".join(edit(lines)) + "\n")


def test_the_untouched_conversion_verifies(converted):
    figures = verify(converted, [("A1", "auth", converted.residue("A1"))])
    assert figures["residues"] == 4 and figures["selectors"] == 1
    assert figures["coordinate_tolerance"] == COORDINATE_TOLERANCE


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (
            lambda lines: [
                line.replace("   3.800", "   3.802")
                if line[12:16] == " CA " and "GLY" in line
                else line
                for line in lines
            ],
            "precision",
        ),
        (
            lambda lines: [line for line in lines if line[12:16] != " O  " or "ALA" not in line],
            "Atoms",
        ),
        (lambda lines: [line.replace("GLY", "ALA") for line in lines], "not the same"),
        (lambda lines: [line for line in lines if "MG" not in line[12:16]], "Residue count"),
        (
            lambda lines: [
                line[:76] + "ZN" + line[78:]
                if line.startswith("HETATM") and line[76:78] == "MG"
                else line
                for line in lines
            ],
            "precision",
        ),
    ],
)
def test_a_changed_pdb_fails_verification(converted, edit, message):
    edited(converted, edit)
    with pytest.raises(StructureConversionError, match=message):
        verify(converted)


def test_a_selector_that_names_another_residue_fails_verification(converted):
    row = converted.residue("A2")
    wrong = dataclasses.replace(row, pdb_number=1)
    with pytest.raises(StructureConversionError, match="does not name the same residue"):
        verify(converted, [("A2", "auth", wrong)])
    with pytest.raises(StructureConversionError, match="not in the source"):
        verify(converted, [("A9", "auth", row)])
    with pytest.raises(StructureConversionError, match="no chain"):
        verify(converted, [("Z1", "auth", row)])


def test_a_renumbered_table_fails_verification(converted):
    rows = list(converted.numbering)
    rows[1] = dataclasses.replace(rows[1], pdb_number=7)
    with pytest.raises(StructureConversionError):
        verify(dataclasses.replace(converted, numbering=tuple(rows)))


def test_a_chain_map_that_disagrees_with_the_numbering_table_fails_verification(tmp_path):
    # Two chains with one sequence: only the chain map tells them apart.
    source = FIXTURES / "identical_chains.cif"
    done = convert_to_pdb(source, tmp_path / "pdb" / "identical_chains.pdb")
    assert dict(done.chain_map) == {"A": "A", "B": "B"}
    swapped = dataclasses.replace(done, chain_map=(("A", "B"), ("B", "A")))
    with pytest.raises(StructureConversionError, match="chain map"):
        verify_conversion(source, swapped, model=1, selections=[])


def test_a_selector_row_in_the_wrong_chain_fails_verification(tmp_path):
    source = FIXTURES / "identical_chains.cif"
    done = convert_to_pdb(source, tmp_path / "pdb" / "identical_chains.pdb")
    row = done.residue("A2")
    assert verify_conversion(source, done, model=1, selections=[("A2", "auth", row)])
    # B2 is the same residue name at the same number, so only the chain tells them apart.
    wrong = dataclasses.replace(row, pdb_chain="B")
    with pytest.raises(StructureConversionError, match="does not name the same residue"):
        verify_conversion(source, done, model=1, selections=[("A2", "auth", wrong)])


@pytest.mark.parametrize("policy", ["highest-occupancy", "first"])
def test_the_pdb_must_hold_the_conformer_the_policy_selects(tmp_path, policy):
    source = FIXTURES / "altloc_models.cif"
    done = convert_to_pdb(source, tmp_path / "a" / "pick.pdb", altloc=policy)
    assert verify_conversion(source, done, model=1, selections=[])
    # The conformer the policy did not pick is also in the source, but it is not what was asked.
    rival = "first" if policy == "highest-occupancy" else "highest-occupancy"
    wrong = convert_to_pdb(source, tmp_path / "b" / "pick.pdb", altloc=rival)
    Path(done.output_path).write_bytes(Path(wrong.output_path).read_bytes())
    with pytest.raises(StructureConversionError, match="conformer"):
        verify_conversion(source, done, model=1, selections=[])


def test_the_verifier_applies_the_conformer_rule_of_the_converter(tmp_path):
    # ARG (0.40, 11 atoms) is listed first and SER (0.60, 6 atoms) second: the mean occupancy
    # keeps SER, `first` keeps ARG, and the summed occupancy would have kept ARG.
    source = FIXTURES / "altloc_size.cif"
    best = convert_to_pdb(source, tmp_path / "a" / "size.pdb")
    assert verify_conversion(source, best, model=1, selections=[])["residues"] == 3
    first = convert_to_pdb(source, tmp_path / "b" / "size.pdb", altloc="first")
    assert verify_conversion(source, first, model=1, selections=[])["residues"] == 3
    claimed = dataclasses.replace(first, altloc_policy="highest-occupancy")
    with pytest.raises(StructureConversionError, match="differ in the PDB"):
        verify_conversion(source, claimed, model=1, selections=[])


def test_chains_to_design_follow_the_declared_selector_scheme(tmp_path):
    # multichar_chains.cif: label asym A is author chain AA (PDB chain B), label asym B is
    # author chain A (PDB chain A), label asym C is author chain BB (PDB chain C).
    label = {"chain_map": MAP, "selectors": "label"}
    both = prepare(
        tmp_path,
        "multichar_chains.cif",
        chains_to_design=["A", "C"],
        fixed_residues=["B:2"],
        structure=label,
    )
    assert argument(both, "--chains_to_design") == "B,C"
    assert argument(both, "--fixed_residues") == "A2"
    record = ligandmpnn.read_conversion(both)
    assert record.selectors["chains_to_design"] == [
        {"given": "A", "pdb": "B"},
        {"given": "C", "pdb": "C"},
    ]
    # The same text in the author scheme names the other chain.
    author = prepare(
        tmp_path,
        "multichar_chains.cif",
        workdir="author",
        chains_to_design=["A"],
        fixed_residues=["AA:2"],
        structure={"chain_map": MAP},
    )
    assert argument(author, "--chains_to_design") == "A"
    # An author chain that is not a label chain is refused under the label scheme, and the
    # reverse; neither is read in the other's terms.
    with pytest.raises(ValueError, match="No label chain 'AA'"):
        prepare(
            tmp_path,
            "multichar_chains.cif",
            workdir="bad1",
            chains_to_design=["AA"],
            structure=label,
        )
    with pytest.raises(ValueError, match="Unknown source chain 'C'"):
        prepare(
            tmp_path,
            "multichar_chains.cif",
            workdir="bad2",
            chains_to_design=["C"],
            structure={"chain_map": MAP},
        )
    for name in ("bad1", "bad2"):
        assert list((tmp_path / name).rglob("*.pdb")) == []
        assert not (tmp_path / name / "structure_conversion.json").exists()


def test_a_label_chain_without_protein_residues_cannot_be_designed(tmp_path):
    # label_auth.cif: label asym C is the magnesium ion, author chain P.
    label = {"selectors": "label"}
    with pytest.raises(ValueError, match="no protein residues"):
        prepare(tmp_path, "label_auth.cif", chains_to_design=["C"], structure=label)
    with pytest.raises(ValueError, match="No label chain 'Z'"):
        prepare(tmp_path, "label_auth.cif", workdir="two", chains_to_design=["Z"], structure=label)

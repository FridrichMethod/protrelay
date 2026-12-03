"""The structure input side of LigandMPNN: CIF and PDB backbones, policies, selectors, record."""

import json
from pathlib import Path

import pytest

from protrelay.contracts import Artifact, file_digest
from protrelay.tools.sequence import ligandmpnn
from protrelay.tools.sequence.ligandmpnn._structure import (
    StructureConversionError,
    convert_to_pdb,
    inspect_structure,
)

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "handoff"


def spec(tmp_path, backbone, **extra):
    return {
        "backbone": str(backbone),
        "seed": 12,
        "chains_to_design": ["A"],
        "runtime": {"source_dir": str(tmp_path / "source"), "assets": {"checkpoint": "weights"}},
        **extra,
    }


def prepare(tmp_path, name, workdir="run", **extra):
    return ligandmpnn.prepare(spec(tmp_path, FIXTURES / name, **extra), tmp_path / workdir)


def request(invocation):
    return invocation.settings["resident"]["request"]


def test_pdb_backbone_keeps_its_request_and_writes_no_conversion(tmp_path):
    invocation = prepare(tmp_path, "design_clean.pdb", fixed_residues=["A1"])
    assert request(invocation)["input"] == str((FIXTURES / "design_clean.pdb").resolve())
    assert "structure_conversion" not in invocation.settings
    assert sorted(p.name for p in (tmp_path / "run").iterdir()) == []
    assert invocation.settings["backbone_sha256"] == file_digest(FIXTURES / "design_clean.pdb")
    assert request(invocation)["fixed_residues"] == "A1"
    assert list(invocation.expected.values()) == [
        str(tmp_path / "run" / "native" / "seqs" / "design_clean.fa")
    ]


def test_cif_backbone_is_converted_into_the_member_workdir(tmp_path):
    invocation = prepare(tmp_path, "identical_chains.cif")
    converted = tmp_path / "run" / "backbone" / "identical_chains.pdb"
    assert converted.is_file()
    assert request(invocation)["input"] == str(converted)
    assert invocation.argv[invocation.argv.index("--pdb_path") + 1] == str(converted)
    assert invocation.settings["backbone_sha256"] == file_digest(converted)
    assert Path(invocation.expected["sequences"]).name == "identical_chains.fa"
    sidecar = tmp_path / "run" / "structure_conversion.json"
    assert invocation.settings["structure_conversion"] == {
        "sidecar": str(sidecar),
        "sha256": file_digest(sidecar),
    }


def test_conversion_record_names_source_output_policies_and_numbering(tmp_path):
    origin = {
        "role": "backbone",
        "tool": "rfd4",
        "declared_mode": "raw_native",
        "mode": "raw_native",
        "sha256": file_digest(FIXTURES / "identical_chains.cif"),
    }
    invocation = prepare(tmp_path, "identical_chains.cif", backbone_origin=origin)
    record = ligandmpnn.read_conversion(invocation)
    data = record.to_dict()
    assert data["kind"] == "protrelay.structure-handoff" and data["schema_version"] == 1
    assert data["source"] == {
        "role": "backbone",
        "tool": "rfd4",
        "declared_mode": "raw_native",
        "mode": "raw_native",
        "file": "identical_chains.cif",
        "format": "mmcif",
        "sha256": file_digest(FIXTURES / "identical_chains.cif"),
    }
    assert data["output"] == {
        "file": "identical_chains.pdb",
        "sha256": file_digest(tmp_path / "run" / "backbone" / "identical_chains.pdb"),
    }
    assert data["policies"]["model"] == {"value": 1, "explicit": False, "models_in_input": 1}
    assert data["policies"]["altloc"] == {
        "value": "highest-occupancy",
        "explicit": False,
        "conformers_present": False,
    }
    assert data["policies"]["chain_map"] == {"explicit": {}, "applied": [["A", "A"], ["B", "B"]]}
    assert data["policies"]["selectors"] == "auth"
    assert len(data["numbering_sha256"]) == 64
    assert record.numbering_sha256 == data["numbering_sha256"]
    assert record.conversion.fasta_chain_order == ("A", "B")
    assert str(tmp_path) not in json.dumps(data)


def test_record_without_origin_declares_the_mode_unknown(tmp_path):
    record = ligandmpnn.read_conversion(prepare(tmp_path, "identical_chains.cif"))
    assert record.source["role"] is None
    assert record.source["mode"] == record.source["declared_mode"] == "unknown"


def test_record_bytes_do_not_depend_on_the_workdir(tmp_path):
    first = prepare(tmp_path, "ligand_mg.cif", workdir="one")
    second = prepare(tmp_path, "ligand_mg.cif", workdir="two")
    assert (
        first.settings["structure_conversion"]["sha256"]
        == (second.settings["structure_conversion"]["sha256"])
    )
    again = prepare(tmp_path, "ligand_mg.cif", workdir="one")
    assert again.settings == first.settings


def test_a_different_conversion_in_the_same_workdir_is_refused(tmp_path):
    prepare(tmp_path, "ligand_mg.cif", workdir="one")
    with pytest.raises(FileExistsError):
        prepare(tmp_path, "ligand_mg.cif", workdir="one", structure={"altloc": "first"})


def test_collect_publishes_the_record_for_cif_calls_only(tmp_path):
    invocation = prepare(tmp_path, "identical_chains.cif")
    fasta = Path(invocation.expected["sequences"])
    fasta.parent.mkdir(parents=True)
    fasta.write_text(
        ">identical_chains, seed=12\nAGS:AGS\n>identical_chains, id=1, seed=12\nASS:AGS\n"
    )
    result = ligandmpnn.collect(invocation, "m")
    assert result.state == "complete", result.metadata
    assert [a.role for a in result.artifacts] == ["sequences", "structure_conversion"]
    summary = result.metadata["structure_conversion"]
    record = ligandmpnn.read_conversion(result)
    assert summary["source_sha256"] == record.source["sha256"]
    assert summary["output_sha256"] == record.output["sha256"] == result.metadata["backbone_sha256"]
    assert summary["numbering_sha256"] == record.numbering_sha256
    assert ligandmpnn.read_conversion(invocation).to_dict() == record.to_dict()

    plain = prepare(tmp_path, "design_clean.pdb", workdir="plain")
    fasta = Path(plain.expected["sequences"])
    fasta.parent.mkdir(parents=True)
    fasta.write_text(">design_clean, seed=12\nAGS:AGS\n>design_clean, id=1, seed=12\nASS:AGS\n")
    result = ligandmpnn.collect(plain, "m")
    assert [a.role for a in result.artifacts] == ["sequences"]
    assert set(result.metadata) == {
        "groups",
        "backbone_sha256",
        "seed",
        "fixed_positions",
        "native_chain_sha256",
        "designed_chains",
    }


def test_a_changed_record_fails_collection(tmp_path):
    invocation = prepare(tmp_path, "identical_chains.cif")
    fasta = Path(invocation.expected["sequences"])
    fasta.parent.mkdir(parents=True)
    fasta.write_text(">x, seed=12\nAGS:AGS\n>x, id=1, seed=12\nAGS:ASS\n")
    (tmp_path / "run" / "structure_conversion.json").write_text("{}")
    assert ligandmpnn.collect(invocation, "m").state == "failed"


def test_read_conversion_accepts_a_path_an_artifact_and_rejects_other_documents(tmp_path):
    invocation = prepare(tmp_path, "identical_chains.cif")
    sidecar = Path(invocation.settings["structure_conversion"]["sidecar"])
    expected = ligandmpnn.read_conversion(invocation).to_dict()
    assert ligandmpnn.read_conversion(sidecar).to_dict() == expected
    assert ligandmpnn.read_conversion(
        Artifact.from_path("structure_conversion", sidecar)
    ).to_dict() == (expected)
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"kind": "other", "schema_version": 1}))
    with pytest.raises(ValueError, match="structure handoff"):
        ligandmpnn.read_conversion(other)
    tampered = json.loads(sidecar.read_text())
    tampered["conversion"]["numbering"][0]["auth_number"] = 9
    other.write_text(json.dumps(tampered))
    with pytest.raises(ValueError, match="numbering"):
        ligandmpnn.read_conversion(other)
    with pytest.raises(ValueError, match="no structure conversion"):
        ligandmpnn.read_conversion(prepare(tmp_path, "design_clean.pdb", workdir="plain"))


@pytest.mark.parametrize("name", ["backbone.txt", "backbone.cif.bak", "backbone"])
def test_other_formats_are_refused(tmp_path, name):
    path = tmp_path / name
    path.write_text("data_x\n")
    with pytest.raises(ValueError, match="PDB or mmCIF"):
        ligandmpnn.prepare(spec(tmp_path, path), tmp_path / "run")


def test_a_stored_checkpoint_object_is_refused_with_the_way_to_get_a_view(tmp_path):
    digest = file_digest(FIXTURES / "identical_chains.cif")
    stored = tmp_path / "objects" / digest
    stored.parent.mkdir()
    stored.write_bytes((FIXTURES / "identical_chains.cif").read_bytes())
    with pytest.raises(ValueError, match="PDB or mmCIF") as error:
        ligandmpnn.prepare(spec(tmp_path, stored), tmp_path / "run")
    message = str(error.value)
    assert digest in message and "objects/<sha256>" in message
    assert "read_checkpoint(directory, views=...)" in message and "view_result(" in message
    # a name that is not a stored object gets the plain statement without that advice
    plain = tmp_path / "backbone.txt"
    plain.write_text("data_x\n")
    with pytest.raises(ValueError, match=r"\.pdb, \.cif, \.mmcif\), not 'backbone.txt'$"):
        ligandmpnn.prepare(spec(tmp_path, plain), tmp_path / "run2")


def test_conversion_parameters_need_a_cif(tmp_path):
    for extra in (
        {"structure": {"altloc": "first"}},
        {"structure": {}},
    ):
        with pytest.raises(ValueError, match="mmCIF"):
            prepare(tmp_path, "design_clean.pdb", **extra)


def test_unknown_conversion_parameters_are_refused(tmp_path):
    with pytest.raises(ValueError, match="structure"):
        prepare(tmp_path, "identical_chains.cif", structure={"models": 1})
    with pytest.raises(ValueError, match="selectors"):
        prepare(tmp_path, "identical_chains.cif", structure={"selectors": "pdb"})
    with pytest.raises(ValueError, match="altloc"):
        prepare(tmp_path, "identical_chains.cif", structure={"altloc": "last"})
    with pytest.raises(ValueError, match="model"):
        prepare(tmp_path, "identical_chains.cif", structure={"model": True})
    with pytest.raises(ValueError, match="model"):
        prepare(tmp_path, "identical_chains.cif", structure={"model": 2})
    assert not (tmp_path / "run" / "backbone").exists()


def test_model_and_altloc_must_be_chosen_when_the_file_needs_a_choice(tmp_path):
    chains = {"chains_to_design": ["A"]}
    with pytest.raises(ValueError, match="2 models"):
        prepare(tmp_path, "altloc_models.cif", structure={"altloc": "first"}, **chains)
    with pytest.raises(ValueError, match="alternate locations"):
        prepare(tmp_path, "altloc_models.cif", structure={"model": 1}, **chains)
    assert not (tmp_path / "run" / "backbone").exists()
    invocation = prepare(
        tmp_path, "altloc_models.cif", structure={"model": 2, "altloc": "first"}, **chains
    )
    data = ligandmpnn.read_conversion(invocation).to_dict()
    assert data["policies"]["model"] == {"value": 2, "explicit": True, "models_in_input": 2}
    assert data["policies"]["altloc"] == {
        "value": "first",
        "explicit": True,
        "conformers_present": True,
    }
    assert data["conversion"]["model_policy"] == "model 2 of 2"


def test_multicharacter_chains_need_an_explicit_reversible_map(tmp_path):
    with pytest.raises(ValueError, match=r"AA.*BB|BB.*AA") as error:
        prepare(tmp_path, "multichar_chains.cif", chains_to_design=["AA"])
    assert "chain_map" in str(error.value)
    assert not (tmp_path / "run" / "backbone").exists()
    with pytest.raises(ValueError, match="BB"):
        prepare(
            tmp_path,
            "multichar_chains.cif",
            chains_to_design=["AA"],
            structure={"chain_map": {"AA": "B"}},
        )
    invocation = prepare(
        tmp_path,
        "multichar_chains.cif",
        chains_to_design=["AA", "BB"],
        structure={"chain_map": {"AA": "B", "BB": "C"}},
    )
    assert invocation.argv[invocation.argv.index("--chains_to_design") + 1] == "B,C"
    data = ligandmpnn.read_conversion(invocation).to_dict()
    assert data["policies"]["chain_map"] == {
        "explicit": {"AA": "B", "BB": "C"},
        "applied": [["AA", "B"], ["A", "A"], ["BB", "C"]],
    }


def test_a_map_that_collides_with_a_kept_chain_is_refused(tmp_path):
    with pytest.raises(ValueError, match="one-to-one"):
        prepare(
            tmp_path,
            "multichar_chains.cif",
            chains_to_design=["A"],
            structure={"chain_map": {"AA": "A", "BB": "C"}},
        )


def test_single_character_chains_keep_their_ids(tmp_path):
    invocation = prepare(tmp_path, "identical_chains.cif", chains_to_design=["B"])
    assert invocation.argv[invocation.argv.index("--chains_to_design") + 1] == "B"
    record = ligandmpnn.read_conversion(invocation)
    assert record.conversion.chain_map == (("A", "A"), ("B", "B"))


def test_chains_to_design_must_name_protein_chains_of_the_source(tmp_path):
    with pytest.raises(ValueError, match="'Z'"):
        prepare(tmp_path, "identical_chains.cif", chains_to_design=["Z"])
    with pytest.raises(ValueError, match="chain identifiers"):
        prepare(tmp_path, "identical_chains.cif", chains_to_design=[])
    with pytest.raises(ValueError, match="twice"):
        prepare(tmp_path, "identical_chains.cif", chains_to_design=["A", "A"])
    with pytest.raises(ValueError, match="protein"):
        prepare(
            tmp_path,
            "label_auth.cif",
            chains_to_design=["P"],
            structure={"model": 1},
            redesigned_residues=["P:300"],
        )


def test_the_native_checks_still_apply_to_a_cif(tmp_path):
    with pytest.raises(ValueError, match="mutually exclusive"):
        prepare(tmp_path, "identical_chains.cif", fixed_residues=["A1"], redesigned_residues=["B1"])
    with pytest.raises(ValueError, match="seed"):
        prepare(tmp_path, "identical_chains.cif", seed=0)
    assert not (tmp_path / "run" / "backbone").exists()


CIF_HEADER = (
    "data_t\nloop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n"
    "_atom_site.label_atom_id\n_atom_site.label_alt_id\n_atom_site.label_comp_id\n"
    "_atom_site.label_asym_id\n_atom_site.label_entity_id\n_atom_site.label_seq_id\n"
    "_atom_site.pdbx_PDB_ins_code\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
    "_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n_atom_site.auth_seq_id\n"
    "_atom_site.auth_asym_id\n_atom_site.pdbx_PDB_model_num\n"
)


def mini_cif(residues):
    """residues: (auth chain, auth number, name) rows with one CA atom each."""
    rows = [
        f"ATOM {i} C CA . {name} {chr(65 + i % 26)} 1 {i + 1} ? 0.000 0.000 0.000 1.00 20.00 "
        f"{number} {chain} 1\n"
        for i, (chain, number, name) in enumerate(residues)
    ]
    return CIF_HEADER + "".join(rows) + "#\n"


@pytest.mark.parametrize(
    ("residues", "extra", "message"),
    [
        # conflict: two residues share chain, number and insertion code
        ([("A", 1, "ALA"), ("A", 1, "GLY")], {}, "used by several residues"),
        # loss: author numbers outside the PDB columns
        ([("A", 10000, "ALA")], {}, "outside the PDB range"),
        ([("A", -1000, "ALA")], {}, "outside the PDB range"),
        # truncation: a residue name of four characters
        ([("A", 1, "ALAX")], {}, "Residue name"),
        # chain overflow: 63 chains cannot be single PDB characters
        ([(f"C{i:02d}", 1, "ALA") for i in range(63)], {}, "63 chains exceed the 62"),
        ([("A", 1, "ALA"), ("AA", 1, "GLY")], {"chain_map": {"AA": "A"}}, "one-to-one"),
        # a structure without a designable chain
        ([("A", 1, "HOH")], {}, "no protein residues"),
    ],
)
def test_unrepresentable_structures_are_rejected_without_a_partial_workdir(
    tmp_path, residues, extra, message
):
    source = tmp_path / "bad.cif"
    source.write_text(mini_cif(residues))
    chains = ["A"]
    with pytest.raises(ValueError, match=message):
        ligandmpnn.prepare(
            spec(tmp_path, source, structure=extra, chains_to_design=chains),
            tmp_path / "run",
        )
    assert not (tmp_path / "run" / "backbone").exists()
    assert not (tmp_path / "run" / "structure_conversion.json").exists()


def test_the_mmcif_suffix_is_read_and_a_malformed_record_is_refused(tmp_path):
    path = tmp_path / "design.mmcif"
    path.write_text((FIXTURES / "ligand_mg.cif").read_text())
    invocation = ligandmpnn.prepare(spec(tmp_path, path), tmp_path / "run")
    assert Path(invocation.expected["sequences"]).name == "design.fa"
    sidecar = Path(invocation.settings["structure_conversion"]["sidecar"])
    data = json.loads(sidecar.read_text())
    del data["conversion"]["chain_map"]
    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Malformed"):
        ligandmpnn.read_conversion(broken)


def test_a_selector_that_is_not_text_leaves_no_converted_file(tmp_path):
    with pytest.raises(ValueError, match="not text"):
        prepare(tmp_path, "identical_chains.cif", fixed_residues=[5])
    assert not (tmp_path / "run" / "backbone" / "identical_chains.pdb").exists()


def _cif_without_models(kind):
    """An mmCIF that gemmi reads as zero models: no atoms, or no `label_alt_id` column."""
    text = (FIXTURES / "identical_chains.cif").read_text()
    if kind == "no_atoms":
        return "".join(line + "\n" for line in text.splitlines() if not line.startswith("ATOM"))
    columns = [line for line in text.splitlines() if line.startswith("_atom_site.")]
    drop = columns.index("_atom_site.label_alt_id")
    lines = []
    for line in text.splitlines():
        if line == "_atom_site.label_alt_id":
            continue
        if line.startswith("ATOM"):
            fields = line.split()
            del fields[drop]
            line = " ".join(fields)
        lines.append(line)
    return "\n".join(lines) + "\n"


@pytest.mark.parametrize("kind", ["no_atoms", "no_alt_id_column"])
def test_an_mmcif_without_a_readable_model_is_refused_by_name(tmp_path, kind):
    source = tmp_path / "empty.cif"
    source.write_text(_cif_without_models(kind))
    with pytest.raises(StructureConversionError, match="no model with atoms"):
        inspect_structure(source)
    with pytest.raises(StructureConversionError, match="no model with atoms"):
        convert_to_pdb(source, tmp_path / "out.pdb")
    with pytest.raises(StructureConversionError, match="no model with atoms"):
        ligandmpnn.prepare(spec(tmp_path, source), tmp_path / "run")
    assert not (tmp_path / "run" / "backbone").exists()
    assert not (tmp_path / "run" / "structure_conversion.json").exists()


def icode_cif(icode):
    """Chain A: ALA 1, GLY 5 with insertion code `icode`, SER 51 (label sequence 1 to 3)."""
    rows = [
        f"ATOM {i} C CA . {name} A 1 {i} {code} {3.8 * i:.3f} 0.000 0.000 1.00 20.00 {number} A 1\n"
        for i, (name, code, number) in enumerate(
            [("ALA", "?", 1), ("GLY", icode, 5), ("SER", "?", 51)], 1
        )
    ]
    return CIF_HEADER + "".join(rows) + "#\n"


def test_a_label_selector_may_name_a_residue_with_a_letter_insertion_code(tmp_path):
    source = tmp_path / "icode.cif"
    source.write_text(icode_cif("A"))
    structure = {"selectors": "label"}
    invocation = ligandmpnn.prepare(
        spec(tmp_path, source, structure=structure, fixed_residues=["A:2"]), tmp_path / "run"
    )
    assert request(invocation)["fixed_residues"] == "A5A"


@pytest.mark.parametrize("icode", ["1", "*", "-"])
def test_a_selector_cannot_name_a_residue_whose_insertion_code_is_not_a_letter(tmp_path, icode):
    # With code "1" the PDB text A51 would read as residue 51, the SER of the same chain.
    source = tmp_path / "icode.cif"
    source.write_text(icode_cif(icode))
    structure = {"selectors": "label"}
    with pytest.raises(ValueError, match="insertion code"):
        ligandmpnn.prepare(
            spec(tmp_path, source, structure=structure, fixed_residues=["A:2"]), tmp_path / "run"
        )
    assert not (tmp_path / "run" / "backbone" / "icode.pdb").exists()
    assert not (tmp_path / "run" / "structure_conversion.json").exists()


@pytest.mark.parametrize(
    ("policy", "name", "sequence", "dropped", "atoms"),
    [
        ("highest-occupancy", "THR", "ATG", 5, ("OG1", "CG2")),
        ("first", "SER", "ASG", 6, ("OG",)),
    ],
)
def test_microheterogeneity_follows_the_conformer_policy(
    tmp_path, policy, name, sequence, dropped, atoms
):
    # Residue 2 is SER (conformer A, occupancy 0.40) and THR (conformer B, 0.60) at one identity.
    invocation = prepare(tmp_path, "microheterogeneity.cif", structure={"altloc": policy})
    record = ligandmpnn.read_conversion(invocation)
    assert [(row.auth_number, row.residue_name) for row in record.conversion.numbering] == [
        (1, "ALA"),
        (2, name),
        (3, "GLY"),
    ]
    assert record.conversion.chain_sequences == (("A", sequence),)
    assert record.conversion.atoms_dropped_by_altloc == dropped
    assert record.flags == ("unknown_mode",)  # the conformer choice itself is not flagged
    pdb = (tmp_path / "run" / "backbone" / "microheterogeneity.pdb").read_text()
    side_chain = {line[12:16].strip() for line in pdb.splitlines() if line[17:20] == name}
    assert side_chain == {"N", "CA", "C", "O", *atoms}
    assert {line[17:20] for line in pdb.splitlines() if line.startswith("ATOM")} == {
        "ALA",
        name,
        "GLY",
    }


@pytest.mark.parametrize(
    ("policy", "name", "sequence", "dropped"),
    [("highest-occupancy", "SER", "GSG", 11), ("first", "ARG", "GRG", 6)],
)
def test_a_larger_conformer_with_lower_occupancy_loses_under_highest_occupancy(
    tmp_path, policy, name, sequence, dropped
):
    # ARG (conformer A, occupancy 0.40, 11 atoms) against SER (conformer B, 0.60, 6 atoms).
    invocation = prepare(tmp_path, "altloc_size.cif", structure={"altloc": policy})
    record = ligandmpnn.read_conversion(invocation)
    assert [row.residue_name for row in record.conversion.numbering] == ["GLY", name, "GLY"]
    assert record.conversion.chain_sequences == (("A", sequence),)
    assert record.conversion.atoms_dropped_by_altloc == dropped
    assert record.verification["residues"] == 3


def test_a_modified_residue_in_the_chain_is_a_polymer_residue_with_a_flag(tmp_path):
    invocation = prepare(tmp_path, "modified_residue.cif", fixed_residues=["A-5", "A-4"])
    record = ligandmpnn.read_conversion(invocation)
    assert record.conversion.chain_sequences == (("A", "AXG"),)
    assert record.flags == ("unknown_mode", "nonstandard_protein_residue:MSE=1")
    assert request(invocation)["fixed_residues"] == "A-5 A-4"
    atoms = record.verification["atoms"]
    assert atoms["source"] == atoms["pdb"]
    assert atoms["pdb"]["protein_heavy"] == 15 and atoms["pdb"]["ligand_heavy"] == 5
    assert [h["name"] for h in record.verification["hetero"]] == ["HYP", "MG"]
    with pytest.raises(ValueError, match="not a protein residue"):
        prepare(tmp_path, "modified_residue.cif", workdir="two", fixed_residues=["A-3"])


def test_microheterogeneity_needs_a_conformer_policy_and_cannot_be_selected(tmp_path):
    with pytest.raises(ValueError, match="alternate locations"):
        prepare(tmp_path, "microheterogeneity.cif")
    structure = {"altloc": "first"}
    with pytest.raises(ValueError, match="names several residues"):
        prepare(tmp_path, "microheterogeneity.cif", structure=structure, fixed_residues=["A2"])
    structure = {"altloc": "first", "selectors": "label"}
    with pytest.raises(ValueError, match="names several residues"):
        prepare(
            tmp_path, "microheterogeneity.cif", structure=structure, redesigned_residues=["A:2"]
        )
    assert not (tmp_path / "run" / "backbone" / "microheterogeneity.pdb").exists()
    assert not (tmp_path / "run" / "structure_conversion.json").exists()
    invocation = prepare(
        tmp_path, "microheterogeneity.cif", structure={"altloc": "first"}, fixed_residues=["A1"]
    )
    assert request(invocation)["fixed_residues"] == "A1"

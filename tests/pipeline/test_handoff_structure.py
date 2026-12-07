"""Design results of the four producers handed to LigandMPNN, with the record that traces them."""

import dataclasses
import json
import shutil
from pathlib import Path

import pytest

from protrelay import tools
from protrelay.contracts import Artifact, ToolResult
from protrelay.pipeline import select_artifact
from protrelay.pipeline.handoff import (
    backbone_input,
    origin_of,
    read_placeholder_receipt,
    require_modes,
    structure_lineage,
)
from protrelay.tools.sequence import ligandmpnn
from protrelay.tools.sequence.ligandmpnn._structure import COORDINATE_TOLERANCE


def prepare(tmp_path, selected, tool, workdir="lm", **extra):
    spec = {
        **backbone_input(selected, tool=tool),
        "seed": 1,
        "runtime": {
            "source_dir": str(tmp_path / "source"),
            "assets": {"checkpoint": {"path": "weights"}},
        },
        **extra,
    }
    return ligandmpnn.prepare(spec, tmp_path / workdir)


def argument(invocation, flag):
    return invocation.argv[invocation.argv.index(flag) + 1]


def test_every_fixture_role_is_a_declared_role(producers):
    for result in (producers.rfd4(), producers.bindcraft2()):
        declaration = tools.declaration(result.tool)
        for artifact in result.artifacts:
            output, _ = declaration.output(artifact.role)
            assert (output.kind, output.mode) == ("structure", "raw_native")


def test_rfd4_native_backbone_keeps_author_numbering_ligand_and_metal(tmp_path, producers):
    result = producers.rfd4()
    selected = select_artifact(result, kind="structure", mode="raw_native")
    invocation = prepare(
        tmp_path, selected, "rfd4", chains_to_design=["A"], fixed_residues=["B-1", "B:0", "B1A"]
    )
    assert argument(invocation, "--fixed_residues") == "B-1 B0 B1A"
    record = ligandmpnn.read_conversion(invocation)
    assert record.source["role"] == "backbone" and record.source["mode"] == "raw_native"
    assert record.flags == ()
    assert record.conversion.fasta_chain_order == ("A", "B")
    assert dict(record.conversion.chain_sequences) == {"A": "GGGG", "B": "SLVT"}
    assert [(h["auth"], h["name"], h["category"]) for h in record.verification["hetero"]] == [
        ("B:201", "ACT", "ligand_heavy"),
        ("B:202", "MG", "metal"),
    ]
    assert record.verification["max_coordinate_shift"] <= COORDINATE_TOLERANCE
    keys = [(r.pdb_chain, r.pdb_number, r.pdb_icode) for r in record.conversion.numbering]
    assert ("B", -1, "") in keys and ("B", 1, "A") in keys
    lineage = structure_lineage(result, record)
    assert lineage.raw_native_sha256 == lineage.source_sha256 == selected.artifact.sha256
    assert lineage.placeholder_sha256 is None
    assert [s.operation for s in lineage.steps] == ["convert_to_pdb"]
    assert lineage.pdb_sha256 == record.output["sha256"]


def test_bindcraft2_ranked_structure_keeps_the_identical_target_chains_apart(tmp_path, producers):
    result = producers.bindcraft2()
    selected = select_artifact(result, kind="structure", index=1)
    invocation = prepare(
        tmp_path,
        selected,
        "bindcraft2",
        chains_to_design=["A"],
        redesigned_residues=["B10", "C11"],
    )
    assert argument(invocation, "--redesigned_residues") == "B10 C11"
    record = ligandmpnn.read_conversion(invocation)
    assert record.source["role"] == "ranked_structure_1"
    sequences = dict(record.conversion.chain_sequences)
    assert sequences["B"] == sequences["C"] == "SL" and sequences["A"] == "YLE"
    assert record.conversion.fasta_chain_order == ("A", "B", "C")
    assert [s["auth"] for s in record.selectors["redesigned_residues"]] == ["B:10", "C:11"]


def test_boltzgen_without_replacement_is_one_file_under_two_roles(tmp_path, producers):
    result = producers.boltzgen(replaced=False)
    assert result.metadata["sequence_is_placeholder"] is False
    backbone = select_artifact(result, role="backbone")
    native = select_artifact(result, role="native_structure")
    assert backbone.artifact.sha256 == native.artifact.sha256 and backbone.path == native.path
    assert (backbone.mode, backbone.is_placeholder) == ("placeholder", False)
    assert origin_of(backbone)["declared_mode"] == "placeholder"
    assert origin_of(backbone)["mode"] == origin_of(native)["mode"] == "raw_native"

    # The target chain has two characters: without a map the conversion names it.
    with pytest.raises(ValueError, match="'TT'"):
        prepare(tmp_path, backbone, "boltzgen", chains_to_design=["A"], workdir="bare")
    structure = {"chain_map": {"TT": "T"}}
    records = []
    for name, selected in (("one", backbone), ("two", native)):
        invocation = prepare(
            tmp_path,
            selected,
            "boltzgen",
            chains_to_design=["A"],
            structure=structure,
            workdir=name,
        )
        records.append(ligandmpnn.read_conversion(invocation))
    one, two = records
    assert one.conversion.chain_map == (("A", "A"), ("TT", "T"), ("M", "M"))
    assert one.output == two.output and one.numbering_sha256 == two.numbering_sha256
    assert (one.source["role"], two.source["role"]) == ("backbone", "native_structure")
    assert (one.source["declared_mode"], two.source["declared_mode"]) == (
        "placeholder",
        "raw_native",
    )
    assert one.source["sha256"] == two.source["sha256"]
    lineage = structure_lineage(result, one)
    assert lineage.shared_roles == ("native_structure", "backbone")
    assert lineage.mode == "raw_native" and lineage.declared_mode == "placeholder"
    assert lineage.placeholder_sha256 is None
    assert [s.operation for s in lineage.steps] == ["convert_to_pdb"]
    assert structure_lineage(result, two).source_role == "native_structure"


def test_boltzgen_placeholder_traces_native_placeholder_and_pdb(tmp_path, producers):
    result = producers.boltzgen(replaced=True)
    assert result.metadata["sequence_is_placeholder"] is True
    placeholder = select_artifact(result, kind="structure", mode="placeholder")
    native = select_artifact(result, kind="structure", mode="raw_native")
    assert (placeholder.role, native.role) == ("backbone", "native_structure")
    assert placeholder.artifact.sha256 != native.artifact.sha256 and placeholder.is_placeholder
    structure = {"chain_map": {"TT": "T"}}
    held = prepare(
        tmp_path, placeholder, "boltzgen", chains_to_design=["A"], structure=structure, workdir="p"
    )
    record = ligandmpnn.read_conversion(held)
    assert record.flags == ("placeholder_backbone",)
    assert dict(record.conversion.chain_sequences)["A"] == "AAA"
    lineage = structure_lineage(result, record)
    assert lineage.mode == "placeholder" and lineage.declared_mode == "placeholder"
    assert lineage.raw_native_sha256 == native.artifact.sha256
    assert lineage.placeholder_sha256 == placeholder.artifact.sha256 == record.source["sha256"]
    assert lineage.pdb_sha256 == record.output["sha256"]
    assert [(s.operation, s.source_sha256, s.sha256) for s in lineage.steps] == [
        ("derive_placeholder", native.artifact.sha256, placeholder.artifact.sha256),
        ("convert_to_pdb", placeholder.artifact.sha256, record.output["sha256"]),
    ]
    assert "UNK -> ALA" in lineage.steps[0].detail

    # The raw native structure still carries the unreplaced UNK residues: it converts, and
    # the record says so. LigandMPNN does not read UNK as protein, so the chain that holds only
    # UNK has nothing to design and the target chain is the one this call designs.
    with pytest.raises(ValueError, match="Chain 'A' has no protein residues to design"):
        prepare(
            tmp_path, native, "boltzgen", chains_to_design=["A"], structure=structure, workdir="m"
        )
    raw = prepare(
        tmp_path, native, "boltzgen", chains_to_design=["TT"], structure=structure, workdir="n"
    )
    raw_record = ligandmpnn.read_conversion(raw)
    assert raw_record.flags == ("polymer_residue_not_protein:UNK=3",)
    raw_lineage = structure_lineage(result, raw_record)
    assert raw_lineage.mode == "raw_native" and raw_lineage.placeholder_sha256 is None
    assert raw_lineage.raw_native_sha256 == native.artifact.sha256


def test_the_consumer_decides_which_structure_a_step_accepts(tmp_path, producers):
    result = producers.boltzgen(replaced=True)
    placeholder = select_artifact(result, role="backbone")
    native = select_artifact(result, role="native_structure")
    assert backbone_input(placeholder, modes=["placeholder"])["backbone_modes"] == ["placeholder"]
    with pytest.raises(ValueError, match=r"LigandMPNN needs.*raw_native.*'backbone'.*placeholder"):
        backbone_input(placeholder, modes=["raw_native"])
    with pytest.raises(ValueError, match="'native_structure'.*raw_native"):
        backbone_input(native, modes=["placeholder"])
    with pytest.raises(ValueError, match="Unknown structure mode"):
        require_modes(placeholder, ["native"], step="x")
    # A caller that lists no modes and states a mode afterwards is checked by prepare itself.
    spec = {
        "backbone": str(placeholder.path),
        "backbone_origin": origin_of(placeholder),
        "backbone_modes": ["raw_native"],
        "seed": 1,
        "chains_to_design": ["A"],
        "structure": {"chain_map": {"TT": "T"}},
        "runtime": {"source_dir": str(tmp_path), "assets": {"checkpoint": {"path": "weights"}}},
    }
    with pytest.raises(ValueError, match="accepts \\['raw_native'\\]"):
        ligandmpnn.prepare(spec, tmp_path / "refused")
    assert not (tmp_path / "refused" / "backbone").exists()


def test_a_placeholder_labeled_native_is_found_by_the_lineage(tmp_path, producers):
    result = producers.boltzgen(replaced=True)
    placeholder = select_artifact(result, role="backbone")
    lie = {**origin_of(placeholder), "mode": "raw_native"}
    invocation = ligandmpnn.prepare(
        {
            "backbone": str(placeholder.path),
            "backbone_origin": lie,
            "seed": 1,
            "chains_to_design": ["A"],
            "structure": {"chain_map": {"TT": "T"}},
            "runtime": {"source_dir": str(tmp_path), "assets": {"checkpoint": {"path": "weights"}}},
        },
        tmp_path / "lm",
    )
    record = ligandmpnn.read_conversion(invocation)
    assert record.source["mode"] == "raw_native" and "placeholder_backbone" not in record.flags
    with pytest.raises(ValueError, match="calls role 'backbone' 'raw_native'"):
        structure_lineage(result, record)
    wrong = {**origin_of(placeholder), "sha256": "0" * 64}
    with pytest.raises(ValueError, match="digest"):
        ligandmpnn.prepare(
            {
                "backbone": str(placeholder.path),
                "backbone_origin": wrong,
                "seed": 1,
                "chains_to_design": ["A"],
                "structure": {"chain_map": {"TT": "T"}},
                "runtime": {
                    "source_dir": str(tmp_path),
                    "assets": {"checkpoint": {"path": "weights"}},
                },
            },
            tmp_path / "wrong",
        )


def test_pxdesign_placeholder_is_always_a_placeholder(tmp_path, producers):
    result = producers.pxdesign()
    placeholder = select_artifact(result, kind="structure", mode="placeholder")
    native = select_artifact(result, kind="structure", mode="raw_native")
    assert (placeholder.role, native.role) == ("backbone", "native_structure")
    assert placeholder.is_placeholder
    invocation = prepare(tmp_path, placeholder, "pxdesign", chains_to_design=["A"], workdir="p")
    record = ligandmpnn.read_conversion(invocation)
    assert record.flags == ("placeholder_backbone",)
    assert record.conversion.chain_sequences == (("A", "GGG"), ("B", "KD"))
    assert [h["name"] for h in record.verification["hetero"]] == ["MG"]
    lineage = structure_lineage(result, record)
    assert lineage.raw_native_sha256 == native.artifact.sha256
    assert lineage.placeholder_sha256 == placeholder.artifact.sha256
    assert "xpb -> GLY" in lineage.steps[0].detail

    # The native xpb residues are not amino acids: there is nothing to design in chain A.
    with pytest.raises(ValueError, match="Chain 'A' has no protein residues"):
        prepare(tmp_path, native, "pxdesign", chains_to_design=["A"], workdir="n")
    flagged = prepare(tmp_path, native, "pxdesign", chains_to_design=["B"], workdir="m")
    assert ligandmpnn.read_conversion(flagged).flags == ("unrecognized_polymer_residue:xpb=3",)


def test_placeholder_receipts_are_read_per_producer_and_verified(tmp_path, producers):
    boltzgen = producers.boltzgen(replaced=True)
    receipt = select_artifact(boltzgen, role="placeholder")
    trace = read_placeholder_receipt(
        receipt.artifact,
        native=select_artifact(boltzgen, role="native_structure").artifact,
        placeholder=select_artifact(boltzgen, role="backbone").artifact,
    )
    assert trace.producer == "boltzgen" and trace.native_format == "boltzgen-atom14-UNK"
    assert (trace.replaced, trace.replacement) == ("UNK", "ALA")
    assert trace.residues == (("A", "1"), ("A", "2"), ("A", "3"))
    assert trace.verified == ("native", "placeholder")
    px = producers.pxdesign()
    px_trace = read_placeholder_receipt(select_artifact(px, role="placeholder").artifact)
    assert (px_trace.producer, px_trace.replaced, px_trace.replacement) == (
        "pxdesign",
        "xpb",
        "GLY",
    )
    assert px_trace.verified == ()

    swapped = tmp_path / "other.cif"
    shutil.copyfile(select_artifact(px, role="native_structure").path, swapped)
    swapped.write_text(swapped.read_text() + "# changed\n")
    with pytest.raises(ValueError, match="native structure differs"):
        read_placeholder_receipt(select_artifact(px, role="placeholder").artifact, native=swapped)
    with pytest.raises(ValueError, match="placeholder structure differs"):
        read_placeholder_receipt(
            select_artifact(px, role="placeholder").artifact, placeholder=swapped
        )

    document = json.loads(select_artifact(px, role="placeholder").path.read_text())
    for change, message in (
        ({"native_format": "other"}, "Unknown placeholder receipt format"),
        # A tool that writes no placeholder receipt states the empty format.
        ({"native_format": ""}, "Unknown placeholder receipt format"),
        ({"native_format": None}, "Unknown placeholder receipt format"),
        ({"schema_version": 2}, "version 1"),
        ({"prepared_structure": None}, "lacks"),
    ):
        broken = tmp_path / "broken.json"
        broken.write_text(json.dumps({**document, **change}))
        with pytest.raises(ValueError, match=message):
            read_placeholder_receipt(broken)
    broken.write_text("not json")
    with pytest.raises(ValueError, match="Unreadable"):
        read_placeholder_receipt(broken)


def test_both_placeholder_receipts_share_one_layout_and_boltzgen_adds_its_own_keys(producers):
    boltzgen, pxdesign = (
        json.loads(select_artifact(result, role="placeholder").path.read_text())
        for result in (producers.boltzgen(replaced=True), producers.pxdesign())
    )
    shared = {
        "schema_version",
        "native_format",
        "native_structure",
        "prepared_structure",
        "output_artifact_roles",
        "replacement",
        "residues",
        "binder_sequence_status",
        "sequence_is_placeholder",
        "raw_bytes_preserved",
    }
    own = {"native_metadata", "protected_motif_positions", "atoms_removed", "coordinates_modified"}
    assert set(pxdesign) == shared
    assert set(boltzgen) == shared | own
    roles = {"native_structure": "native_structure", "prepared_structure": "placeholder_structure"}
    assert pxdesign["output_artifact_roles"] == roles
    assert boltzgen["output_artifact_roles"] == roles | {
        "native_metadata": "boltzgen_native_metadata"
    }
    for document in (boltzgen, pxdesign):
        assert document["binder_sequence_status"] == "placeholder_not_designed_requires_ligandmpnn"
        assert document["sequence_is_placeholder"] is True
        assert document["raw_bytes_preserved"] is True
        assert set(document["native_structure"]) == {"sha256", "size"}
        assert set(document["prepared_structure"]) == {"sha256", "size"}


def test_a_placeholder_without_its_receipt_has_no_lineage(tmp_path, producers):
    result = producers.pxdesign()
    placeholder = select_artifact(result, role="backbone")
    record = ligandmpnn.read_conversion(
        prepare(tmp_path, placeholder, "pxdesign", chains_to_design=["A"])
    )
    without = ToolResult(
        result.member_id,
        result.tool,
        "complete",
        tuple(a for a in result.artifacts if a.role != "placeholder"),
        result.metadata,
    )
    with pytest.raises(ValueError, match="receipt"):
        structure_lineage(without, record)
    other = producers.rfd4()
    with pytest.raises(ValueError, match="another file"):
        structure_lineage(other, record)
    stale = dataclasses.replace(
        result,
        artifacts=tuple(
            Artifact(a.role, a.path, "0" * 64) if a.role == "backbone" else a
            for a in result.artifacts
        ),
    )
    with pytest.raises(ValueError, match="another file"):
        structure_lineage(stale, record)


def test_an_undeclared_structure_has_mode_unknown_and_no_raw_native_digest(tmp_path, producers):
    path = tmp_path / "supplied" / "mine.cif"
    path.parent.mkdir()
    shutil.copyfile(select_artifact(producers.rfd4(), role="backbone").path, path)
    result = ToolResult("m", "rfd4", "complete", (Artifact.from_path("mine", path),))
    selected = select_artifact(result, role="mine")
    assert origin_of(selected)["mode"] == "unknown"
    record = ligandmpnn.read_conversion(prepare(tmp_path, selected, "rfd4", chains_to_design=["A"]))
    assert record.flags == ("unknown_mode",)
    lineage = structure_lineage(result, record)
    assert lineage.mode == lineage.declared_mode == "unknown"
    assert lineage.raw_native_sha256 is None and lineage.placeholder_sha256 is None


def test_a_folded_structure_is_flagged_predicted_and_has_no_raw_native_digest(tmp_path, producers):
    path = tmp_path / "fold" / "model.cif"
    path.parent.mkdir()
    shutil.copyfile(select_artifact(producers.rfd4(), role="backbone").path, path)
    result = ToolResult("f", "boltz", "complete", (Artifact.from_path("structure", path),))
    selected = select_artifact(result, role="structure")
    origin = origin_of(selected, tool="boltz")
    assert origin["declared_mode"] == origin["mode"] == "folded"
    invocation = prepare(tmp_path, selected, "boltz", chains_to_design=["A"])
    record = ligandmpnn.read_conversion(invocation)
    assert record.source["mode"] == "folded"
    assert record.flags == ("predicted_backbone",)
    lineage = structure_lineage(result, record)
    assert lineage.mode == lineage.declared_mode == "folded"
    assert lineage.flags == ("predicted_backbone",)
    assert lineage.raw_native_sha256 is None and lineage.placeholder_sha256 is None
    assert [step.operation for step in lineage.steps] == ["convert_to_pdb"]
    # The consumer can refuse a predicted backbone for a step that needs a native one.
    with pytest.raises(ValueError, match="mode 'folded'"):
        require_modes(selected, ["raw_native", "placeholder"], step="LigandMPNN")
    with pytest.raises(ValueError, match="mode 'folded'"):
        backbone_input(selected, tool="boltz", modes=["raw_native"])
    spec = {**backbone_input(selected, tool="boltz"), "backbone_modes": ["raw_native"]}
    spec.update(seed=1, chains_to_design=["A"])
    spec["runtime"] = {
        "source_dir": str(tmp_path / "source"),
        "assets": {"checkpoint": {"path": "w"}},
    }
    with pytest.raises(ValueError, match="folded"):
        ligandmpnn.prepare(spec, tmp_path / "refused")


def test_an_unverified_selection_cannot_be_handed_over(producers):
    selected = select_artifact(producers.rfd4(), role="backbone", verify=False)
    with pytest.raises(ValueError, match="verification"):
        backbone_input(selected)
    sequence = select_artifact(
        ToolResult("m", "ligandmpnn", "complete", (_fasta(producers.root),)), role="sequences"
    )
    with pytest.raises(ValueError, match="not a structure"):
        origin_of(sequence)


def _fasta(root):
    path = Path(root) / "x.fa"
    path.write_text(">x\nA\n")
    return Artifact.from_path("sequences", path)


def test_lineage_is_json_compatible(tmp_path, producers):
    result = producers.pxdesign()
    record = ligandmpnn.read_conversion(
        prepare(
            tmp_path, select_artifact(result, role="backbone"), "pxdesign", chains_to_design=["A"]
        )
    )
    data = structure_lineage(result, record).to_dict()
    assert json.loads(json.dumps(data)) == data
    assert [s["operation"] for s in data["steps"]] == ["derive_placeholder", "convert_to_pdb"]


def test_a_validated_worker_preparation_converts_a_staged_cif(tmp_path, producers):
    from protrelay.execution.worker import prepare_member

    result = producers.rfd4()
    selected = select_artifact(result, role="backbone")
    spec = {
        "backbone": {"$artifact": "backbone"},
        "backbone_origin": {k: v for k, v in origin_of(selected, tool="rfd4").items()},
        "chains_to_design": ["A"],
        "fixed_residues": ["B-1"],
        "seed": 5,
    }
    weights = {"path": str(tmp_path / "weights"), "sha256": "0" * 64, "size": 0}
    binding = {
        "native": {"source_dir": str(tmp_path / "source")},
        "assets": {"checkpoint": weights},
    }
    invocation = prepare_member(
        tools.adapter("ligandmpnn"),
        spec,
        {"backbone": str(selected.path)},
        binding,
        tmp_path / "work",
        {"seed": 5},
        validated_tool="ligandmpnn",
    )
    record = ligandmpnn.read_conversion(invocation)
    assert record.source["sha256"] == selected.artifact.sha256
    assert argument(invocation, "--fixed_residues") == "B-1"
    # The invocation survives the JSON hand-off between prepare and collect.
    again = type(invocation)(**json.loads(json.dumps(dataclasses.asdict(invocation))))
    assert ligandmpnn.read_conversion(again).to_dict() == record.to_dict()

"""The placeholder guard rests on the files of a result, not on an editable metadata flag."""

import dataclasses

import pytest

from protrelay.contracts import ToolResult
from protrelay.pipeline import ParentOutcome, backbone_input, export_backbones, select_artifact
from protrelay.pipeline.handoff import origin_of, require_modes


def forged(result, flag=False, drop=()):
    artifacts = tuple(a for a in result.artifacts if a.role not in drop)
    return ToolResult(
        result.member_id,
        result.tool,
        result.state,
        artifacts,
        {**result.metadata, "sequence_is_placeholder": flag},
    )


def outcome(result, selected):
    inputs = {"prediction": "fold", "parent_backbone": selected.artifact.sha256}
    return ParentOutcome(result.member_id, "fold", "pass", {"x": 1.0}, "e-v1", {}, inputs)


def assert_refused_as_native(tmp_path, result):
    selected = select_artifact(result, role="backbone")
    assert selected.is_placeholder
    assert origin_of(selected, tool=result.tool)["mode"] == "placeholder"
    with pytest.raises(ValueError, match="needs a structure of mode"):
        backbone_input(selected, tool=result.tool, modes=["raw_native"])
    with pytest.raises(ValueError, match="needs a structure of mode"):
        require_modes(selected, ["raw_native"], step="LigandMPNN")
    with pytest.raises(ValueError, match="raw native"):
        export_backbones(
            [outcome(result, selected)],
            {result.member_id: result},
            tmp_path / "export",
            role="backbone",
        )
    assert not (tmp_path / "export").exists()


def test_a_pxdesign_placeholder_stays_a_placeholder_when_the_flag_is_edited(tmp_path, producers):
    honest = producers.pxdesign()
    assert honest.metadata["sequence_is_placeholder"] is True
    native = select_artifact(honest, role="native_structure")
    backbone = select_artifact(honest, role="backbone")
    assert native.artifact.sha256 != backbone.artifact.sha256  # xpb became GLY
    assert_refused_as_native(tmp_path, forged(honest))
    # also without the native file next to it: nothing proves the backbone native
    assert_refused_as_native(tmp_path, forged(honest, drop=("native_structure",)))


def test_a_boltzgen_placeholder_stays_a_placeholder_when_the_flag_is_edited(tmp_path, producers):
    honest = producers.boltzgen(replaced=True)
    assert honest.metadata["sequence_is_placeholder"] is True
    assert_refused_as_native(tmp_path, forged(honest))
    assert_refused_as_native(tmp_path, forged(honest, drop=("native_structure", "placeholder")))


def test_a_boltzgen_backbone_that_is_the_native_file_is_raw_native(tmp_path, producers):
    honest = producers.boltzgen(replaced=False)
    assert honest.metadata["sequence_is_placeholder"] is False
    selected = select_artifact(honest, role="backbone")
    native = select_artifact(honest, role="native_structure")
    assert selected.artifact.sha256 == native.artifact.sha256
    assert selected.mode == "placeholder" and not selected.is_placeholder
    assert origin_of(selected, tool="boltzgen") == {
        "role": "backbone",
        "tool": "boltzgen",
        "kind": "structure",
        "declared_mode": "placeholder",
        "mode": "raw_native",
        "sha256": selected.artifact.sha256,
    }
    assert backbone_input(selected, tool="boltzgen", modes=["raw_native"])["backbone_modes"] == [
        "raw_native"
    ]
    exported = export_backbones(
        [outcome(honest, selected)],
        {honest.member_id: honest},
        tmp_path / "export",
        role="backbone",
    )
    assert exported[honest.member_id].sha256 == selected.artifact.sha256


def test_contradicting_evidence_is_never_taken_for_raw_native(tmp_path, producers):
    honest = producers.boltzgen(replaced=False)
    # the flag says a residue was replaced although the file is the native one
    assert_refused_as_native(tmp_path / "a", forged(honest, flag=True))
    # the flag says nothing was replaced and no native file is there to compare with
    assert_refused_as_native(tmp_path / "b", forged(honest, drop=("native_structure",)))
    # no flag at all
    bare = dataclasses.replace(
        honest,
        metadata={k: v for k, v in honest.metadata.items() if k != "sequence_is_placeholder"},
    )
    assert_refused_as_native(tmp_path / "c", bare)

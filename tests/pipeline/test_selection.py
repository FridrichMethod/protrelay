from pathlib import Path

import pytest

from protrelay.contracts import Artifact, ToolResult
from protrelay.pipeline import (
    BACKBONE_ROLE,
    declared_roles,
    select_artifact,
    select_artifacts,
)


def artifact(tmp_path, role, text, name=None):
    path = tmp_path / (name or role.replace("/", "_"))
    path.write_text(text)
    return Artifact.from_path(role, path)


def boltzgen_result(tmp_path, *, placeholder):
    """BoltzGen output: with no placeholder needed, backbone IS the native file."""
    native = artifact(tmp_path, "native_structure", "native coordinates", "native.cif")
    if placeholder:
        prepared = artifact(tmp_path, "backbone", "placeholder coordinates", "backbone.cif")
        extra = (
            artifact(tmp_path, "placeholder", "{}", "placeholder.json"),
            artifact(tmp_path, "native_metadata", "npz", "native.npz"),
        )
    else:
        prepared = Artifact("backbone", native.path, native.sha256)
        extra = ()
    return ToolResult(
        "m",
        "boltzgen",
        "complete",
        (artifact(tmp_path, "protocol", "{}", "protocol.json"), native, *extra, prepared),
        {"seed": 1, "sequence_is_placeholder": placeholder},
    )


@pytest.mark.parametrize("placeholder", [False, True])
def test_both_roles_of_one_physical_file_are_selected_correctly(tmp_path, placeholder):
    result = boltzgen_result(tmp_path, placeholder=placeholder)
    native = select_artifact(result, role="native_structure")
    backbone = select_artifact(result, role="backbone")
    assert (native.role, backbone.role) == ("native_structure", "backbone")
    assert (native.kind, native.mode) == ("structure", "raw_native")
    assert (backbone.kind, backbone.mode) == ("structure", "placeholder")
    assert (native.artifact.sha256 == backbone.artifact.sha256) is (not placeholder)
    assert (native.path == backbone.path) is (not placeholder)
    # By declared purpose: the raw native structure and the sequence-ready backbone.
    assert select_artifact(result, kind="structure", mode="raw_native").role == "native_structure"
    assert select_artifact(result, kind="structure", mode="placeholder").role == "backbone"
    assert native.is_placeholder is False and backbone.is_placeholder is placeholder


def test_a_structure_mode_filter_never_returns_the_receipt_called_placeholder(tmp_path):
    result = boltzgen_result(tmp_path, placeholder=True)
    receipt = select_artifact(result, role="placeholder")
    assert (receipt.kind, receipt.mode) == ("document", "receipt")
    assert [s.role for s in select_artifacts(result, kind="structure")] == [
        "native_structure",
        "backbone",
    ]
    with pytest.raises(ValueError, match="found 2"):
        select_artifact(result, kind="structure")


def test_missing_duplicate_and_ambiguous_selections_raise(tmp_path):
    result = boltzgen_result(tmp_path, placeholder=True)
    with pytest.raises(ValueError, match="role 'features'.*found 0"):
        select_artifact(result, role="features")
    with pytest.raises(ValueError, match="kind sequence.*found 0"):
        select_artifact(result, kind="sequence")
    dup = ToolResult(
        "m", "boltzgen", "complete", (*result.artifacts, result.artifacts[1]), result.metadata
    )
    with pytest.raises(ValueError, match="found 2"):
        select_artifact(dup, role="native_structure")
    with pytest.raises(ValueError, match="found 2"):
        select_artifact(dup.artifacts, tool="boltzgen", role="native_structure")
    # The same role listed twice is refused even when only one of them is selected.
    other = artifact(tmp_path, "native_structure", "different", "other.cif")
    clash = ToolResult("m", "boltzgen", "complete", (*result.artifacts, other))
    with pytest.raises(ValueError, match="found 2"):
        select_artifact(clash, kind="structure", mode="raw_native")


def test_the_native_digest_is_the_one_digest_of_the_raw_native_structures(tmp_path):
    result = boltzgen_result(tmp_path, placeholder=False)
    backbone = select_artifact(result, role="backbone")
    assert backbone.native_sha256 == backbone.artifact.sha256
    assert backbone.is_placeholder is False
    # the same native file listed twice is still one digest
    twin = Artifact("native_structure", result.artifacts[1].path, result.artifacts[1].sha256)
    again = ToolResult("m", "boltzgen", "complete", (*result.artifacts, twin), result.metadata)
    assert select_artifact(again, role="backbone", verify=False).native_sha256 == (
        backbone.artifact.sha256
    )


@pytest.mark.parametrize("which", [0, 1])
def test_a_backbone_is_not_native_when_the_native_structures_disagree_or_are_missing(
    tmp_path, which
):
    result = boltzgen_result(tmp_path, placeholder=False)
    native, other = result.artifacts[1], artifact(tmp_path, "native_structure", "other", "o.cif")
    # two raw native structures with different digests: none of them is the native file, so
    # the flag and a matching digest cannot make the backbone native
    chosen = (native, other)[which]
    backbone = Artifact("backbone", chosen.path, chosen.sha256)
    clash = ToolResult(
        "m",
        "boltzgen",
        "complete",
        (native, other, backbone),
        {"sequence_is_placeholder": False},
    )
    selected = select_artifact(clash, role="backbone", verify=False)
    assert selected.placeholder_flag is False and selected.native_sha256 is None
    assert selected.is_placeholder is True
    # no raw native structure at all
    bare = ToolResult("m", "boltzgen", "complete", (backbone,), {"sequence_is_placeholder": False})
    selected = select_artifact(bare, role="backbone", verify=False)
    assert selected.native_sha256 is None and selected.is_placeholder is True


def test_changed_content_is_refused_unless_verification_is_off(tmp_path):
    result = boltzgen_result(tmp_path, placeholder=True)
    Path(select_artifact(result, role="backbone").artifact.path).write_text("tampered")
    with pytest.raises(ValueError, match="Content changed"):
        select_artifact(result, role="backbone")
    chosen = select_artifact(result, role="backbone", verify=False)
    assert chosen.path is None and chosen.role == "backbone"


def test_historical_names_resolve_only_in_their_stated_context(tmp_path):
    result = boltzgen_result(tmp_path, placeholder=True)
    got = select_artifact(result, role="placeholder_structure", alias_format="placeholder.json/1")
    assert got.role == "backbone"
    got = select_artifact(
        result, role="boltzgen_native_metadata", alias_format="placeholder.json/1"
    )
    assert got.role == "native_metadata"
    # Without the stated format the historical name is simply a missing role.
    with pytest.raises(ValueError, match="found 0"):
        select_artifact(result, role="placeholder_structure")
    for context in (
        {"alias_format": "placeholder.json/2"},
        {"alias_format": "placeholder.json/1", "alias_direction": "from_emitted"},
    ):
        with pytest.raises(ValueError, match="not an alias"):
            select_artifact(result, role="placeholder_structure", **context)
    with pytest.raises(ValueError, match="not an alias"):
        select_artifact(result, role="backbone", alias_format="placeholder.json/1")
    with pytest.raises(ValueError, match="alias direction"):
        select_artifacts(result, role="backbone", alias_direction="sideways")
    with pytest.raises(ValueError, match="names the historical role"):
        select_artifacts(result, alias_format="placeholder.json/1")
    # A tool that does not declare the alias cannot resolve it.
    protein = ToolResult("m", "opendde", "complete", ())
    with pytest.raises(ValueError, match="not an alias"):
        select_artifact(protein, role="placeholder_structure", alias_format="placeholder.json/1")


def test_external_roles_select_by_exact_name_without_a_declaration(tmp_path):
    mine = artifact(tmp_path, "site_report", "x")
    other = artifact(tmp_path, "site_other", "y")
    assert select_artifact([mine, other], role="site_report").artifact == mine
    # They also coexist with declared roles of a known tool.
    result = ToolResult("m", "esm3dg", "complete", (artifact(tmp_path, "score", "{}"), mine))
    assert select_artifact(result, role="site_report").output is None
    assert select_artifact(result, kind="score").role == "score"
    # Selecting by declared purpose needs a declaration.
    with pytest.raises(ValueError, match="known tool"):
        select_artifact([mine], kind="structure")
    with pytest.raises(ValueError, match="known tool"):
        select_artifact(ToolResult("m", "site-tool", "complete", (mine,)), mode="raw_native")
    assert select_artifact(ToolResult("m", "site-tool", "complete", (mine,)), role="site_report")


def test_any_iterable_of_artifacts_is_a_source(tmp_path):
    first = artifact(tmp_path, "site_report", "x")
    assert select_artifact(iter([first]), role="site_report").artifact == first
    assert select_artifact(iter([first]), role="site_report", verify=False).path is None


def test_draws_are_selected_by_their_dimension(tmp_path):
    files = tuple(
        artifact(tmp_path, f"draw_{i}_{role}", f"{i}{role}")
        for i in (0, 1)
        for role in ("structure", "confidence", "plddt", "pae")
    )
    result = ToolResult("m", "boltz", "complete", files)
    assert select_artifact(result, kind="structure", mode="folded", draw=1).role == (
        "draw_1_structure"
    )
    assert select_artifact(result, role="draw_0_pae").dimensions == {"draw": "0"}
    assert [s.role for s in select_artifacts(result, kind="confidence", draw=0)] == [
        "draw_0_confidence",
        "draw_0_plddt",
        "draw_0_pae",
    ]
    with pytest.raises(ValueError, match="found 2"):
        select_artifact(result, kind="structure")
    with pytest.raises(ValueError, match="draw=7.*found 0"):
        select_artifact(result, kind="structure", draw=7)
    single = ToolResult("m", "boltz", "complete", (artifact(tmp_path, "structure", "s"),))
    assert select_artifact(single, kind="structure", mode="folded").dimensions == {}
    with pytest.raises(ValueError, match="found 0"):
        select_artifact(single, kind="structure", draw=0)


def test_declared_roles_feed_a_checkpoint_role_list():
    assert declared_roles("boltz", kind="structure") == ["structure", "draw_{draw}_structure"]
    assert declared_roles("boltzgen", kind="structure", mode="raw_native") == ["native_structure"]
    with pytest.raises(ValueError, match="Unknown tool"):
        declared_roles("site-tool")


def test_the_backbone_role_is_the_one_design_adapters_declare():
    from protrelay import tools

    for label in ("rfd4", "bindcraft2", "boltzgen", "pxdesign"):
        role, _ = tools.declaration(label).output(BACKBONE_ROLE)
        assert role.kind == "structure"

from dataclasses import replace
from types import ModuleType

import pytest

from protrelay.contracts import Artifact, ToolResult
from protrelay.pipeline import ParentOutcome, export_backbones, read_staged_parents, select_artifact


def result(tmp_path, *, placeholder):
    native = tmp_path / "native.cif"
    native.write_text("native coordinates with UNK")
    files = [Artifact.from_path("native_structure", native)]
    if placeholder:
        prepared = tmp_path / "backbone-placeholder.cif"
        prepared.write_text("placeholder coordinates with ALA")
        files.append(Artifact.from_path("backbone", prepared))
    else:
        files.append(Artifact("backbone", str(native), files[0].sha256))
    return ToolResult(
        "p", "boltzgen", "complete", tuple(files), {"sequence_is_placeholder": placeholder}
    )


def passing(parent, backbone_digest=None):
    inputs = {"prediction": "fold"}
    if backbone_digest is not None:
        inputs["parent_backbone"] = backbone_digest
    return ParentOutcome(parent, "fold", "pass", {"x": 1.0}, "e-v1", {}, inputs)


def test_export_verifies_raw_coordinates_and_the_digest_recorded_by_the_score(tmp_path):
    made = result(tmp_path, placeholder=True)
    native = select_artifact(made, role="native_structure")
    placeholder = select_artifact(made, role="backbone")
    rows = [passing("p", native.artifact.sha256)]
    with pytest.raises(ValueError, match="raw native"):
        export_backbones(rows, {"p": made}, tmp_path / "bad", role="backbone")
    with pytest.raises(ValueError, match="does not match"):
        export_backbones([passing("p", placeholder.artifact.sha256)], {"p": made}, tmp_path / "bad")
    with pytest.raises(ValueError, match="digest"):
        export_backbones([passing("p")], {"p": made}, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()
    shipped = export_backbones(rows, {"p": made}, tmp_path / "good")
    assert shipped == read_staged_parents(tmp_path / "good")
    assert shipped["p"].role == "native_structure"
    assert shipped["p"].sha256 == native.artifact.sha256 != placeholder.artifact.sha256


def test_export_requires_the_complete_source_result_of_the_scored_parent(tmp_path):
    made = result(tmp_path, placeholder=True)
    native = select_artifact(made, role="native_structure").artifact
    rows = [passing("p", native.sha256)]
    for wrong in (native, replace(made, member_id="other"), replace(made, state="failed")):
        with pytest.raises(ValueError, match="source result"):
            export_backbones(rows, {"p": wrong}, tmp_path / "bad")
    with pytest.raises(ValueError, match="source result"):
        export_backbones(rows, {}, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_an_ensemble_topology_cannot_be_returned_as_a_design_backbone(tmp_path):
    made = result(tmp_path, placeholder=False)
    topology = replace(made.artifacts[0], role="1/topology.cif")
    ensemble = ToolResult("p", "bioemu2", "complete", (topology,))
    with pytest.raises(ValueError, match="backbone"):
        export_backbones([passing("p", topology.sha256)], {"p": ensemble}, tmp_path / "bad")


def test_an_unconverted_native_alias_can_be_selected_explicitly(tmp_path):
    made = result(tmp_path, placeholder=False)
    alias = select_artifact(made, role="backbone")
    exported = export_backbones(
        [passing("p", alias.artifact.sha256)], {"p": made}, tmp_path / "bundle", role="backbone"
    )
    assert exported["p"].role == "backbone"
    assert exported["p"].sha256 == alias.artifact.sha256


def test_disposition_and_nomination_are_owned_by_the_caller(tmp_path):
    made = result(tmp_path, placeholder=True)
    native = select_artifact(made, role="native_structure").artifact
    chosen = replace(passing("p", native.sha256), disposition="compare-as-control")
    assert (
        export_backbones([chosen], {"p": made}, tmp_path / "controls")["p"].sha256 == native.sha256
    )


def test_dir_and_star_import_list_exactly_the_declared_names():
    from protrelay import pipeline

    assert set(pipeline.__all__) <= set(dir(pipeline))
    assert len(pipeline.__all__) == len(set(pipeline.__all__))
    public = {
        name
        for name in dir(pipeline)
        if not name.startswith("_") and not isinstance(getattr(pipeline, name), ModuleType)
    }
    assert public == set(pipeline.__all__)
    namespace: dict = {}
    exec("from protrelay.pipeline import *", namespace)  # noqa: S102
    assert {k for k in namespace if k != "__builtins__"} == set(pipeline.__all__)
    assert all(getattr(pipeline, name) is namespace[name] for name in pipeline.__all__)

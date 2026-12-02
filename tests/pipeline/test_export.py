from pathlib import Path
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


def test_a_placeholder_is_not_a_native_backbone(tmp_path):
    made = result(tmp_path, placeholder=True)
    placeholder = select_artifact(made, role="backbone")
    native = select_artifact(made, kind="structure", mode="raw_native")
    assert placeholder.is_placeholder and not native.is_placeholder
    outcomes = [passing("p", native.artifact.sha256)]
    with pytest.raises(ValueError, match="Placeholder structure backbone"):
        export_backbones(outcomes, {"p": placeholder}, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()
    shipped = export_backbones(outcomes, {"p": native}, tmp_path / "good")
    assert shipped["p"].role == "native_structure"
    assert shipped["p"].sha256 == native.artifact.sha256 != placeholder.artifact.sha256
    assert read_staged_parents(tmp_path / "good")["p"].sha256 == native.artifact.sha256


def test_a_backbone_that_is_not_the_scored_parent_is_refused(tmp_path):
    made = result(tmp_path, placeholder=True)
    native = select_artifact(made, role="native_structure")
    placeholder = select_artifact(made, role="backbone")
    scored_placeholder = [passing("p", placeholder.artifact.sha256)]
    # Native coordinates were selected but the score was computed on the placeholder.
    with pytest.raises(ValueError, match="does not match scored parent"):
        export_backbones(scored_placeholder, {"p": native}, tmp_path / "a")
    # The old call shape compares the recorded digest in the same way.
    with pytest.raises(ValueError, match="does not match scored parent"):
        export_backbones(
            [passing("p", native.artifact.sha256)], {"p": placeholder.artifact}, tmp_path / "b"
        )
    # An explicit selection requires the score to record the digest of its parent.
    with pytest.raises(ValueError, match="does not record the digest"):
        export_backbones([passing("p")], {"p": native}, tmp_path / "c")


def test_unconverted_boltzgen_output_exports_under_either_role(tmp_path):
    made = result(tmp_path, placeholder=False)
    both = {
        "n": select_artifact(made, role="native_structure"),
        "b": select_artifact(made, role="backbone"),
    }
    assert both["n"].artifact.sha256 == both["b"].artifact.sha256
    assert not both["b"].is_placeholder
    outcomes = [passing(p, both[p].artifact.sha256) for p in both]
    shipped = export_backbones(outcomes, both, tmp_path / "out")
    assert {p: a.role for p, a in shipped.items()} == {"n": "native_structure", "b": "backbone"}
    assert len({a.sha256 for a in shipped.values()}) == 1


def test_only_raw_structures_can_be_selected_for_export(tmp_path):
    made = result(tmp_path, placeholder=True)
    receipt = tmp_path / "placeholder.json"
    receipt.write_text("{}")
    folded = tmp_path / "fold.cif"
    folded.write_text("predicted")
    cases = {
        "receipt": select_artifact(
            ToolResult(
                "p",
                "boltzgen",
                "complete",
                (Artifact.from_path("placeholder", receipt),),
            ),
            role="placeholder",
        ),
        "folded": select_artifact(
            ToolResult("p", "boltz", "complete", (Artifact.from_path("structure", folded),)),
            kind="structure",
            mode="folded",
        ),
        "external": select_artifact([Artifact.from_path("site_role", folded)], role="site_role"),
    }
    for name, entry in cases.items():
        with pytest.raises(ValueError, match="Expected a raw native structure"):
            export_backbones([passing("p", entry.artifact.sha256)], {"p": entry}, tmp_path / name)
    assert made.state == "complete"


def test_the_old_call_shape_still_requires_the_backbone_role(tmp_path):
    made = result(tmp_path, placeholder=True)
    native = next(a for a in made.artifacts if a.role == "native_structure")
    with pytest.raises(ValueError, match="Expected native backbone artifact"):
        export_backbones([passing("p")], {"p": native}, tmp_path / "x")
    # An Artifact carries no mode: the old shape cannot tell a placeholder from a native file,
    # so only an explicit selection (above) guards that.
    backbone = next(a for a in made.artifacts if a.role == "backbone")
    shipped = export_backbones([passing("p")], {"p": backbone}, tmp_path / "y")
    assert Path(shipped["p"].path).read_text() == "placeholder coordinates with ALA"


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

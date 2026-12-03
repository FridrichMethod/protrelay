import json
import math
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from protrelay.contracts import Artifact, Component, Molecule, ToolResult
from protrelay.pipeline import (
    ParentOutcome,
    export_backbones,
    prediction_id,
    read_scores,
    read_staged_parents,
    stage_parents,
    write_scores,
)


def test_one_fold_two_parent_poses_and_compact_return(tmp_path):
    generation = tmp_path / "generation"
    generation.mkdir()
    folding = tmp_path / "folding"
    folding.mkdir()
    workstation = tmp_path / "workstation"
    workstation.mkdir()
    # Coordinates are exact integers in a shared target frame for this transport fixture.
    parents, backbones = {}, {}
    for parent, distance in [("near", 1), ("far", 12)]:
        pose = generation / f"{parent}.json"
        pose.write_text(json.dumps({"target": [0, 0, 0], "binder": [1, 0, distance]}))
        parents[parent] = Artifact.from_path("design_structure", pose)
        backbone = generation / f"{parent}.pdb"
        backbone.write_text(f"ATOM      1  CA  ALA B   1       1.000   0.000{distance:8.3f}\n")
        backbones[parent] = Artifact.from_path("backbone", backbone)
    staged = generation / "shipment"
    stage_parents(parents, staged)
    shutil.copytree(staged, folding / "parents")
    received = read_staged_parents(folding / "parents")
    assert {name: obj.sha256 for name, obj in received.items()} == {
        name: obj.sha256 for name, obj in parents.items()
    }
    raw = folding / "pae.json"
    raw.write_text("[[0,1],[1,0]]")
    predicted = folding / "prediction.json"
    predicted.write_text('{"binder":[1,0,0]}')
    pose = json.loads(predicted.read_text())["binder"]
    error = json.loads(raw.read_text())[0][1]
    fold = prediction_id(
        Molecule(
            (Component("A", "protein", "AG", "target"), Component("B", "protein", "A", "binder"))
        ),
        {"model": "fixture", "seed": 5, "dtype": "fp32"},
    )
    outcomes = []
    for parent, geometry in received.items():
        binder = json.loads(geometry.verify().read_text())["binder"]
        displacement = math.dist(pose, binder)
        outcomes.append(
            ParentOutcome(
                parent,
                fold,
                "pass" if displacement <= 2 else "negative",
                {"pose_angstrom": displacement, "pair_error_angstrom": error},
                "fixture-v1",
                {"pose_max_angstrom": 2},
                {
                    "parent_pose": geometry.sha256,
                    "parent_backbone": backbones[parent].sha256,
                    "prediction": Artifact.from_path("structure", predicted).sha256,
                    "confidence": Artifact.from_path("pae", raw).sha256,
                },
            )
        )
    for disposition in ("failed", "missing", "rejected"):
        outcomes.append(
            ParentOutcome(
                disposition,
                fold,
                disposition,
                {"pose_angstrom": None},
                "fixture-v1",
                {"pose_max_angstrom": 2},
                {"prediction": fold},
            )
        )
    manifest = write_scores(reversed(outcomes), folding / "scores.json")
    assert manifest == write_scores(outcomes + outcomes[:1], folding / "scores.json")
    transported = shutil.copyfile(manifest.verify(), workstation / "scores.json")
    loaded = read_scores(Artifact(manifest.role, str(transported), manifest.sha256))
    received_scores = {row.parent_id: row for row in loaded}
    assert {p: received_scores[p].disposition for p in parents} == {
        "near": "pass",
        "far": "negative",
    }
    assert {row.disposition for row in loaded} == {
        "pass",
        "negative",
        "failed",
        "missing",
        "rejected",
    }
    assert received_scores["near"].prediction_id == received_scores["far"].prediction_id
    assert received_scores["far"].measurements["pose_angstrom"] == 12.0
    assert "parent_pose" in received_scores["near"].inputs
    assert "[[0,1],[1,0]]" not in transported.read_text()
    chosen = [row for row in loaded if row.disposition == "pass"]
    sources = {p: ToolResult(p, "rfd4", "complete", (a,)) for p, a in backbones.items()}
    returned = export_backbones(chosen, sources, workstation / "backbones")
    assert list(returned) == ["near"]
    assert returned["near"].verify().read_bytes() == backbones["near"].verify().read_bytes()
    assert {p.name for p in workstation.iterdir()} == {"backbones", "scores.json"}
    assert {p.name for p in (workstation / "backbones").iterdir()} == {
        "manifest.json",
        Path(returned["near"].path).name,
    }
    assert raw.is_file()
    assert (
        received_scores["near"].score_id
        != replace(received_scores["near"], parameters={"pose_max_angstrom": 3}).score_id
    )
    with pytest.raises(ValueError, match="Conflicting outcome"):
        write_scores(
            outcomes + [replace(outcomes[0], disposition="missing")], tmp_path / "other.json"
        )
    with pytest.raises(ValueError, match="does not match"):
        export_backbones(
            chosen,
            {"near": replace(sources["near"], artifacts=(backbones["far"],))},
            tmp_path / "wrong",
        )


def test_partial_staging_and_tamper_detection(tmp_path):
    source = tmp_path / "geometry.cif"
    source.write_text("present")
    asset = Artifact.from_path("backbone", source)
    absent = replace(asset, path=str(tmp_path / "absent.cif"))
    dest = tmp_path / "stage"
    with pytest.raises(FileNotFoundError):
        stage_parents({"a": asset, "b": absent}, dest)
    assert not dest.exists()
    assets = stage_parents({"a": asset}, dest)
    assert stage_parents({"a": asset}, dest) == assets
    Path(assets["a"].path).write_text("damaged")
    with pytest.raises(ValueError, match="Content changed"):
        read_staged_parents(dest)


def test_observed_evidence_survives_transport_and_conflicting_returns_are_rejected(tmp_path):
    outcome = ParentOutcome(
        "parent",
        "prediction",
        "pass",
        {"fraction": 0.85},
        "fixture-v1",
        {"threshold": 0.8},
        {"pose": "a" * 64},
        {"contacted_residues": [3, 7]},
    )
    conflict = replace(outcome, evidence={"contacted_residues": [3, 8]})
    assert outcome.score_id == conflict.score_id
    assert read_scores(write_scores([outcome], tmp_path / "scores.json")) == [outcome]
    with pytest.raises(ValueError, match="Conflicting outcome"):
        write_scores([outcome, conflict], tmp_path / "inconsistent.json")

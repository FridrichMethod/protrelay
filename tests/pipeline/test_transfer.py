import io
import json
from pathlib import Path

import pytest

from protrelay.contracts import Artifact, WireError
from protrelay.pipeline import (
    ParentOutcome,
    read_scores,
    read_staged_parents,
    stage_parents,
    write_scores,
)


def outcome(parent="p1"):
    return ParentOutcome(
        parent,
        "fold-1",
        "pass",
        {"rmsd": 1.5, "missing": None},
        "evaluator-v1",
        {"cutoff": 3.0},
        {"prediction": "a" * 64},
    )


def count_opens(monkeypatch, path):
    """Record every open of ``path`` made through the io module that pathlib uses."""
    opened = []
    original = io.open

    def counting(file, *args, **kwargs):
        if str(file) == str(path):
            opened.append(file)
        return original(file, *args, **kwargs)

    monkeypatch.setattr(io, "open", counting)
    return opened


def test_a_score_receipt_is_parsed_from_the_bytes_that_were_verified(tmp_path, monkeypatch):
    artifact = write_scores([outcome()], tmp_path / "scores.json")
    opened = count_opens(monkeypatch, artifact.path)
    assert read_scores(artifact) == [outcome()]
    assert len(opened) == 1
    # A receipt that changed since it was verified is refused, and a bare path is not verified.
    Path(artifact.path).write_text(json.dumps({"schema_version": 2, "kind": "score_batch", "outcomes": []}) + "\n")
    with pytest.raises(ValueError, match="Content changed for scores"):
        read_scores(artifact)
    assert read_scores(Path(artifact.path)) == []


def source(tmp_path, name="m.cif", data=b"data_m\n", role="model"):
    path = tmp_path / name
    path.write_bytes(data)
    return Artifact.from_path(role, path)


def test_an_existing_staged_bundle_must_match_byte_for_byte_and_hold_no_other_file(tmp_path):
    artifact = source(tmp_path)
    destination = tmp_path / "bundle"
    first = stage_parents({"p": artifact}, destination)
    # Delivering the same bundle again is a no-op.
    assert stage_parents({"p": artifact}, destination) == first
    # The same destination for another member set is another bundle and is refused.
    other = source(tmp_path, "n.cif", b"data_n\n")
    with pytest.raises(ValueError, match="another bundle"):
        stage_parents({"p": artifact, "q": other}, destination)
    # An extra file in the bundle makes it something the writer did not publish.
    (destination / "extra.txt").write_text("not part of the bundle")
    with pytest.raises(ValueError, match="Unexpected files in staged bundle"):
        stage_parents({"p": artifact}, destination)
    (destination / "extra.txt").unlink()
    assert stage_parents({"p": artifact}, destination) == first


def test_a_staged_member_that_changed_is_refused(tmp_path):
    artifact = source(tmp_path)
    destination = tmp_path / "bundle"
    staged = stage_parents({"p": artifact}, destination)
    member = Path(staged["p"].path)
    member.chmod(0o644)
    member.write_bytes(b"data_other\n")
    with pytest.raises(ValueError, match="Content changed"):
        read_staged_parents(destination)
    # The source of a bundle must still match its digest when it is staged.
    Path(artifact.path).write_bytes(b"data_changed\n")
    with pytest.raises(ValueError, match="Content changed"):
        stage_parents({"p": artifact}, tmp_path / "again")
    assert not (tmp_path / "again").exists()


@pytest.mark.parametrize("parent", ["", None, 3])
def test_a_blank_staged_parent_identity_is_refused(tmp_path, parent):
    with pytest.raises(ValueError, match="Invalid parent identity"):
        stage_parents({"valid": source(tmp_path), parent: source(tmp_path)}, tmp_path / "bundle")
    assert not (tmp_path / "bundle").exists()


def test_staging_requires_an_artifact_wire_role_before_publication(tmp_path):
    malformed = source(tmp_path, role=None)
    with pytest.raises(WireError, match=r"members\.p\.role"):
        stage_parents({"p": malformed}, tmp_path / "bundle")
    assert not (tmp_path / "bundle").exists()

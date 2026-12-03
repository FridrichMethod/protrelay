import json
from dataclasses import asdict

import pytest

from protrelay.contracts import Artifact
from protrelay.execution.checkpoints import OBJECTS, checkpoint_return, object_locator
from protrelay.pipeline import read_checkpoint


def envelope(tmp_path, members=("m",)):
    rows = []
    for member in members:
        path = tmp_path / f"{member}.cif"
        path.write_text(f"data_{member}\n")
        rows.append(
            {
                "member_id": member,
                "tool": "boltz",
                "state": "complete",
                "metadata": {},
                "artifacts": [asdict(Artifact.from_path("structure", path))],
            }
        )
    return {
        "schema_version": 2,
        "kind": "worker_result",
        "shard_id": "s",
        "attempt": "a",
        "task_id": "t",
        "protocol_id": "p",
        "results": rows,
    }


def score(tmp_path, name="m"):
    path = tmp_path / f"{name}.scores.json"
    path.write_text('{"schema_version": 1, "outcomes": []}\n')
    return Artifact.from_path("scores", path)


def publish(tmp_path, made, destination="out", **config):
    target = tmp_path / destination
    config = {"directory": str(target), "roles": ["structure", "scores"], **config}
    return target, checkpoint_return(made, config)


def test_the_checksums_list_every_object_and_return_json(tmp_path):
    destination, _ = publish(tmp_path, envelope(tmp_path))
    listed = dict(
        reversed(line.split("  ", 1))
        for line in (destination / "SHA256SUMS").read_text().splitlines()
    )
    (stored,) = (destination / OBJECTS).iterdir()
    assert set(listed) == {"return.json", object_locator(stored.name)}
    assert listed[object_locator(stored.name)] == stored.name
    assert read_checkpoint(destination)[1][0].member_id == "m"


def test_a_required_site_score_that_is_missing_turns_the_member_into_a_failure(tmp_path):
    made = envelope(tmp_path, ("a", "b"))
    destination, _ = publish(tmp_path, made, requires_score=True)
    rows = {r.member_id: r for r in read_checkpoint(destination)[1]}
    assert rows["a"].state == rows["b"].state == "failed"
    assert rows["a"].metadata["return_error"] == "Site score unavailable"
    # A member with its derived score stays complete, and the others still fail.
    derived = {"a": [score(tmp_path)]}
    with_score = tmp_path / "scored"
    checkpoint_return(
        made,
        {"directory": str(with_score), "roles": ["structure", "scores"], "requires_score": True},
        derived=derived,
    )
    rows = {r.member_id: r for r in read_checkpoint(with_score)[1]}
    assert rows["a"].state == "complete" and [x.role for x in rows["a"].artifacts] == [
        "structure",
        "scores",
    ]
    assert rows["b"].state == "failed" and "return_error" in rows["b"].metadata
    # Without the requirement a member is complete without a score and keeps its state.
    optional = tmp_path / "optional"
    checkpoint_return(made, {"directory": str(optional), "roles": ["structure"]})
    assert {r.state for r in read_checkpoint(optional)[1]} == {"complete"}


def test_a_derived_score_must_belong_to_a_returned_member(tmp_path):
    made = envelope(tmp_path)
    with pytest.raises(ValueError, match="unexpected worker member"):
        checkpoint_return(
            made,
            {"directory": str(tmp_path / "out"), "roles": ["structure"]},
            derived={"ghost": [score(tmp_path, "ghost")]},
        )
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("digest", ["", "abc", "A" * 64, "g" * 64, "a" * 63, "a" * 65])
def test_a_malformed_artifact_digest_is_refused_before_any_file_is_stored(tmp_path, digest):
    made = envelope(tmp_path)
    made["results"][0]["artifacts"][0]["sha256"] = digest
    with pytest.raises(ValueError, match="Malformed return artifact identity"):
        publish(tmp_path, made)
    assert not (tmp_path / "out").exists()
    assert not any((tmp_path / ".out-checkpoints" / OBJECTS).iterdir())


def test_an_existing_directory_is_never_replaced_but_a_link_is(tmp_path):
    (tmp_path / "taken").mkdir()
    with pytest.raises(FileExistsError):
        publish(tmp_path, envelope(tmp_path), "taken")
    (tmp_path / "file").write_text("x")
    with pytest.raises(FileExistsError):
        publish(tmp_path, envelope(tmp_path), "file")
    destination, _ = publish(tmp_path, envelope(tmp_path), "link")
    first = (destination / "return.json").read_bytes()
    assert destination.is_symlink()
    changed = envelope(tmp_path)
    changed["results"][0]["metadata"] = {"k": 1}
    publish(tmp_path, changed, "link")
    assert destination.is_symlink() and (destination / "return.json").read_bytes() != first
    assert json.loads((destination / "return.json").read_text())["results"][0]["metadata"]["k"] == 1


def test_a_relative_directory_and_a_missing_role_list_are_refused(tmp_path):
    made = envelope(tmp_path)
    with pytest.raises(ValueError, match="absolute export directory"):
        checkpoint_return(made, {"directory": "relative", "roles": ["structure"]})
    with pytest.raises(ValueError, match="absolute export directory"):
        checkpoint_return(made, {"directory": str(tmp_path / "x"), "roles": "structure"})

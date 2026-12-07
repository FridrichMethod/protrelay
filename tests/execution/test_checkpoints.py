import gzip
import json
from dataclasses import asdict
from pathlib import Path

import pytest

from protrelay.contracts import Artifact, file_digest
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
    assert set(listed) == {"return.json", f"{OBJECTS}/{stored.name}"}
    assert stored.name == listed[f"{OBJECTS}/{stored.name}"] + ".cif"
    assert listed[f"{OBJECTS}/{stored.name}"] == file_digest(stored)
    assert read_checkpoint(destination)[1][0].member_id == "m"


def test_checkpoint_objects_keep_their_native_suffix(tmp_path):
    digest = "0" * 64
    assert object_locator(digest, "/run/model.cif") == f"{OBJECTS}/{digest}.cif"
    assert object_locator(digest, Path("seed.1/model.cif.gz")) == f"{OBJECTS}/{digest}.cif.gz"
    assert object_locator(digest, "draw.0.json") == f"{OBJECTS}/{digest}.json"
    assert object_locator(digest, "model.gz") == f"{OBJECTS}/{digest}.gz"
    assert object_locator(digest, "native") == f"{OBJECTS}/{digest}"
    native = tmp_path / "native"
    native.mkdir()
    contents = {
        "structure.cif": b"data_x\n",
        "alias.pdb": b"data_x\n",
        "packed.cif.gz": gzip.compress(b"data_x\n"),
        "bare": b"x\n",
    }
    artifacts = []
    for name, data in contents.items():
        (native / name).write_bytes(data)
        artifacts.append(asdict(Artifact.from_path(name.partition(".")[0], native / name)))
    made = envelope(tmp_path)
    made["results"][0]["artifacts"] = artifacts
    roles = [a["role"] for a in artifacts]
    destination, _ = publish(tmp_path, made, roles=roles)
    document = json.loads((destination / "return.json").read_text())
    paths = [a["path"] for a in document["results"][0]["artifacts"]]
    assert paths == [object_locator(a["sha256"], a["path"]) for a in artifacts]
    assert [Path(p).name.removeprefix(a["sha256"]) for p, a in zip(paths, artifacts)] == [
        ".cif",
        ".pdb",
        ".cif.gz",
        "",
    ]
    # The same bytes under two suffixes are two names in the bundle and one depot object.
    assert sorted(p.name for p in (destination / OBJECTS).iterdir()) == sorted(
        Path(p).name for p in paths
    )
    depot = tmp_path / ".out-checkpoints" / OBJECTS
    assert sorted(p.name for p in depot.iterdir()) == sorted({a["sha256"] for a in artifacts})
    listed = dict(
        reversed(line.split("  ", 1))
        for line in (destination / "SHA256SUMS").read_text().splitlines()
    )
    assert listed.keys() - {"return.json"} == set(paths)
    assert all(listed[p] == a["sha256"] for p, a in zip(paths, artifacts))
    _, (result,) = read_checkpoint(destination)
    assert [(a.role, a.path, a.sha256) for a in result.artifacts] == [
        (a["role"], str(destination / p), a["sha256"]) for p, a in zip(paths, artifacts)
    ]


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

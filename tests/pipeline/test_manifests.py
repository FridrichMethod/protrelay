import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import pytest

from protrelay.contracts import Artifact, ToolResult, WireError
from protrelay.pipeline import ResultStore, read_worker_results


def test_atomic_ingest_retries_and_parent_merge(tmp_path):
    store = ResultStore(tmp_path / "returns.sqlite")
    path = tmp_path / "prediction.cif"
    path.write_bytes(b"fixture")
    native = Artifact.from_path("structure", path)
    protocol = {"tool": "example", "seed": 3, "dtype": "fp32"}
    failed = ToolResult("fold-1", "example", "failed", metadata={"reason": "interrupted"})
    complete = ToolResult("fold-1", "example", "complete", (native,))
    context = {"protocol": protocol, "sequence_id": "sequence-1", "prediction_id": "fold-1"}
    key = store.ingest(failed, attempt_id="a", **context)
    with ThreadPoolExecutor(2) as pool:
        ids = list(
            pool.map(
                lambda parent: ResultStore(store.path).ingest(
                    complete, parent_ids=[parent], attempt_id="b", **context
                ),
                ["second", "first"],
            )
        )
    assert ids == [key, key]
    for _ in range(2):
        store.ingest(failed, attempt_id="a", **context)
    row = store.manifest(key)
    assert row["state"] == "complete"
    assert row["parent_ids"] == ["first", "second"]
    assert row["artifacts"] == [asdict(native)]
    assert [(s["attempt_id"], s["state"]) for s in row["attempts"]] == [
        ("a", "failed"),
        ("b", "complete"),
    ]

    renamed = path.rename(tmp_path / "renamed.cif")
    moved = ToolResult("fold-1", "example", "complete", (Artifact.from_path("structure", renamed),))
    assert store.ingest(moved, attempt_id="b", **context) == key
    assert Path(store.manifest(key)["artifacts"][0]["path"]) == renamed
    path.write_bytes(b"different")
    with pytest.raises(ValueError, match="Conflicting terminal"):
        store.ingest(
            ToolResult("fold-1", "example", "complete", (Artifact.from_path("structure", path),)),
            attempt_id="c",
            **context,
        )
    assert len(store.manifest(key)["attempts"]) == 2


def test_imports_relocated_worker_file_by_digest(tmp_path):
    payload = tmp_path / "fold.cif"
    payload.write_bytes(b"fixture")
    native = Artifact.from_path("structure", payload)
    result = ToolResult("draw3", "mock", "complete", (native,))
    remote = asdict(result)
    remote["artifacts"][0]["path"] = "/cluster/only"
    receipt = tmp_path / "results.json"
    receipt.write_text(
        json.dumps(
            {
                "kind": "worker_result",
                "schema_version": 2,
                "shard_id": "b",
                "protocol_id": "fp32",
                "task_id": "3",
                "attempt": "submit1",
                "results": [remote],
            }
        )
    )
    provenance, members = read_worker_results(receipt, relocated={native.sha256: payload})
    assert provenance["shard_id"] == "b"
    assert members == [result]
    payload.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="Content changed"):
        read_worker_results(receipt, relocated={native.sha256: payload})


def collected(tmp_path, count=2):
    paths = []
    for index in range(count):
        path = tmp_path / f"out{index}.cif"
        path.write_bytes(b"fixture %d" % index)
        paths.append(path)
    artifacts = tuple(Artifact.from_path(f"role{i}", p) for i, p in enumerate(paths))
    return paths, ToolResult("fold-1", "example", "complete", artifacts)


def rows(store):
    return {
        table: sqlite3.connect(store.path).execute(f"SELECT count(*) FROM {table}").fetchone()[0]
        for table in ("result", "attempt", "parent")
    }


def test_a_member_is_published_only_after_every_declared_output_verifies(tmp_path):
    store = ResultStore(tmp_path / "returns.sqlite")
    paths, result = collected(tmp_path)
    context = {"protocol": {"seed": 1}, "attempt_id": "a", "parent_ids": ["p"]}
    # The first output is intact and the second changed after collection: nothing is stored.
    paths[1].write_bytes(b"changed after collection")
    with pytest.raises(ValueError, match="Content changed for role1"):
        store.ingest(result, **context)
    assert rows(store) == {"result": 0, "attempt": 0, "parent": 0}
    paths[1].write_bytes(b"fixture 1")
    paths[1].rename(tmp_path / "moved.cif")
    with pytest.raises(FileNotFoundError):
        store.ingest(result, **context)
    assert rows(store) == {"result": 0, "attempt": 0, "parent": 0}
    (tmp_path / "moved.cif").rename(paths[1])
    key = store.ingest(result, **context)
    assert rows(store) == {"result": 1, "attempt": 1, "parent": 1}
    assert store.manifest(key)["artifacts"] == [asdict(a) for a in result.artifacts]
    # A later failed attempt with a changed output does not touch the stored member either.
    paths[0].write_bytes(b"changed again")
    with pytest.raises(ValueError, match="Content changed for role0"):
        store.ingest(result, **{**context, "attempt_id": "b", "parent_ids": ["q"]})
    assert rows(store) == {"result": 1, "attempt": 1, "parent": 1}


@pytest.mark.parametrize("parent", ["", None, 7, b"p"])
def test_a_blank_or_malformed_parent_identity_publishes_nothing(tmp_path, parent):
    store = ResultStore(tmp_path / "returns.sqlite")
    _, result = collected(tmp_path)
    with pytest.raises(ValueError, match="Invalid parent identity"):
        store.ingest(result, protocol={"seed": 1}, attempt_id="a", parent_ids=["ok", parent])
    assert rows(store) == {"result": 0, "attempt": 0, "parent": 0}


def test_a_worker_return_that_is_not_text_is_a_wire_error(tmp_path):
    receipt = tmp_path / "results.json"
    receipt.write_bytes(b'{"schema_version": 1, "shard_id": "\xff"}')
    with pytest.raises(WireError, match="undecodable bytes"):
        read_worker_results(receipt)

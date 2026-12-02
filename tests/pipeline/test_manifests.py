import json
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
                "schema_version": 1,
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


def test_a_worker_return_that_is_not_text_is_a_wire_error(tmp_path):
    receipt = tmp_path / "results.json"
    receipt.write_bytes(b'{"schema_version": 1, "shard_id": "\xff"}')
    with pytest.raises(WireError, match="undecodable bytes"):
        read_worker_results(receipt)

"""A fresh worker return retains its scientific identity through checkpoint and ingest."""

import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from protrelay.contracts import Artifact
from protrelay.execution import run_worker, task_identity
from protrelay.pipeline import ResultStore, read_checkpoint, read_worker_results


def test_current_attempt_replay_conflict_and_corrupted_checkpoint(tmp_path):
    source = tmp_path / "input.a3m"
    source.write_bytes(b">query\nAGT\n")
    checkpoint = tmp_path / "checkpoint"
    protocol = {"mode": "unpaired"}
    shard = {
        "kind": "shard",
        "schema_version": 2,
        "shard_id": "align",
        "attempt": "first",
        "tool": "colabfold",
        "binding": {"kind": "executable", "entrypoint": sys.executable},
        "protocol": protocol,
        "members": [
            {
                "member_id": "m",
                "spec": {
                    "mode": "unpaired",
                    "chains": [{"id": "A", "sequence": "AGT", "a3m": {"$artifact": "msa"}}],
                },
            }
        ],
        "inputs": [
            {"path": str(source), "role": "msa", "sha256": Artifact.from_path("msa", source).sha256}
        ],
        "output_dir": str(tmp_path / "worker"),
        "return_checkpoint": {"directory": str(checkpoint), "roles": ["a3m_A"]},
        "timeout": 20,
    }
    manifest = tmp_path / "job.json"
    manifest.write_text(json.dumps(shard))
    first = run_worker(manifest)
    assert first == run_worker(manifest)
    assert first["kind"] == "worker_result" and first["schema_version"] == 2
    worker, (original,) = read_worker_results(tmp_path / "worker" / "first" / "results.json")
    transported, (result,) = read_checkpoint(checkpoint)
    assert worker == transported and worker["task_id"] == task_identity(shard)
    assert original.state == result.state == "complete"
    (file,) = result.artifacts
    assert file.role == "a3m_A"
    assert [(a.role, a.sha256) for a in original.artifacts if a.role == file.role] == [
        (file.role, file.sha256)
    ]
    assert Path(file.path).read_bytes() == source.read_bytes()
    store = ResultStore(tmp_path / "results.sqlite")
    arguments = {"protocol": protocol, "attempt_id": worker["attempt"], "parent_ids": ["seed"]}
    key = store.ingest(result, **arguments)
    assert store.ingest(result, **arguments) == key
    row = store.manifest(key)
    assert row["kind"] == "result_manifest" and row["schema_version"] == 2
    assert len(row["attempts"]) == 1 and row["parent_ids"] == ["seed"]

    with pytest.raises(ValueError, match="Conflicting"):
        store.ingest(replace(result, state="rejected"), **arguments)
    assert store.manifest(key) == row

    Path(file.path).write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="checksum|digest|changed"):
        read_checkpoint(checkpoint)

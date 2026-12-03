"""Exercise canonical envelopes through the worker, recovery, checkpoint and coordinator."""

import json
import sys
from dataclasses import asdict

import pytest

from protrelay.contracts import ToolResult, WireError, identity, wire
from protrelay.execution import Coordinator, Resource, partial_return, run_worker, task_identity
from protrelay.execution.worker import write_json
from protrelay.pipeline import read_worker_results
from .test_worker import cpu_shard


def test_worker_and_recovery_use_one_envelope_and_reject_missing_artifacts(tmp_path):
    shard = cpu_shard(tmp_path) | {
        "attempt": "a",
        "binding": {"kind": "executable", "entrypoint": sys.executable},
    }
    shard["members"][0]["spec"]["mode"] = "invalid"
    path = tmp_path / "shard.json"
    write_json(path, shard)
    observed = run_worker(path)
    persisted = wire.loads((tmp_path / "a/results.json").read_bytes(), "worker_result")
    assert json.loads(json.dumps(observed)) == persisted
    assert partial_return(tmp_path / "a") == persisted
    assert json.loads(json.dumps(run_worker(path))) == persisted
    _, (result,) = read_worker_results(tmp_path / "a/results.json")
    assert result.state == "failed" and persisted["results"][0]["artifacts"] == []
    row = persisted["results"][0]
    del row["artifacts"]
    write_json(tmp_path / "a/members/a.json", row)
    for read in (lambda: run_worker(path), lambda: partial_return(tmp_path / "a")):
        with pytest.raises(WireError) as exc:
            read()
        assert exc.value.field == "artifacts"


def test_result_validation_precedes_admission_and_preserves_attempt_owner(tmp_path):
    ledger = Coordinator(tmp_path / "campaign.sqlite")
    document = cpu_shard(tmp_path)
    ledger.register(document)
    ledger.register(document)
    binding = {"kind": "executable", "entrypoint": sys.executable}
    protocol_id = identity(document["protocol"])
    resource = Resource("local", {"colabfold": binding}, frozenset([protocol_id]), 1, 3)
    (attempt,) = ledger.reserve([resource])
    body = {
        "attempt": attempt.token,
        "shard_id": "msa",
        "protocol_id": protocol_id,
        "task_id": task_identity(document),
        "results": [asdict(ToolResult("a", "colabfold", "complete"))],
    }
    envelope = wire.tag(body, "worker_result")
    for broken in (body, envelope | {"schema_version": 1}, envelope | {"kind": "shard"}):
        with pytest.raises(WireError):
            ledger.accept_return(attempt.token, broken)
        assert ledger.results("msa") == []
    ledger.accept_return(attempt.token, envelope)
    ledger.accept_return(attempt.token, envelope)
    assert ledger.results("msa")[0]["member_id"] == "a"

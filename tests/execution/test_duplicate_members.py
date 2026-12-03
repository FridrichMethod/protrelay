"""A duplicate member in raw wire bytes is refused wherever those bytes are read.

``json.loads`` keeps the last of two equal members, so a receipt that holds ``"state": "failed"``
and then ``"state": "complete"`` reads as a completion. The shared strict loader refuses it. These
tests put such bytes where a backend, the worker or the ledger reads them and check what the
Coordinator then owns: the document is refused and nothing is accepted.
"""

import hashlib
import json
import socket
import sqlite3
import sys
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

import pytest

from protrelay.contracts import Observation, ToolResult, WireError, identity, wire
from protrelay.execution import Coordinator, Resource, partial_return, run_worker
from protrelay.execution.local import LocalBackend
from protrelay.execution.worker import write_json
from protrelay.integrations.sherlock_kit import (
    KitIdentity,
    ReturnLocation,
    SiteProfile,
    SlurmBackend,
    Submission,
)
from protrelay.pipeline import read_checkpoint, read_worker_results

SITE = "here"
PROTOCOL = {"dtype": "fp32"}


def shard_document(out):
    return {
        "schema_version": 2,
        "kind": "shard",
        "shard_id": "q",
        "tool": "colabfold",
        "protocol": PROTOCOL,
        "members": [{"member_id": "m", "spec": {}}],
        "output_dir": str(out),
        "requirements": {"size": 1, "stageable_sites": [SITE]},
    }


def resource():
    binding = {"colabfold": {"kind": "executable", "entrypoint": "fake"}}
    return Resource(SITE, binding, frozenset({identity(PROTOCOL)}), 1, 1)


def envelope(a):
    row = {
        "member_id": "m",
        "tool": "colabfold",
        "state": "complete",
        "artifacts": [],
        "metadata": {},
    }
    head = {"shard_id": a.shard_id, "attempt": a.token, "task_id": a.task_id}
    return {
        "schema_version": 2,
        "kind": "worker_result",
        **head,
        "protocol_id": identity(PROTOCOL),
        "results": [row],
    }


def duplicated(document, where):
    """The JSON text of ``document`` with one member written twice, the later one winning."""
    text = json.dumps(document)
    swaps = {
        "state": ('"state": "complete"', '"state": "failed", "state": "complete"'),
        "same": ('"state": "complete"', '"state": "complete", "state": "complete"'),
        "envelope": ('"attempt": ', '"attempt": "other", "attempt": '),
        "metadata": ('"metadata": {}', '"metadata": {"k": 1, "k": 2}'),
    }
    old, new = swaps[where]
    assert old in text
    return text.replace(old, new, 1)


CASES = ["state", "same", "envelope", "metadata"]


class Local:
    """The return a LocalBackend reads is ``results.json`` in the attempt's output directory."""

    name = "local"

    def __init__(self, tmp_path):
        self.out = tmp_path / "out"
        self.backend = LocalBackend(tmp_path / "launches")

    def collectors(self, ledger):
        return self.backend, {}

    def deliver(self, a, text):
        path = self.out / a.token / "results.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


class Kit:
    """The return a Kit backend reads is ``return.json`` that a pull places beside its objects."""

    name = "kit"

    def __init__(self, tmp_path):
        self.out = tmp_path / "out"
        self.payloads = {}
        profile = SiteProfile(SITE, tmp_path, "partition", False, False, tmp_path / "b")
        self.profile = profile
        self.identity = KitIdentity("shk", "0.13.0", "git abc", "sherlock-kit 0.13.0 (git abc)")
        job = Submission(tmp_path / "worker.sh", 30, 4, "8G")
        self.backend = SlurmBackend(
            self, lambda _: job, ReturnLocation("/remote", tmp_path / "pulled")
        )

    def collectors(self, ledger):
        return _Terminal(), {SITE: self.backend.collect}

    def deliver(self, a, text):
        self.payloads[a.token] = text.encode()

    def pull(self, remote, local):
        token = Path(remote).parts[-2]
        local.mkdir(parents=True)
        body = self.payloads[token]
        (local / "return.json").write_bytes(body)
        return {"files": {"return.json": hashlib.sha256(body).hexdigest()}}


class _Terminal:
    """A status source that reports every attempt finished, as the scheduler would."""

    def submit(self, assignment):
        return Observation("running")

    def status(self, assignment):
        return Observation("terminal", restartable=False)


@pytest.fixture(params=[Local, Kit], ids=["local", "kit"])
def world(request, tmp_path):
    return request.param(tmp_path)


def finished(tmp_path, world):
    """A ledger whose one attempt is terminal and waits for its return."""
    ledger = Coordinator(tmp_path / "ledger.db")
    ledger.register(shard_document(tmp_path / "out"))
    (a,) = ledger.reserve([resource()])
    ledger.observe(a.token, Observation("terminal", restartable=False))
    backend, collectors = world.collectors(ledger)
    return ledger, a, {SITE: backend}, collectors


def advance(ledger, backends, collectors):
    _, errors = ledger.advance([], backends, collectors=collectors or None)
    return errors


def test_a_genuine_return_is_collected_and_accepted(tmp_path, world):
    ledger, a, backends, collectors = finished(tmp_path, world)
    world.deliver(a, json.dumps(envelope(a)))
    assert advance(ledger, backends, collectors) == {}
    population = ledger.population("q")
    assert [r["state"] for r in population["accepted"]] == ["complete"]
    assert population["outstanding"] == [] and not ledger.attempt(a.token).active


@pytest.mark.parametrize("where", CASES)
def test_a_return_with_a_duplicate_member_is_refused_and_the_ledger_is_unchanged(
    tmp_path, world, where
):
    ledger, a, backends, collectors = finished(tmp_path, world)
    world.deliver(a, duplicated(envelope(a), where))
    errors = advance(ledger, backends, collectors)
    assert list(errors) == [a.token]
    assert "duplicate member" in errors[a.token]
    assert ledger.results("q") == []
    assert ledger.population("q") == {"total": 1, "accepted": [], "outstanding": ["m"]}
    assert ledger.attempt(a.token).active


def test_the_public_reader_and_both_backends_refuse_the_same_bytes(tmp_path):
    path = tmp_path / "results.json"
    a = Coordinator(tmp_path / "x.db")
    a.register(shard_document(tmp_path / "out"))
    (assignment,) = a.reserve([resource()])
    path.write_text(duplicated(envelope(assignment), "state"))
    with pytest.raises(WireError, match="field state: duplicate member"):
        read_worker_results(path)
    local = Local(tmp_path)
    local.deliver(assignment, path.read_text())
    with pytest.raises(WireError, match="field state: duplicate member"):
        local.backend.collect(assignment)


# -- the worker's own restart and snapshot paths --------------------------------------------------


def worker_request(tmp):
    return {
        "schema_version": 2,
        "kind": "shard",
        "shard_id": "msa",
        "tool": "colabfold",
        "protocol": {"mode": "query-only"},
        "members": [
            {
                "member_id": "a",
                "spec": {"mode": "query-only", "chains": [{"id": "E", "sequence": "AGT"}]},
            }
        ],
        "requirements": {"size": 3, "stageable_sites": ["local"]},
        "output_dir": str(tmp),
        "timeout": 60,
        "attempt": "w1",
        "binding": {"kind": "executable", "entrypoint": sys.executable},
    }


def finished_worker(tmp_path):
    manifest = tmp_path / "shard.json"
    write_json(manifest, worker_request(tmp_path))
    first = run_worker(manifest)
    assert [r["state"] for r in first["results"]] == ["complete"]
    return manifest, tmp_path / "w1"


def rewrite(path, old, new):
    text = path.read_text()
    assert old in text, path
    path.write_text(text.replace(old, new, 1))


def test_a_member_receipt_with_a_duplicate_state_is_not_resumed_as_a_completion(tmp_path):
    manifest, attempt = finished_worker(tmp_path)
    receipt = attempt / "members" / "a.json"
    rewrite(receipt, '"state": "complete"', '"state": "failed", "state": "complete"')
    with pytest.raises(WireError, match="field state: duplicate member") as raised:
        run_worker(manifest)
    assert raised.value.kind == "tool_result"
    with pytest.raises(WireError, match="field state: duplicate member"):
        partial_return(attempt)


def test_a_receipt_that_reads_failed_after_complete_is_not_resumed_as_a_failure_either(tmp_path):
    manifest, attempt = finished_worker(tmp_path)
    rewrite(
        attempt / "members" / "a.json",
        '"state": "complete"',
        '"state": "complete", "state": "failed"',
    )
    with pytest.raises(WireError, match="duplicate member"):
        run_worker(manifest)


def test_a_frozen_request_with_a_duplicate_member_is_refused_at_restart_and_snapshot(tmp_path):
    manifest, attempt = finished_worker(tmp_path)
    frozen = attempt / "request.json"
    # The later `timeout` equals the shard's, so only the duplicate marks the file as changed.
    rewrite(frozen, '"timeout": 60', '"timeout": 99, "timeout": 60')
    with pytest.raises(WireError, match="field timeout: duplicate member") as raised:
        run_worker(manifest)
    assert raised.value.kind == "shard"
    with pytest.raises(WireError, match="field timeout: duplicate member"):
        partial_return(attempt)


def test_a_prepared_record_with_a_duplicate_member_is_not_recovered(tmp_path):
    manifest, attempt = finished_worker(tmp_path)
    (attempt / "members" / "a.json").unlink()
    (attempt / "results.json").unlink()
    prepared = attempt / "prepared" / "a.json"
    document = json.loads(prepared.read_text())
    # Same member twice with the same value: the receipt is not one a writer produced.
    prepared.write_text(json.dumps(document).replace('"tool"', '"tool": "colabfold", "tool"', 1))
    with pytest.raises(WireError, match="field tool: duplicate member"):
        partial_return(attempt)
    with pytest.raises(WireError, match="field tool: duplicate member"):
        run_worker(manifest)
    # The untouched record recovers the member.
    prepared.write_text(json.dumps(document))
    assert [r["state"] for r in partial_return(attempt)["results"]] == ["complete"]


def test_a_checkpoint_return_with_a_duplicate_member_is_refused(tmp_path):
    shard = worker_request(tmp_path) | {
        "return_checkpoint": {"directory": str(tmp_path / "ck"), "roles": ["a3m_E"]}
    }
    manifest = tmp_path / "shard.json"
    write_json(manifest, shard)
    run_worker(manifest)
    bundle = (tmp_path / "ck").resolve()
    assert read_checkpoint(bundle)[1][0].state == "complete"
    rewrite(bundle / "return.json", '"state": "complete"', '"state": "failed", "state": "complete"')
    lines = []
    for line in (bundle / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        if name == "return.json":
            digest = hashlib.sha256((bundle / "return.json").read_bytes()).hexdigest()
        lines.append(f"{digest}  {name}")
    (bundle / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    with pytest.raises(WireError, match="field state: duplicate member"):
        read_checkpoint(bundle)


# -- the launcher's own receipts and the ledger ----------------------------------------------------


def launched(tmp_path):
    """A LocalBackend with the launch receipt and lifecycle a worker leaves behind."""
    ledger = Coordinator(tmp_path / "ledger.db")
    ledger.register(shard_document(tmp_path / "out"))
    (a,) = ledger.reserve([resource()])
    backend = LocalBackend(tmp_path / "launches")
    directory = tmp_path / "launches" / a.token
    directory.mkdir(parents=True)
    receipt = {"state": "submitted", "host": socket.gethostname(), "pid": 1}
    (directory / "submission.json").write_text(json.dumps(receipt))
    return backend, a, directory


def test_a_launch_receipt_with_a_duplicate_member_is_not_read(tmp_path):
    backend, a, directory = launched(tmp_path)
    (directory / "submission.json").write_text(
        (directory / "submission.json")
        .read_text()
        .replace(
            '"state": "submitted"', '"state": "not_submitted", "error": "x", "state": "submitted"'
        )
    )
    with pytest.raises(WireError, match="field state: duplicate member"):
        backend.status(a)


def test_a_worker_lifecycle_with_a_duplicate_state_does_not_release_the_attempt(tmp_path):
    backend, a, directory = launched(tmp_path)
    worker = {"attempt": a.token, "state": "running"}
    (directory / "worker.json").write_text(
        json.dumps(worker).replace('"state": "running"', '"state": "running", "state": "terminal"')
    )
    with pytest.raises(WireError, match="field state: duplicate member"):
        backend.status(a)
    # A coordinator that asks turns the refusal into "unknown", which keeps the owner.
    ledger = Coordinator(tmp_path / "ledger.db")
    ledger.reconcile({SITE: backend})
    assert ledger.attempt(a.token).active and ledger.attempt(a.token).state != "terminal"


def ledger_with_a_return(tmp_path):
    ledger = Coordinator(tmp_path / "ledger.db")
    ledger.register(shard_document(tmp_path / "out"))
    (a,) = ledger.reserve([resource()])
    ledger.observe(a.token, Observation("terminal", restartable=False))
    ledger.accept_return(a.token, envelope(a), reconciled=True)
    return ledger


@pytest.mark.parametrize("column,table", [("record", "returns"), ("spec", "shards")])
def test_the_ledger_refuses_a_stored_document_with_a_duplicate_member(tmp_path, column, table):
    ledger = ledger_with_a_return(tmp_path)
    assert ledger.population("q")["accepted"][0]["state"] == "complete"
    with closing(sqlite3.connect(ledger.database)) as db, db:
        (text,) = db.execute(f"SELECT {column} FROM {table}").fetchone()
        key = '"tool": "colabfold"'
        assert key in text
        db.execute(
            f"UPDATE {table} SET {column}=?", (text.replace(key, '"tool": "bar", ' + key, 1),)
        )
    with pytest.raises(WireError, match="field tool: duplicate member"):
        ledger.population("q")


def test_a_tool_result_row_is_read_strictly_where_it_is_used_alone():
    row = ToolResult("m", "colabfold", "complete")
    text = json.dumps(asdict(row))
    assert wire.loads(text, "tool_result")["state"] == "complete"
    with pytest.raises(WireError, match="field state: duplicate member"):
        wire.loads(
            text.replace('"state": "complete"', '"state": "failed", "state": "complete"'),
            "tool_result",
        )

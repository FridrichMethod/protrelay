"""LocalBackend refusals that keep one worker per attempt token and ground every collection."""

import json
import os
import socket
import subprocess
import sys
import time

import pytest

from protrelay.contracts import Assignment
from protrelay.execution.local import LocalBackend, process_identity


def assignment(tmp_path, token="tok1"):
    shard = {
        "shard_id": "S",
        "tool": "rfd4",
        "protocol": {"dtype": "bf16"},
        "output_dir": str(tmp_path / "out"),
    }
    return Assignment(token, "local", "S", "T", shard, ("m1", "m2"))


def quiet_worker(tmp_path):
    """An executable that exits at once, built on the interpreter so no PATH lookup is needed."""
    shebang = f"#!{sys.executable}\n"
    if len(shebang) > 120 or " " in shebang.strip():
        pytest.skip("the interpreter path cannot serve as a script interpreter")
    script = tmp_path / "quiet-worker"
    script.write_text(shebang + "raise SystemExit(0)\n")
    script.chmod(0o755)
    return str(script)


def launch_count(monkeypatch):
    launched = []
    real = subprocess.Popen

    def counting(*args, **kwargs):
        launched.append(args[0])
        return real(*args, **kwargs)

    monkeypatch.setattr("protrelay.execution.local.subprocess.Popen", counting)
    return launched


def test_a_token_launches_one_worker_even_after_that_worker_finished(tmp_path, monkeypatch):
    launched = launch_count(monkeypatch)
    a = assignment(tmp_path)
    quiet = quiet_worker(tmp_path)
    backend = LocalBackend(tmp_path / "state", executable=quiet)
    assert backend.submit(a).state == "running"
    backend.children[a.token].wait()
    assert len(launched) == 1
    # The same instance, and a coordinator restarted on the same state directory.
    backend.submit(a)
    LocalBackend(tmp_path / "state", executable=quiet).submit(a)
    assert len(launched) == 1
    receipt = json.loads((tmp_path / "state" / a.token / "submission.json").read_text())
    assert receipt["state"] == "submitted"


def test_collect_needs_terminal_evidence_or_the_workers_own_files(tmp_path):
    a = assignment(tmp_path)
    backend = LocalBackend(tmp_path / "state")
    with pytest.raises(ValueError, match="lacks terminal evidence"):
        backend.collect(a)
    directory = tmp_path / "state" / a.token
    directory.mkdir(parents=True)
    host = socket.gethostname()
    (directory / "submission.json").write_text(json.dumps({"state": "submitted", "host": host}))
    (directory / "lock").touch()
    # A launched worker that has not published its lifecycle has not ended.
    worker = {"attempt": a.token, "state": "running", **process_identity(os.getpid())}
    (directory / "worker.json").write_text(json.dumps(worker))
    with pytest.raises(ValueError, match="lacks terminal evidence"):
        backend.collect(a)
    (directory / "worker.json").write_text(
        json.dumps(worker | {"state": "terminal", "error": "boom"})
    )
    returned = backend.collect(a)
    assert [(r["member_id"], r["state"]) for r in returned["results"]] == [
        ("m1", "failed"),
        ("m2", "failed"),
    ]
    assert {r["metadata"]["error"] for r in returned["results"]} == {"boom"}


def test_a_lifecycle_of_another_attempt_is_refused(tmp_path):
    a = assignment(tmp_path)
    directory = tmp_path / "state" / a.token
    directory.mkdir(parents=True)
    (directory / "submission.json").write_text(
        json.dumps({"state": "submitted", "host": socket.gethostname(), "pid": os.getpid()})
    )
    worker = {"attempt": "someone-else", "state": "terminal", **process_identity(os.getpid())}
    (directory / "worker.json").write_text(json.dumps(worker))
    backend = LocalBackend(tmp_path / "state")
    with pytest.raises(ValueError, match="different local attempt"):
        backend.status(a)
    (directory / "worker.json").write_text(json.dumps(worker | {"attempt": a.token}))
    assert backend.status(a).state == "terminal"


def test_a_receipt_of_another_host_is_unknown_not_a_second_launch(tmp_path, monkeypatch):
    launched = launch_count(monkeypatch)
    a = assignment(tmp_path)
    directory = tmp_path / "state" / a.token
    directory.mkdir(parents=True)
    (directory / "submission.json").write_text(
        json.dumps({"state": "submitted", "host": "another-host-" + str(time.time())})
    )
    backend = LocalBackend(tmp_path / "state", executable=quiet_worker(tmp_path))
    assert backend.status(a).state == "unknown"
    assert backend.submit(a).state == "unknown"
    assert launched == []

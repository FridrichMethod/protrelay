"""Launch the installed worker directly on the coordinator host."""

from __future__ import annotations

import fcntl
import math
import socket
import subprocess
import time
from pathlib import Path
from typing import Literal

from protrelay.contracts.attempts import Assignment, Observation
from ..worker import partial_return, write_json
from protrelay.contracts import identity, wire


LaunchState = Literal["intent", "submitted", "not_submitted"]
"""States of ``submission.json``, the launch receipt this backend writes."""

WorkerState = Literal["running", "terminal"]
"""States of ``worker.json``, the lifecycle the installed worker writes."""


def launch_worker(shard: Path, *, timeout: float, executable: str = "protrelay"):
    """Synchronously execute a finite standalone shard."""
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Worker timeout must be finite and positive")
    return subprocess.run(
        [executable, "worker", str(Path(shard).resolve())], timeout=timeout, check=True
    )


def process_identity(pid):
    observed = {"pid": pid, "host": socket.gethostname()}
    proc = Path("/proc")
    try:
        observed["boot"] = (proc / "sys/kernel/random/boot_id").read_text().strip()
        fields = (proc / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
        observed["start_ticks"] = fields[19]
    except (FileNotFoundError, PermissionError):
        pass
    return observed


class LocalBackend:
    """Persist intent and launch the worker directly in its own process group.

    Implements ``protrelay.execution.backends.ExecutionBackend`` and provides ``collect``.
    """

    def __init__(self, state: Path, executable: str = "protrelay"):
        self.state = Path(state).resolve()
        self.executable = executable
        self.children = {}

    def submit(self, assignment: Assignment):
        directory = self.state / assignment.token
        directory.mkdir(parents=True, exist_ok=True)
        receipt = directory / "submission.json"
        with (directory / "lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return self.status(assignment)
            if receipt.exists():
                return self.status(assignment)
            manifest = directory / "shard.json"
            write_json(
                manifest, assignment.worker_document() | {"local_lifecycle": True}
            )
            host = socket.gethostname()
            write_json(receipt, {"state": "intent", "host": host})
            with (
                (directory / "stdout").open("wb") as stdout,
                (directory / "stderr").open("wb") as stderr,
            ):
                try:
                    child = subprocess.Popen(
                        [self.executable, "worker", str(manifest)],
                        stdin=subprocess.DEVNULL,
                        stdout=stdout,
                        stderr=stderr,
                        start_new_session=True,
                        pass_fds=(lock.fileno(),),
                    )
                except OSError as exc:
                    write_json(
                        receipt,
                        {"state": "not_submitted", "host": host, "error": str(exc)},
                    )
                    return Observation(
                        "not_submitted",
                        restartable=False,
                        provenance={"error": str(exc)},
                    )
            self.children[assignment.token] = child
            write_json(
                receipt,
                {
                    "state": "submitted",
                    "host": host,
                    **process_identity(child.pid),
                    "started": time.time(),
                },
            )
            return Observation("running", str(child.pid), check_after=1)

    def status(self, assignment: Assignment):
        receipt = self.state / assignment.token / "submission.json"
        if not receipt.is_file():
            return Observation("unknown", check_after=1)
        saved = wire.parse(receipt.read_text(), "launch receipt")
        if saved["host"] != socket.gethostname():
            return Observation("unknown", check_after=5)
        if saved["state"] == "not_submitted":
            return Observation(
                "not_submitted", restartable=False, provenance={"error": saved["error"]}
            )
        pid = saved.get("pid")
        child = self.children.get(assignment.token)
        if child is not None and child.poll() is not None:
            self.children.pop(assignment.token, None)
        lifecycle = receipt.with_name("worker.json")
        worker = (
            wire.parse(lifecycle.read_text(), "worker lifecycle") if lifecycle.is_file() else {}
        )
        if worker and worker.get("attempt") != assignment.token:
            raise ValueError("Worker lifecycle identifies a different local attempt")
        pid = worker.get("pid", pid)
        job = str(pid) if pid else None
        if worker.get("state") == "terminal":
            return Observation(
                "terminal", job, restartable=False, provenance={"local_worker": worker}
            )
        if worker:
            observed = process_identity(pid)
            if observed.get("boot") and observed["boot"] != worker.get("boot"):
                # Reboot destroys the worker and any independent descendants on this host.
                return Observation(
                    "terminal",
                    job,
                    restartable=False,
                    provenance={"local_worker": worker},
                )
            if observed.get("start_ticks") != worker.get("start_ticks"):
                # A killed native worker may have surviving children in a separate process group.
                return Observation("unknown", job, check_after=5)
        if not worker:
            # An inherited lock spans fork/exec until the worker publishes its lifecycle.
            with receipt.with_name("lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return Observation("pending", job, check_after=1)
            if not lifecycle.exists():
                # No caller holds the launch lock and no process entered native work.
                return Observation(
                    "terminal",
                    job,
                    restartable=False,
                    provenance={"error": "Worker exited before startup"},
                )
        return Observation("running", job, check_after=1)

    def collect(self, assignment: Assignment):
        directory = Path(assignment.shard["output_dir"]) / assignment.token
        completed = directory / "results.json"
        if completed.exists():
            return wire.loads(
                completed.read_text(), "worker_result", refusal="Unknown result manifest schema"
            )
        if (directory / "request.json").is_file():
            return partial_return(directory)
        detail = self.status(assignment)
        if detail.state != "terminal" or detail.restartable:
            raise ValueError("Local attempt lacks terminal evidence")
        error = detail.provenance.get("error") or detail.provenance.get(
            "local_worker", {}
        ).get("error")
        return {
            "schema_version": 1,
            "attempt": assignment.token,
            "shard_id": assignment.shard_id,
            "task_id": assignment.task_id,
            "protocol_id": identity(assignment.shard["protocol"]),
            "results": [
                {
                    "member_id": m,
                    "tool": assignment.shard["tool"],
                    "state": "failed",
                    "artifacts": [],
                    "metadata": {"error": error or "No worker return"},
                }
                for m in assignment.admit
            ],
        }

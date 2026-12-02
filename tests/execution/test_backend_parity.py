"""Local and Kit backends give a Coordinator the same ownership effects.

Each scenario is an outcome in the external world (lost submission, refused submission, live
job, finished job, broken collector). A driver per backend arranges that outcome with the real
backend class: ``LocalBackend`` over a state directory and ``SlurmBackend`` over a scripted
Kit client. The parametrized tests then compare who owns the attempt, whether the shard is
requeued and which returns are refused.
"""

import json
import os
import signal
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path

import pytest

from protrelay.contracts import ToolResult, identity
from protrelay.execution import Coordinator, Resource
from protrelay.execution.local import LocalBackend, process_identity
from protrelay.integrations.sherlock_kit import (
    KitIdentity,
    KitRefusal,
    ReturnLocation,
    SiteProfile,
    SlurmBackend,
    Submission,
)

SITE = "here"
MEMBERS = ("m1", "m2", "m3")


def shard(name="S", *, output_dir, max_attempts=2):
    return {
        "schema_version": 1,
        "shard_id": name,
        "tool": "rfd4",
        "protocol": {"dtype": "bf16"},
        "requirements": {"stageable_sites": [SITE], "size": 3},
        "members": [{"member_id": m, "spec": {}} for m in MEMBERS],
        "unit_spec": {
            "members": [{"member_id": m, "requested_seed": i} for i, m in enumerate(MEMBERS)],
            "seed": 1,
            "batch_size": 2,
        },
        "max_attempts": max_attempts,
        "output_dir": str(output_dir),
    }


def resource(slots=3):
    return Resource(
        SITE,
        {"rfd4": {"kind": "executable", "entrypoint": "rfd4"}},
        frozenset([identity({"dtype": "bf16"})]),
        slots,
        10,
    )


def envelope(a, members, state="rejected"):
    rows = [asdict(ToolResult(m, "rfd4", state)) for m in members]
    return {
        "schema_version": 1,
        "attempt": a.token,
        "shard_id": a.shard_id,
        "task_id": a.task_id,
        "protocol_id": identity(a.shard["protocol"]),
        "results": rows,
    }


# ---- drivers: one per backend, each arranging outcomes in the external world ----


class LocalWorld:
    """A state directory the real LocalBackend reads. The worker is stood in for by files."""

    name = "local"

    def __init__(self, tmp_path):
        self.state = tmp_path / "launches"
        self.out = tmp_path / "out"
        # The launched "worker" idles so that its process identity is real and killable.
        self.executable = tmp_path / "worker-stub"
        self.executable.write_text("#!/bin/sh\nexec sleep 30\n")
        self.executable.chmod(0o755)
        self.submit_fails = False
        self.created = []

    def backend(self):
        # A new instance each call stands for a coordinator restart on the same state directory.
        backend = LocalBackend(
            self.state, "/nonexistent/protrelay" if self.submit_fails else str(self.executable)
        )
        self.created.append(backend)
        return backend

    def make_shard(self, name="S", **kwargs):
        return shard(name, output_dir=self.out, **kwargs)

    def refuse_submissions(self):
        self.submit_fails = True

    def accept_submissions(self):
        self.submit_fails = False

    def _pid(self, a):
        return json.loads((self.state / a.token / "submission.json").read_text())["pid"]

    def start(self, a):
        """The worker started: publish the lifecycle the real worker writes."""
        pid = self._pid(a)
        worker = {"attempt": a.token, "state": "running"} | process_identity(pid)
        (self.state / a.token / "worker.json").write_text(json.dumps(worker))

    def _stop(self, a):
        try:
            os.kill(self._pid(a), signal.SIGKILL)
        except ProcessLookupError:
            pass
        for backend in self.created:
            child = backend.children.get(a.token)
            if child is not None:
                child.wait()

    def finish(self, a, members):
        worker = json.loads((self.state / a.token / "worker.json").read_text())
        self._stop(a)
        (self.state / a.token / "worker.json").write_text(
            json.dumps(worker | {"state": "terminal"})
        )
        directory = self.out / a.token
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "results.json").write_text(json.dumps(envelope(a, members)))

    def break_collector(self, a):
        directory = self.out / a.token
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "results.json").write_text("{not json")

    def repair_collector(self, a, members):
        (self.out / a.token / "results.json").write_text(json.dumps(envelope(a, members)))

    def settle(self, backend):
        pass

    def close(self):
        for receipt in self.state.glob("*/submission.json"):
            pid = json.loads(receipt.read_text()).get("pid")
            if isinstance(pid, int) and pid > 1:
                try:
                    os.kill(pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
        for backend in self.created:
            for child in backend.children.values():
                child.wait()


class FakeKit:
    """A scripted sherlock-kit client with the wire shapes SlurmBackend reads."""

    def __init__(self, tmp_path):
        self.profile = SiteProfile(SITE, tmp_path, "partition", False, False, tmp_path / "b")
        self.identity = KitIdentity("shk", "0.13.0", "git abc", "sherlock-kit 0.13.0 (git abc)")
        self.jobs = {}
        self.submit_refused = False
        self.pull_error = None
        self.payloads = {}

    def check_dependencies(self, job):
        pass

    def _request(self, task, job, *, dry_run):
        if self.submit_refused:
            return 1, {"schema_version": 1, "ok": False, "error": "invalid"}
        self.jobs[task] = {"id": str(100 + len(self.jobs)), "state": "live", "running": 0}
        reply = {"schema_version": 1, "ok": True, "action": "submitted"}
        return 0, reply | {"job_id": self.jobs[task]["id"]}

    def _call(self, command, *argv):
        assert command == "status"
        tokens = [argv[i + 1] for i, word in enumerate(argv) if word == "--task"]
        names, queue = [], []
        for token in tokens:
            job = self.jobs.get(token)
            row = {
                "name": f"shk.{token}",
                "task": token,
                "campaign": "protrelay",
                "history": [],
                "state": "new",
                "current": None,
            }
            if job:
                live = job["state"] == "live"
                row["state"] = job["state"]
                row["current"] = {
                    "job_id": job["id"],
                    "anomalies": [],
                    "cost": {"final": not live},
                    "tasks": {
                        "count": 1,
                        "missing": 0,
                        "pending": int(live and not job["running"]),
                        "running": int(live and bool(job["running"])),
                        "completed": int(job["state"] == "done"),
                        "failed": 0,
                    },
                }
                if live:
                    queue.append({"name": row["name"], "comment": token})
            names.append(row)
        return 0, {
            "schema_version": 1,
            "ok": True,
            "site": SITE,
            "executor": "ssh",
            "truncated": False,
            "details": {"queue": queue, "jobs": [], "complete": True},
            "names": names,
        }

    def pull(self, remote, local):
        token = Path(remote).parts[-2]
        if self.pull_error:
            raise KitRefusal(3, {"ok": False, "error": self.pull_error})
        local.mkdir(parents=True)
        body = json.dumps(self.payloads[token]).encode()
        (local / "return.json").write_bytes(body)
        import hashlib

        return {"files": {"return.json": hashlib.sha256(body).hexdigest()}}


class KitWorld:
    name = "kit"

    def __init__(self, tmp_path):
        self.tmp = tmp_path
        self.client = FakeKit(tmp_path)
        self.out = tmp_path / "out"

    def backend(self):
        job = Submission(self.tmp / "worker.sh", 30, 4, "8G")
        returns = ReturnLocation("/remote", self.tmp / "pulled")
        return SlurmBackend(self.client, lambda _: job, returns)

    def make_shard(self, name="S", **kwargs):
        return shard(name, output_dir=self.out, **kwargs)

    def refuse_submissions(self):
        self.client.submit_refused = True

    def accept_submissions(self):
        self.client.submit_refused = False

    def start(self, a):
        self.client.jobs[a.token]["running"] = 1

    def finish(self, a, members):
        self.client.jobs[a.token]["state"] = "done"
        self.client.payloads[a.token] = envelope(a, members)

    def break_collector(self, a):
        self.client.pull_error = "manifest_unavailable_transfer"

    def repair_collector(self, a, members):
        self.client.pull_error = None
        self.client.payloads[a.token] = envelope(a, members)

    def settle(self, backend):
        pass

    def close(self):
        pass


@pytest.fixture(params=[LocalWorld, KitWorld], ids=["local", "kit"])
def world(request, tmp_path):
    instance = request.param(tmp_path)
    yield instance
    instance.close()


@pytest.fixture
def clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr("protrelay.execution.coordinator.time.time", lambda: now[0])

    def advance(seconds=61):
        now[0] += seconds

    return advance


def start_ledger(tmp_path, world, **kwargs):
    ledger = Coordinator(tmp_path / "ledger.db")
    ledger.register(world.make_shard(**kwargs))
    return ledger


# ---- the ownership effects of the five outcomes ----


@dataclass(frozen=True)
class Effects:
    owned: bool
    requeued: bool
    early_return: str
    reconciled_return: str


def observe_effects(tmp_path, ledger, token):
    """Probe on copies of the ledger so each question starts from the same state."""
    record = ledger.attempt(token)
    a = ledger.assignment(token)
    env = envelope(a, a.admit)

    def clone(label):
        target = tmp_path / f"probe-{label}.db"
        source = sqlite3.connect(ledger.database)
        copy = sqlite3.connect(target)
        source.backup(copy)
        source.close()
        copy.close()
        return Coordinator(target)

    def tried(label, **kwargs):
        try:
            clone(label).accept_return(token, env, **kwargs)
        except ValueError:
            return "refused"
        return "accepted"

    other = clone("reserve")
    before = len(other.attempts(record.shard_id))
    other.reserve([resource()])
    return Effects(
        owned=record.active,
        requeued=len(other.attempts(record.shard_id)) > before,
        early_return=tried("early"),
        reconciled_return=tried("reconciled", reconciled=True),
    )


EXPECTED = {
    # No evidence either way: the attempt may be running, so nothing else may start.
    "unknown": Effects(True, False, "accepted", "refused"),
    # Definitive evidence nothing ran: the owner is released and the shard is requeued.
    "not_submitted": Effects(False, True, "refused", "refused"),
    # A live job that may still run or be restarted by its scheduler.
    "requeueable": Effects(True, False, "accepted", "refused"),
    # Finished without a reconciled return: still owned, and that return releases it.
    "terminal": Effects(True, False, "accepted", "accepted"),
}


def reach(case, tmp_path, world, ledger, clock):
    """Drive one outcome and return the attempt token."""
    backends = {SITE: world.backend()}
    if case == "unknown":
        # The intent was written but no submission is known by the site or the launcher.
        (a,) = ledger.reserve([resource()])
    elif case == "not_submitted":
        world.refuse_submissions()
        (a,) = ledger.dispatch([resource()], {SITE: world.backend()})
    else:
        (a,) = ledger.dispatch([resource()], backends)
        world.settle(backends[SITE])
        world.start(a)
        if case == "terminal":
            world.finish(a, a.admit)
    clock()
    ledger.reconcile({SITE: world.backend()})
    return a.token


@pytest.mark.parametrize("case", sorted(EXPECTED))
def test_outcomes_have_the_same_ownership_effects(tmp_path, world, clock, case):
    ledger = start_ledger(tmp_path, world)
    token = reach(case, tmp_path, world, ledger, clock)
    assert observe_effects(tmp_path, ledger, token) == EXPECTED[case]


@pytest.mark.parametrize("case", sorted(EXPECTED))
def test_effects_survive_a_coordinator_restart(tmp_path, world, clock, case):
    ledger = start_ledger(tmp_path, world)
    token = reach(case, tmp_path, world, ledger, clock)
    before = observe_effects(tmp_path, ledger, token)
    restarted = Coordinator(ledger.database)
    clock()
    restarted.reconcile({SITE: world.backend()})
    assert observe_effects(tmp_path, restarted, token) == before == EXPECTED[case]


def test_lifecycle_states_per_outcome_are_aligned(tmp_path, world, clock):
    expected = {
        "unknown": "unknown",
        "not_submitted": "not_submitted",
        "requeueable": {"pending", "running"},
        "terminal": "terminal",
    }
    for case, states in expected.items():
        sub = tmp_path / case
        sub.mkdir()
        fresh = type(world)(sub)
        ledger = Coordinator(sub / "ledger.db")
        ledger.register(fresh.make_shard())
        token = reach(case, sub, fresh, ledger, clock)
        record = ledger.attempt(token)
        assert record.state in ({states} if isinstance(states, str) else states), case
        assert record.restartable is (case != "terminal" and case != "not_submitted")


# ---- the collector-error case, partial returns and retry ----


def test_collector_error_keeps_the_owner_and_recovers_after_repair(tmp_path, world, clock):
    ledger = start_ledger(tmp_path, world)
    (a,) = ledger.dispatch([resource()], {SITE: world.backend()})
    world.start(a)
    world.finish(a, a.admit)
    world.break_collector(a)
    clock()
    new, errors = ledger.advance([resource()], {SITE: world.backend()})
    assert new == [] and set(errors) == {a.token}
    record = ledger.attempt(a.token)
    assert (record.active, record.state) == (True, "terminal")
    assert ledger.population("S")["accepted"] == []
    assert ledger.results("S") == []
    # A collector failure never starts a duplicate.
    clock()
    new, errors = ledger.advance([resource()], {SITE: world.backend()})
    assert new == [] and set(errors) == {a.token}
    world.repair_collector(a, a.admit)
    clock()
    new, errors = ledger.advance([resource()], {SITE: world.backend()})
    assert errors == {} and new == []
    assert not ledger.attempt(a.token).active
    assert ledger.population("S")["outstanding"] == []


def test_partial_return_requeues_only_the_outstanding_members(tmp_path, world, clock):
    ledger = start_ledger(tmp_path, world)
    (a,) = ledger.dispatch([resource()], {SITE: world.backend()})
    world.start(a)
    world.finish(a, ["m3", "m1"])
    clock()
    new, errors = ledger.advance([resource()], {SITE: world.backend()})
    assert errors == {}
    assert not ledger.attempt(a.token).active
    (second,) = new
    assert second.admit == ("m2",) and second.task_id == a.task_id and second.token != a.token
    assert ledger.population("S")["outstanding"] == ["m2"]
    # The retry runs on a fresh restart of the coordinator and backend and completes the shard.
    restarted = Coordinator(ledger.database)
    world.start(second)
    world.finish(second, second.admit)
    clock()
    new, errors = restarted.advance([resource()], {SITE: world.backend()})
    assert (new, errors) == ([], {})
    population = restarted.population("S")
    assert population["outstanding"] == [] and len(population["accepted"]) == 3


def test_retry_is_bounded_by_the_shard(tmp_path, world, clock):
    ledger = start_ledger(tmp_path, world, max_attempts=2)
    (a,) = ledger.dispatch([resource()], {SITE: world.backend()})
    for _ in range(2):
        world.start(a)
        world.finish(a, [])  # terminal without any member returned
        clock()
        new, errors = ledger.advance([resource()], {SITE: world.backend()})
        assert errors == {} and not ledger.attempt(a.token).active
        if new:
            (a,) = new
    assert new == []  # the attempt bound is spent
    assert [r.active for r in ledger.attempts("S")] == [False, False]
    assert ledger.population("S")["outstanding"] == list(MEMBERS)


def test_not_submitted_attempt_counts_toward_the_bound_and_is_requeued(tmp_path, world, clock):
    ledger = start_ledger(tmp_path, world)
    world.refuse_submissions()
    (a,) = ledger.dispatch([resource()], {SITE: world.backend()})
    assert not ledger.attempt(a.token).active
    world.accept_submissions()
    (b,) = ledger.dispatch([resource()], {SITE: world.backend()})
    assert b.token != a.token and b.admit == a.admit
    assert [r.active for r in ledger.attempts("S")] == [False, True]


def test_duplicate_returns(tmp_path, world, clock):
    ledger = start_ledger(tmp_path, world)
    (a,) = ledger.dispatch([resource()], {SITE: world.backend()})
    world.start(a)
    world.finish(a, a.admit)
    clock()
    ledger.reconcile({SITE: world.backend()})
    first = envelope(a, a.admit)
    ledger.accept_return(a.token, first, reconciled=True)
    assert not ledger.attempt(a.token).active
    ledger.accept_return(a.token, first, reconciled=True)  # an identical repeat is idempotent
    with pytest.raises(ValueError, match="Contradictory"):
        ledger.accept_return(a.token, envelope(a, a.admit, "failed"), reconciled=True)
    assert len(ledger.results("S")) == 3
    # A return for an attempt that was released as not submitted cannot acquire members.
    other = Coordinator(tmp_path / "other.db")
    other.register(world.make_shard("T"))
    world.refuse_submissions()
    (b,) = other.dispatch([resource()], {SITE: world.backend()})
    with pytest.raises(ValueError, match="cannot acquire"):
        other.accept_return(b.token, envelope(b, b.admit))
    assert other.results("T") == []

"""The backend protocol, the attempt contract types and the optional Kit boundary."""

import subprocess
import sys
import textwrap
from dataclasses import asdict, fields
from types import SimpleNamespace
from typing import get_args, get_type_hints

import pytest

from protrelay.contracts import ToolResult, attempts, identity
from protrelay.execution import Coordinator, Resource, backends


class Minimal:
    def submit(self, assignment):
        return attempts.Observation("pending")

    def status(self, assignment):
        return attempts.Observation("running")


class Batched(Minimal):
    def status_many(self, assignments):
        return {a.token: attempts.Observation("running") for a in assignments}


class Collecting(Minimal):
    def collect(self, assignment):
        return {}


def test_submit_and_status_are_the_only_requirements():
    assert isinstance(Minimal(), backends.ExecutionBackend)
    assert not isinstance(object(), backends.ExecutionBackend)

    class NoStatus:
        def submit(self, assignment): ...

    assert not isinstance(NoStatus(), backends.ExecutionBackend)
    assert backends.capabilities(Minimal()) == backends.BackendCapabilities(False, False)


def test_optional_operations_are_discovered_by_capability():
    assert backends.capabilities(Batched()) == backends.BackendCapabilities(True, False)
    assert backends.capabilities(Collecting()) == backends.BackendCapabilities(False, True)
    assert backends.batch_status(Minimal()) is None
    assert backends.collector(Minimal()) is None
    batched, collecting = Batched(), Collecting()
    assert backends.batch_status(batched) == batched.status_many
    assert backends.collector(collecting) == collecting.collect

    class NotCallable(Minimal):
        status_many = None
        collect = "later"

    assert backends.capabilities(NotCallable()) == backends.BackendCapabilities(False, False)


def test_both_shipped_backends_satisfy_the_protocol(tmp_path):
    from protrelay.execution.local import LocalBackend
    from protrelay.integrations.sherlock_kit import SlurmBackend

    local = LocalBackend(tmp_path)
    assert isinstance(local, backends.ExecutionBackend)
    assert backends.capabilities(local) == backends.BackendCapabilities(False, True)
    assert isinstance(SlurmBackend, type)
    assert {"submit", "status", "status_many", "collect"} <= set(dir(SlurmBackend))
    kit = SlurmBackend.__new__(SlurmBackend)
    assert isinstance(kit, backends.ExecutionBackend)
    assert backends.capabilities(kit) == backends.BackendCapabilities(True, True)


def test_state_vocabularies_are_closed_literals():
    observed = set(get_args(attempts.ObservationState))
    stored = set(get_args(attempts.AttemptState))
    assert observed == {"unknown", "pending", "running", "terminal", "not_submitted"}
    assert stored == observed | {"intent"}
    assert attempts.OBSERVATION_STATES == frozenset(observed)
    assert attempts.ATTEMPT_STATES == frozenset(stored)
    hints = get_type_hints(attempts.Observation)
    assert hints["state"] is attempts.ObservationState


def test_lifecycle_mapping_separates_reports_from_stored_state():
    for state in attempts.OBSERVATION_STATES:
        stored, active = attempts.lifecycle_after(attempts.Observation(state))
        assert stored == state and active == (state != "not_submitted")
    with pytest.raises(ValueError, match="Unknown observation"):
        attempts.lifecycle_after(attempts.Observation("intent"))
    # The ledger-only state is never something a backend can report.
    assert "intent" not in attempts.OBSERVATION_STATES


def test_attempt_record_fields_name_the_stored_lifecycle():
    names = {f.name for f in fields(attempts.AttemptRecord)}
    assert {"token", "shard_id", "site", "state", "active", "restartable", "job_id"} <= names


def run_isolated(code):
    return subprocess.run(
        [sys.executable, "-I", "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


@pytest.mark.parametrize(
    "module",
    [
        "protrelay.execution.worker",
        "protrelay.execution.coordinator",
        "protrelay.execution.backends",
        "protrelay.execution.local",
        "protrelay.contracts.attempts",
        "protrelay.execution",
    ],
)
def test_ordinary_imports_do_not_load_the_kit_integration(module):
    result = run_isolated(
        f"""
        import sys
        import {module}
        loaded = sorted(
            m for m in sys.modules
            if m.startswith(("protrelay.integrations.sherlock_kit", "protrelay.execution.slurm"))
        )
        assert not loaded, loaded
        print("clean")
        """
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "clean"


def test_kit_depends_on_contracts_not_on_the_coordinator():
    import ast
    from pathlib import Path

    import protrelay.integrations.sherlock_kit as kit

    for source in Path(kit.__file__).parent.glob("*.py"):
        for node in ast.walk(ast.parse(source.read_text())):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("protrelay.execution.coordinator"), source
                assert not node.module.startswith("protrelay.execution.slurm"), source


def test_old_import_paths_resolve_to_the_contract_types():
    from protrelay import contracts
    from protrelay.execution import Assignment, Observation, coordinator, local, slurm
    from protrelay.integrations import sherlock_kit

    assert Observation is attempts.Observation is contracts.Observation
    assert Assignment is attempts.Assignment is coordinator.Assignment
    assert coordinator.Observation is attempts.Observation
    assert local.Observation is attempts.Observation
    assert slurm.SlurmBackend is sherlock_kit.SlurmBackend
    from protrelay.execution.slurm import backend, client, jobs, returns, staging

    assert backend.SlurmBackend is sherlock_kit.SlurmBackend
    assert client.KitClient is sherlock_kit.KitClient
    assert jobs.Submission is sherlock_kit.Submission
    assert returns.collect_returns is sherlock_kit.collect_returns
    assert staging.stage_workers is sherlock_kit.stage_workers


def test_python_m_slurm_entry_point_still_runs():
    result = subprocess.run(
        [sys.executable, "-I", "-m", "protrelay.execution.slurm", "--help"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr


# ---- legacy duck typing and the explicit validated profile ----


def one_shard(name="S", *, mode=None, site="here"):
    member = "m1" if name == "S" else f"m-{name}"  # distinct members give distinct tasks
    shard = {
        "schema_version": 1,
        "shard_id": name,
        "tool": "rfd4",
        "protocol": {"dtype": "bf16"},
        "requirements": {"stageable_sites": [site], "size": 3},
        "members": [{"member_id": member, "spec": {}}],
        "unit_spec": {
            "members": [{"member_id": member, "requested_seed": 4}],
            "seed": 4,
            "batch_size": 1,
        },
    }
    if mode:
        shard["execution_mode"] = mode
    return shard


def here(site="here"):
    return Resource(
        site,
        {"rfd4": {"kind": "executable", "entrypoint": "rfd4"}},
        frozenset([identity({"dtype": "bf16"})]),
        2,
        10,
    )


def duck(state="pending"):
    return SimpleNamespace(
        state=state, job_id="7", next=None, check_after=0, restartable=True, provenance={}
    )


class DuckBackend:
    def submit(self, assignment):
        return duck()

    def status(self, assignment):
        return duck("running")


def test_legacy_profile_accepts_duck_typed_backends_and_observations(tmp_path):
    c = Coordinator(tmp_path / "db")
    assert c.profile == "legacy"
    c.register(one_shard())
    (a,) = c.dispatch([here()], {"here": DuckBackend()})
    record = c.attempt(a.token)
    assert (record.state, record.active, record.job_id) == ("pending", True, "7")


def test_validated_profile_rejects_a_backend_without_status(tmp_path):
    class SubmitOnly:
        def submit(self, assignment):
            return attempts.Observation("pending")

    c = Coordinator(tmp_path / "db", profile="validated")
    c.register(one_shard())
    with pytest.raises(TypeError, match="lacks status"):
        c.dispatch([here()], {"here": SubmitOnly()})
    assert c.active() == []  # refused before any owner was reserved
    with pytest.raises(TypeError, match="lacks status"):
        c.reconcile({"here": SubmitOnly()})
    # The default profile still defers to the first call that needs the method.
    Coordinator(tmp_path / "db").dispatch([here()], {"here": SubmitOnly()})


def test_validated_profile_treats_a_foreign_observation_as_unknown(tmp_path):
    c = Coordinator(tmp_path / "db", profile="validated")
    c.register(one_shard())
    (a,) = c.dispatch([here()], {"here": DuckBackend()})
    record = c.attempt(a.token)
    assert (record.state, record.active) == ("unknown", True)
    assert "Observation" in c.assignment(a.token).provenance["error"]


def test_validated_profile_checks_the_batch_shape(tmp_path, monkeypatch):
    clock = [100]
    monkeypatch.setattr("protrelay.execution.coordinator.time.time", lambda: clock[0])

    class Batch(Minimal):
        def status_many(self, assignments):
            return {a.token: duck("terminal") for a in assignments}

    c = Coordinator(tmp_path / "db", profile="validated")
    c.register(one_shard())
    (a,) = c.dispatch([here()], {"here": Batch()})
    clock[0] += 61
    _, errors = c.advance([here()], {"here": Batch()})
    assert c.attempt(a.token).state == "unknown"
    assert errors == {}
    legacy = Coordinator(tmp_path / "legacy")
    legacy.register(one_shard())
    (b,) = legacy.dispatch([here()], {"here": Batch()})
    clock[0] += 61
    legacy.reconcile({"here": Batch()})
    assert legacy.attempt(b.token).state == "terminal"


def good_envelope(a):
    return {
        "schema_version": 1,
        "attempt": a.token,
        "shard_id": a.shard_id,
        "task_id": a.task_id,
        "protocol_id": identity(a.shard["protocol"]),
        "results": [asdict(ToolResult(m, "rfd4", "rejected")) for m in a.admit],
    }


class Finishing:
    """A backend whose attempt is terminal and whose collect returns what it is given."""

    def __init__(self, collected=None, *, collects=True):
        self.collected = collected
        self.calls = []
        if collects:
            self.collect = self._collect

    def submit(self, assignment):
        return attempts.Observation("pending", "7")

    def status(self, assignment):
        return attempts.Observation("terminal", "7", restartable=False)

    def _collect(self, assignment):
        self.calls.append(assignment.token)
        return self.collected(assignment) if callable(self.collected) else self.collected


class Clocked:
    """A coordinator on a movable clock with one shard already dispatched to ``here``."""

    def __init__(self, tmp_path, monkeypatch, backend, *, profile="legacy"):
        self.now = [100]
        monkeypatch.setattr("protrelay.execution.coordinator.time.time", lambda: self.now[0])
        self.backend = backend
        self.c = Coordinator(tmp_path / "db", profile=profile)
        self.c.register(one_shard())
        (self.a,) = self.c.dispatch([here()], {"here": backend})

    def advance(self, **kwargs):
        self.now[0] += 61
        return self.c.advance([here()], {"here": self.backend}, **kwargs)


MALFORMED = {
    "list": ["not", "an", "envelope"],
    "none": None,
    "missing keys": {"schema_version": 1},
    "no results": {
        "schema_version": 1,
        "attempt": "x",
        "shard_id": "S",
        "task_id": "t",
        "protocol_id": "p",
    },
    "bad member row": lambda a: good_envelope(a) | {"results": [{"unexpected": 1}]},
}


@pytest.mark.parametrize("profile", ["legacy", "validated"])
@pytest.mark.parametrize("name", list(MALFORMED))
def test_a_malformed_collector_return_is_a_collector_error(tmp_path, monkeypatch, profile, name):
    """The owner is kept, the error is reported and the other sites still get work."""
    backend = Finishing(MALFORMED[name])
    run = Clocked(tmp_path, monkeypatch, backend, profile=profile)
    run.c.register(one_shard("T", site="there"))
    run.now[0] += 61
    new, errors = run.c.advance([here(), here("there")], {"here": backend, "there": Minimal()})
    assert backend.calls == [run.a.token]
    assert set(errors) == {run.a.token} and errors[run.a.token]
    record = run.c.attempt(run.a.token)
    assert (record.active, record.state) == (True, "terminal")
    assert run.c.population("S")["accepted"] == []
    # The error did not abort the pass: dispatch still ran for the other site.
    assert [a.shard_id for a in new] == ["T"]


def test_validated_profile_requires_a_dict_envelope(tmp_path, monkeypatch):
    class Mapped(dict):
        pass

    # Real observations, so the collector is reached. A dict subclass is still a dict.
    backend = Finishing(lambda a: Mapped(good_envelope(a)))
    run = Clocked(tmp_path, monkeypatch, backend, profile="validated")
    _, errors = run.advance()
    assert errors == {} and not run.c.attempt(run.a.token).active

    from collections import UserDict

    backend = Finishing(lambda a: UserDict(good_envelope(a)))
    strict = Clocked(tmp_path / "s", monkeypatch, backend, profile="validated")
    _, errors = strict.advance()
    assert "return envelope" in errors[strict.a.token]
    assert strict.c.attempt(strict.a.token).active
    lenient = Clocked(tmp_path / "l", monkeypatch, backend)
    _, errors = lenient.advance()
    assert errors == {} and not lenient.c.attempt(lenient.a.token).active


# ---- collectors= and backend.collect ----


def test_a_collectors_callable_serves_a_backend_without_collect(tmp_path, monkeypatch):
    run = Clocked(tmp_path, monkeypatch, Finishing(collects=False))
    calls = []

    def fn(a):
        calls.append(a.token)
        return good_envelope(a)

    _, errors = run.advance(collectors={"here": fn})
    assert calls == [run.a.token] and errors == {}
    assert not run.c.attempt(run.a.token).active
    assert run.c.population("S")["outstanding"] == []


def test_a_collectors_callable_takes_precedence_over_backend_collect(tmp_path, monkeypatch):
    def wrong(a):
        raise AssertionError("backend.collect must not run")

    backend = Finishing(wrong)
    run = Clocked(tmp_path, monkeypatch, backend)
    _, errors = run.advance(collectors={"here": good_envelope})
    assert backend.calls == [] and errors == {}
    assert not run.c.attempt(run.a.token).active
    # Another site's callable does not apply, and without one the backend's collect is used.
    other = Clocked(tmp_path / "o", monkeypatch, Finishing(good_envelope))
    _, errors = other.advance(collectors={"elsewhere": wrong})
    assert errors == {} and not other.c.attempt(other.a.token).active


def test_without_any_collector_a_terminal_attempt_keeps_its_owner(tmp_path, monkeypatch):
    run = Clocked(tmp_path, monkeypatch, Finishing(collects=False))
    new, errors = run.advance()
    assert (new, errors) == ([], {})
    record = run.c.attempt(run.a.token)
    assert (record.active, record.state) == (True, "terminal")


# ---- batch status identity and submission identity ----


def two_attempts(tmp_path, monkeypatch, backend, *, profile="legacy"):
    now = [100]
    monkeypatch.setattr("protrelay.execution.coordinator.time.time", lambda: now[0])
    c = Coordinator(tmp_path / "db", profile=profile)
    c.register(one_shard("A"))
    c.register(one_shard("B"))
    first = c.dispatch([here()], {"here": backend})
    assert len(first) == 2
    now[0] += 61
    return c, first


@pytest.mark.parametrize("profile", ["legacy", "validated"])
@pytest.mark.parametrize("fault", ["missing", "extra", "foreign", "empty"])
def test_a_batch_reply_with_the_wrong_token_set_is_unknown_for_every_attempt(
    tmp_path, monkeypatch, profile, fault
):
    class Batch(Minimal):
        def status_many(self, assignments):
            replies = {a.token: attempts.Observation("running", "7") for a in assignments}
            tokens = [a.token for a in assignments]
            if fault == "missing":
                del replies[tokens[0]]
            elif fault == "extra":
                replies["not-a-token"] = attempts.Observation("running")
            elif fault == "foreign":
                replies = {"x": replies[tokens[0]], tokens[1]: replies[tokens[1]]}
            else:
                replies = {}
            return replies

    c, (a, b) = two_attempts(tmp_path, monkeypatch, Batch(), profile=profile)
    c.reconcile({"here": Batch()})
    for token in (a.token, b.token):
        record = c.attempt(token)
        assert (record.state, record.active) == ("unknown", True)
        assert "Incomplete batch status identity" in c.assignment(token).provenance["error"]


def test_a_complete_batch_reply_is_applied_to_each_attempt(tmp_path, monkeypatch):
    class Batch(Minimal):
        def status_many(self, assignments):
            return {a.token: attempts.Observation("running", "7") for a in assignments}

    c, (a, b) = two_attempts(tmp_path, monkeypatch, Batch())
    c.reconcile({"here": Batch()})
    assert [c.attempt(t.token).state for t in (a, b)] == ["running", "running"]


def test_an_observation_cannot_contradict_the_saved_submission(tmp_path):
    c = Coordinator(tmp_path / "db")
    c.register(one_shard())
    (a,) = c.reserve([here()])
    c.observe(a.token, attempts.Observation("pending", "7"))
    saved = c.attempt(a.token)
    for report in (
        attempts.Observation("running", "8"),
        attempts.Observation("not_submitted", restartable=False),
        attempts.Observation("not_submitted", "7", restartable=False),
    ):
        with pytest.raises(ValueError, match="Contradictory submission identity"):
            c.observe(a.token, report)
        assert c.attempt(a.token) == saved
    # The same id, or none, is consistent and keeps the saved id.
    c.observe(a.token, attempts.Observation("running", "7"))
    c.observe(a.token, attempts.Observation("running"))
    record = c.attempt(a.token)
    assert (record.state, record.job_id) == ("running", "7")


def test_a_negative_disposition_needs_definitive_evidence(tmp_path):
    c = Coordinator(tmp_path / "db")
    c.register(one_shard())
    (a,) = c.reserve([here()])
    with pytest.raises(ValueError, match="definitive evidence"):
        c.observe(a.token, attempts.Observation("not_submitted", restartable=True))
    assert c.attempt(a.token).state == "intent" and c.attempt(a.token).active
    c.observe(a.token, attempts.Observation("not_submitted", restartable=False))
    assert not c.attempt(a.token).active


def test_unknown_profile_is_refused(tmp_path):
    with pytest.raises(ValueError, match="execution profile"):
        Coordinator(tmp_path / "db", profile="strict")


def test_attempt_records_keep_stored_strings(tmp_path):
    c = Coordinator(tmp_path / "db")
    c.register(one_shard())
    (a,) = c.reserve([here()])
    assert c.attempt(a.token).state == "intent"
    assert "intent" in attempts.ATTEMPT_STATES - attempts.OBSERVATION_STATES
    with pytest.raises(ValueError, match="Unknown observation"):
        c.observe(a.token, attempts.Observation("intent"))
    c.observe(a.token, attempts.Observation("running", "5"))
    assert [r.state for r in c.attempts("S")] == ["running"]
    import sqlite3

    stored = sqlite3.connect(tmp_path / "db").execute("SELECT state FROM attempts").fetchall()
    assert stored == [("running",)]
    with pytest.raises(KeyError):
        c.attempt("missing")


def written_worker_states(tmp_path, *, fail):
    """The lifecycle states the real worker writes around one run of native work."""
    import json

    from protrelay.execution import worker

    directory = tmp_path / ("failing" if fail else "passing")
    directory.mkdir()
    manifest = directory / "shard.json"
    shard = {
        "schema_version": 1,
        "shard_id": "S",
        "tool": "rfd4",
        "protocol": {},
        "members": [{"member_id": "m"}],
        "local_lifecycle": True,
        "attempt": "t",
    }
    manifest.write_text(json.dumps(shard))
    seen = []

    def read():
        return json.loads((directory / "worker.json").read_text())["state"]

    def run(shard):
        seen.append(read())  # published before any native work starts
        if fail:
            raise RuntimeError("native failure")
        return {}

    original = worker._run
    worker._run = run
    try:
        if fail:
            with pytest.raises(RuntimeError):
                worker.run_worker(manifest)
        else:
            worker.run_worker(manifest)
    finally:
        worker._run = original
    seen.append(read())
    return seen


def test_local_receipt_and_worker_states_are_declared(tmp_path):
    import json
    import shutil

    from protrelay.execution import local

    assert set(get_args(local.LaunchState)) == {"intent", "submitted", "not_submitted"}
    assert set(get_args(local.WorkerState)) == {"running", "terminal"}
    assert written_worker_states(tmp_path, fail=False) == ["running", "terminal"]
    assert written_worker_states(tmp_path, fail=True) == ["running", "terminal"]
    stored = []
    for executable in (shutil.which("true"), "/nonexistent/protrelay"):
        backend = local.LocalBackend(tmp_path / f"launch-{len(stored)}", executable)
        assignment = attempts.Assignment(f"t{len(stored)}", "here", "S", "task", {}, ("m1",))
        backend.submit(assignment)
        receipt = json.loads((backend.state / assignment.token / "submission.json").read_text())
        stored.append(receipt["state"])
        for child in backend.children.values():
            child.wait()
    assert stored == ["submitted", "not_submitted"]
    assert set(stored) <= set(get_args(local.LaunchState))

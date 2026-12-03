from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace

import pytest

from protrelay.contracts import Artifact, ToolResult, identity
from protrelay.execution import Coordinator, Observation, Resource


def shard(name, ids, *, dtype="bf16", sites=("sherlock", "local", "third")):
    return {
        "schema_version": 2,
        "kind": "shard",
        "shard_id": name,
        "tool": "rfd4",
        "protocol": {"dtype": dtype},
        "requirements": {"stageable_sites": list(sites), "size": 17},
        "members": [{"member_id": m} for m in ids],
        "unit_spec": {
            "members": [{"member_id": m, "requested_seed": i + 4} for i, m in enumerate(ids)],
            "seed": 4,
            "batch_size": 2,
        },
        "max_attempts": 3,
    }


def resource(site, **kwargs):
    return Resource(
        site,
        {"rfd4": {"kind": "executable", "entrypoint": "rfd4"}},
        frozenset([identity({"dtype": "bf16"})]),
        1,
        17,
        **kwargs,
    )


class LostSubmit:
    def __init__(self):
        self.jobs = {}

    def submit(self, assignment):
        self.jobs[assignment.token] = "9403"
        raise TimeoutError("reply lost")

    def status(self, assignment):
        return Observation("pending", self.jobs[assignment.token], next={"after": 60})


def envelope(a, rows):
    return {
        "schema_version": 2,
        "kind": "worker_result",
        "shard_id": a.shard_id,
        "protocol_id": identity(a.shard["protocol"]),
        "task_id": a.task_id,
        "attempt": a.token,
        "results": rows,
    }


def test_lost_submit_pending_then_verified_terminal_handoff(tmp_path, monkeypatch):
    clock = [100]
    monkeypatch.setattr("protrelay.execution.coordinator.time.time", lambda: clock[0])
    store = tmp_path / "owner.db"
    c = Coordinator(store)
    a = shard("A", ["m1", "m2", "m3"])
    b = shard("B", ["m4"])
    c.register(a)
    c.register(b)
    backend = LostSubmit()
    (first,) = c.dispatch([resource("sherlock")], {"sherlock": backend})
    c = Coordinator(store)
    (second,) = c.reserve([resource("local")])
    assert second.shard_id == "B"
    assert c.reserve([resource("third")]) == []
    clock[0] += 61
    c.reconcile({"sherlock": backend})
    assert c.assignment(first.token).job_id == "9403"
    assert c.assignment(first.token).next == {"after": 60}
    assert len(backend.jobs) == 1
    path = tmp_path / "model.cif"
    path.write_text("structure")
    output = Artifact.from_path("backbone", path)
    rows = [asdict(ToolResult(m, "rfd4", "complete", (output,))) for m in ("m3", "m1")]
    returned = envelope(first, rows)
    c.accept_return(first.token, returned)
    c.observe(first.token, Observation("terminal", "9403", restartable=True))
    with pytest.raises(ValueError, match="may still run"):
        c.accept_return(first.token, returned, reconciled=True)
    assert not c.reserve([resource("third")])
    c.observe(first.token, Observation("terminal", "9403", restartable=False))
    assert not c.reserve([resource("third")])
    c.accept_return(first.token, returned, reconciled=True)
    c.accept_return(first.token, returned, reconciled=True)
    assert not c.reserve(
        [replace(resource("third"), protocols=frozenset([identity({"dtype": "fp32"})]))]
    )
    (new,) = c.reserve([resource("third")])
    assert new.admit == ("m2",)
    assert new.shard["unit_spec"] == a["unit_spec"]
    assert new.task_id == first.task_id and new.token != first.token
    missing_row = asdict(ToolResult("m2", "rfd4", "rejected"))
    c.observe(new.token, Observation("terminal", restartable=False))
    c.accept_return(new.token, envelope(new, [missing_row]), reconciled=True)
    assert sorted(r["member_id"] for r in c.results("A")) == ["m1", "m2", "m3"]
    assert not c.reserve([resource("third")])


def test_altered_file_rolls_back_reconciliation(tmp_path):
    c = Coordinator(tmp_path / "ledger")
    c.register(shard("A", ["a", "b"]))
    (a,) = c.reserve([resource("local")])
    c.observe(a.token, Observation("terminal", restartable=False))
    f = tmp_path / "data"
    f.write_text("measured")
    art = Artifact.from_path("test", f)
    f.write_text("corrupt")
    rows = [
        asdict(ToolResult("a", "rfd4", "rejected")),
        asdict(ToolResult("b", "rfd4", "complete", (art,))),
    ]
    with pytest.raises(ValueError, match="Content changed"):
        c.accept_return(a.token, envelope(a, rows), reconciled=True)
    assert c.results("A") == [] and len(c.active()) == 1


def test_concurrent_claims_budget_and_raw_data_affinity(tmp_path):
    db = tmp_path / "ledger"
    c = Coordinator(db)
    for i in range(4):
        s = shard(str(i), ["m" + str(i)], sites=["marlowe", "local"])
        s["requirements"]["requires_site"] = "marlowe"
        c.register(s)
    billed = replace(
        resource("marlowe", billed=True, core_hours_per_attempt=4, gpu_hours_per_attempt=1),
        slots=4,
    )
    assert not c.reserve([resource("local"), billed])
    c.authorize("marlowe", core_hours=8, gpu_hours=2)
    with ThreadPoolExecutor(2) as pool:
        claims = list(pool.map(lambda _: Coordinator(db).reserve([billed]), [1, 2]))
    assert sum(map(len, claims)) == 2
    assert len({a.shard_id for a in c.active()}) == 2
    first, second = c.active()
    c.observe(first.token, Observation("terminal", restartable=False))
    c.accept_return(first.token, envelope(first, []), reconciled=True)
    assert not c.reserve([billed])
    c.observe(second.token, Observation("not_submitted", restartable=False))
    assert len(c.reserve([billed])) == 1


def test_observed_rates_and_shape_filter(tmp_path):
    c = Coordinator(tmp_path / "ledger")
    for i in range(5):
        c.register(shard(str(i), [f"m{i}"]))
    profile = replace(resource("local"), slots=10, max_size=16)
    assert not c.reserve([profile])
    profile = replace(
        profile,
        max_size=17,
        rates={identity({"dtype": "bf16"}): 0.5},
        window_seconds=12,
        queue_seconds=4,
        setup_seconds=3,
        transfer_seconds=1,
    )
    assert len(c.reserve([profile])) == 2


def test_advance_batches_one_site_and_returns_before_refill(tmp_path, monkeypatch):
    clock = [100]
    monkeypatch.setattr("protrelay.execution.coordinator.time.time", lambda: clock[0])
    c = Coordinator(tmp_path / "ledger")
    for i in range(3):
        c.register(shard(str(i), [f"m{i}"]))
    seen = []

    class Backend:
        def submit(self, a):
            return Observation("pending", check_after=60)

        def status(self, assignment):
            raise AssertionError("batched lookup expected")

        def status_many(self, assignments):
            seen.append(len(assignments))
            return {a.token: Observation("terminal", restartable=False) for a in assignments}

        def collect(self, a):
            return envelope(a, [asdict(ToolResult(a.admit[0], "rfd4", "rejected"))])

    backend = Backend()
    r = replace(resource("sherlock"), slots=2)
    first, errors = c.advance([r], {"sherlock": backend})
    assert len(first) == 2 and errors == {}
    clock[0] += 60
    new, errors = c.advance([r], {"sherlock": backend})
    assert seen == [2] and [a.shard_id for a in new] == ["2"] and errors == {}
    pop = c.population("0")
    assert (
        pop["total"] == 1 and pop["outstanding"] == [] and pop["accepted"][0]["state"] == "rejected"
    )

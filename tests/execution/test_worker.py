import json
import sys
from pathlib import Path

import pytest

from protrelay.contracts import Artifact, NativeInvocation, ToolResult
from protrelay.execution import run_worker
from protrelay.execution.local import launch_worker
from protrelay.execution.worker import partial_return, write_json


def cpu_shard(tmp):
    return {
        "schema_version": 2,
        "kind": "shard",
        "shard_id": "msa",
        "tool": "colabfold",
        "protocol": {"mode": "query-only"},
        "members": [
            {
                "member_id": "a",
                "spec": {
                    "mode": "query-only",
                    "chains": [{"id": "E", "sequence": "AGT"}],
                },
            }
        ],
        "requirements": {"size": 3, "stageable_sites": ["local"]},
        "output_dir": str(tmp),
        "timeout": 20,
    }


def test_installed_cpu_worker_launch(tmp_path):
    spec = cpu_shard(tmp_path) | {
        "attempt": "fixture",
        "binding": {"kind": "executable", "entrypoint": sys.executable},
    }
    manifest = tmp_path / "shard.json"
    write_json(manifest, spec)
    launch_worker(
        manifest,
        timeout=30,
        executable=str(Path(sys.executable).with_name("protrelay")),
    )
    envelope = json.loads((tmp_path / "fixture/results.json").read_text())
    (row,) = envelope["results"]
    assert row["state"] == "complete" and row["member_id"] == "a"
    a3m = next(Artifact(**a) for a in row["artifacts"] if a["role"] == "a3m_E")
    assert a3m.verify().read_text() == ">query\nAGT\n"
    assert row["metadata"]["execution"]["binding_kind"] == "executable"
    assert json.dumps(run_worker(manifest), sort_keys=True) == json.dumps(envelope, sort_keys=True)


def test_rfd4_retry_replays_full_order_and_accepts_missing_only(tmp_path, monkeypatch):
    import protrelay.runtime as runtime
    import protrelay.tools as tools
    from types import SimpleNamespace

    seen = []

    def prepare(spec, directory):
        seen.append(spec)
        return NativeInvocation("rfd4", (), str(directory))

    def collect(inv, member):
        return ToolResult(member, "rfd4", "complete", metadata={"replayed": True})

    module = SimpleNamespace(prepare=prepare, collect=collect)
    monkeypatch.setattr(tools, "adapter", lambda _: module)
    monkeypatch.setattr(
        runtime,
        "launch",
        lambda *a, **kw: SimpleNamespace(returncode=0, provenance={}, stderr=""),
    )
    unit = {
        "seed": 32,
        "batch_size": 2,
        "members": [{"member_id": m} for m in ("p2", "p1", "p3")],
    }
    spec = cpu_shard(tmp_path) | {
        "attempt": "handoff",
        "tool": "rfd4",
        "protocol": {"dtype": "bf16"},
        "binding": {},
        "unit_spec": unit,
        "members": [{"member_id": m} for m in ("p2", "p1", "p3")],
        "admit": ["p1"],
    }
    manifest = tmp_path / "manifest"
    write_json(manifest, spec)
    doc = run_worker(manifest)
    assert seen == [unit | {"runtime": {}}]
    assert [r["member_id"] for r in doc["results"]] == ["p1"]
    assert partial_return(tmp_path / "handoff") == json.loads(json.dumps(doc))
    run_worker(manifest)
    assert len(seen) == 1
    spec["unit_spec"]["members"].reverse()
    write_json(manifest, spec)
    with pytest.raises(ValueError, match="ordered members"):
        run_worker(manifest)


def test_failed_admission_cannot_be_reused_for_another_protocol(tmp_path):
    spec = cpu_shard(tmp_path) | {
        "attempt": "bad",
        "binding": {"kind": "executable", "entrypoint": sys.executable},
    }
    spec["members"][0]["spec"]["mode"] = "bad"
    manifest = tmp_path / "shard.json"
    write_json(manifest, spec)
    assert run_worker(manifest)["results"][0]["state"] == "failed"
    spec["protocol"]["dtype"] = "float32"
    write_json(manifest, spec)
    with pytest.raises(ValueError, match="changed request"):
        run_worker(manifest)


def test_protocol_native_precision_mismatch_cannot_launch(tmp_path, monkeypatch):
    import protrelay.tools as tools
    import protrelay.runtime as runtime
    from types import SimpleNamespace

    spec = cpu_shard(tmp_path) | {
        "attempt": "precision",
        "tool": "esmfold2-fast",
        "binding": {},
        "protocol": {"dtype": "fp32"},
    }
    module = SimpleNamespace(
        prepare=lambda spec, cwd: NativeInvocation(
            "esmfold2", (), str(cwd), settings={"requested": {"dtype": "bf16"}}
        )
    )
    monkeypatch.setattr(tools, "adapter", lambda _: module)
    monkeypatch.setattr(
        runtime,
        "run_resident",
        lambda *a, **kw: pytest.fail("native precision mismatch dispatched"),
    )
    p = tmp_path / "shard.json"
    write_json(p, spec)
    (record,) = run_worker(p)["results"]
    error = record["metadata"]["error"]
    assert record["state"] == "failed"
    assert "states dtype='fp32' but the prepared request carries 'bf16'" in error


def test_scientific_path_must_be_declared_by_digest(tmp_path):
    from protrelay.execution import task_identity

    spec = cpu_shard(tmp_path)
    source = tmp_path / "input.cif"
    source.write_text("native")
    spec["tool"] = "ligandmpnn"
    spec["members"][0]["spec"]["backbone"] = str(source)
    with pytest.raises(ValueError, match="Unbound"):
        task_identity(spec)
    from dataclasses import asdict

    spec["inputs"] = [asdict(Artifact.from_path("backbone", source))]
    spec["members"][0]["spec"]["backbone"] = {"$artifact": "backbone"}
    key = task_identity(spec)
    renamed = source.rename(tmp_path / "different.cif")
    spec["inputs"] = [asdict(Artifact.from_path("backbone", renamed))]
    spec["members"][0]["spec"]["backbone"] = {"$artifact": "backbone"}
    assert task_identity(spec) == key
    renamed.write_text("new")
    spec["inputs"] = [asdict(Artifact.from_path("backbone", renamed))]
    assert task_identity(spec) != key


def test_interrupted_worker_recovers_native_member_before_batch_return(tmp_path, monkeypatch):
    import multiprocessing
    import time
    import protrelay.tools as tools
    import protrelay.runtime as runtime
    from types import SimpleNamespace

    # Fork a CLI-entry worker process with a stand-in that dies inside one compatible group.
    def prepare(spec, cwd):
        return NativeInvocation("colabfold", (), str(cwd), {"native": str(cwd / "result")})

    def collect(inv, member):
        path = Path(inv.expected["native"])
        if path.is_file():
            return ToolResult(
                member, "colabfold", "complete", (Artifact.from_path("native", path),)
            )
        return ToolResult(member, "colabfold", "missing")

    event = multiprocessing.get_context("fork").Event()

    def stall(binding, invocations, **kwargs):
        Path(invocations[0].expected["native"]).write_text("completed")
        event.set()
        time.sleep(30)

    monkeypatch.setattr(
        tools, "adapter", lambda _: SimpleNamespace(prepare=prepare, collect=collect)
    )
    monkeypatch.setattr(runtime, "run_resident", stall)
    spec = cpu_shard(tmp_path) | {
        "protocol": {},
        "attempt": "interrupted",
        "binding": {},
        "members": [{"member_id": m, "spec": {}} for m in ("a", "b")],
    }
    p = tmp_path / "shard.json"
    write_json(p, spec)
    proc = multiprocessing.get_context("fork").Process(target=run_worker, args=(p,))
    proc.start()
    try:
        assert event.wait(10)
    finally:
        proc.kill()
        proc.join(10)
    assert proc.exitcode < 0
    directory = tmp_path / "interrupted"
    assert not (directory / "results.json").exists()
    rows = partial_return(directory)["results"]
    assert [(r["member_id"], r["state"]) for r in rows] == [
        ("a", "complete"),
        ("b", "missing"),
    ]
    assert rows[0]["metadata"]["execution"]["recovered_after_interruption"]
    assert rows[0]["metadata"]["returncode"] is None


def test_local_prefight_failure_survives_coordinator_restart(tmp_path):
    from protrelay.execution import Coordinator, Resource
    from protrelay.execution.local import LocalBackend
    from protrelay.contracts import identity
    import time

    spec = cpu_shard(tmp_path / "out") | {
        "max_attempts": 1,
        "inputs": [{"role": "missing", "path": str(tmp_path / "absent"), "sha256": "0" * 64}],
    }
    c = Coordinator(tmp_path / "ledger")
    c.register(spec)
    binding = {"kind": "executable", "entrypoint": sys.executable}
    local = Resource("local", {"colabfold": binding}, frozenset([identity(spec["protocol"])]), 1, 6)
    state = tmp_path / "launch"
    executable = str(Path(sys.executable).with_name("protrelay"))
    original = LocalBackend(state, executable)
    (a,) = c.dispatch([local], {"local": original})
    restarted = LocalBackend(state, executable)
    deadline = time.monotonic() + 15
    while (observation := restarted.status(a)).state != "terminal" and time.monotonic() < deadline:
        time.sleep(0.05)
    assert observation.state == "terminal" and not observation.restartable
    c.observe(a.token, observation)
    c.accept_return(a.token, restarted.collect(a), reconciled=True)
    assert c.results("msa")[0]["state"] == "failed" and c.active() == []
    original.children[a.token].wait(timeout=5)

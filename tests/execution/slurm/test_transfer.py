import os
import subprocess
from hashlib import sha256
from pathlib import Path

import pytest

from protrelay.integrations.sherlock_kit import KitError, render_worker_script

from .test_backend import KitReplies


def test_external_manifest_writer_runs_after_the_worker(tmp_path):
    worker = tmp_path / "container launcher"
    worker.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    worker.chmod(0o755)
    kit = tmp_path / "shared kit"
    kit.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    kit.chmod(0o755)
    script = render_worker_script(
        str(worker),
        ["/inputs/shard.json"],
        returns=["/returns/export tree"],
        remote_kit=str(kit),
        site="sherlock",
    )
    result = subprocess.run(
        ["/bin/bash"], input=script, capture_output=True, text=True, env={"PATH": ""}, check=True
    )
    assert result.stdout.splitlines() == [
        "worker", "/inputs/shard.json", "--site", "sherlock", "manifest", "/returns/export tree"
    ]


def test_script_verifies_inputs_routes_array_and_bounds_restarts(tmp_path):
    work = tmp_path / "local input"
    work.mkdir()
    paths = [work / f"shard {i}.json" for i in range(2)]
    for path in paths:
        path.write_text(path.name)
    sums = work / "SHA256SUMS"
    sums.write_text(
        "".join(f"{sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in paths)
    )
    fake = tmp_path / "worker"
    fake.write_text('#!/bin/sh\ncat "$2"\n')
    fake.chmod(0o755)
    script = tmp_path / "job"
    script.write_text(
        render_worker_script(
            str(fake),
            [str(p) for p in paths],
            restarts=1,
            input_bundle=(str(work), sha256(sums.read_bytes()).hexdigest()),
        )
    )
    env = os.environ | {"SLURM_ARRAY_TASK_ID": "1", "SLURM_RESTART_COUNT": "1"}
    got = subprocess.run(
        ["bash", str(script)], env=env, capture_output=True, text=True, check=True
    )
    assert got.stdout == paths[1].name
    stop = subprocess.run(
        ["bash", str(script)], env=env | {"SLURM_RESTART_COUNT": "2"}, check=False
    )
    assert stop.returncode == 75
    paths[0].write_text("tampered")
    assert subprocess.run(["bash", str(script)], env=env, check=False).returncode != 0


def test_pull_revalidates_locally_on_already_present(monkeypatch, tmp_path):
    fake = KitReplies(monkeypatch, tmp_path)
    local = tmp_path / "received"
    local.mkdir()
    member = local / "member"
    member.write_text("observed")
    contract = {"name": "payload-only", "version": 1, "verified_against": "SHA256SUMS"}
    fake.body = {
        "action": "pulled",
        "remote": "/scratch/r",
        "files": 1,
        "local": str(local),
        "manifest_sha256": "e" * 64,
        "payload_contract": contract,
    }
    client = fake.client()
    record = client.pull("/scratch/r", local)
    assert record["files"] == {"member": sha256(b"observed").hexdigest()}
    fake.body["action"] = "already_present"
    assert client.pull("/scratch/r", local) == record
    member.write_text("changed")
    with pytest.raises(KitError, match="reverified"):
        client.pull("/scratch/r", local)


def test_terminal_partial_array_joins_compact_artifacts_on_separate_roots(tmp_path):
    import shutil
    from dataclasses import asdict
    from types import SimpleNamespace

    from protrelay.contracts import Artifact, identity
    from protrelay.execution.checkpoints import checkpoint_return
    from protrelay.execution.coordinator import Assignment
    from protrelay.integrations.sherlock_kit import (
        ReturnLocation,
        collect_returns,
    )

    remote = tmp_path / "cluster"
    local = tmp_path / "workstation"
    location = ReturnLocation(str(remote), local)
    assignment = Assignment(
        "a-token",
        "sherlock",
        "s",
        "task",
        {"tool": "opendde", "slurm_array_count": 2, "protocol": {"dtype": "fp32"}},
        ("first", "second", "unfinished"),
    )
    head = {
        "schema_version": 2,
        "kind": "worker_result",
        "shard_id": "s",
        "task_id": "task",
        "attempt": "a-token",
        "protocol_id": identity(assignment.shard["protocol"]),
    }
    native = tmp_path / "raw.pae"
    native.write_bytes(b"large native tensor")
    raw = asdict(Artifact.from_path("pae", native))
    for i, (address, _) in enumerate(location.dirs(assignment)):
        name = assignment.admit[i]
        result = {
            "state": "complete",
            "member_id": name,
            "tool": "opendde",
            "metadata": {},
            "artifacts": [raw],
        }
        score = tmp_path / (name + ".json")
        score.write_text("pass" if i == 0 else "negative")
        config = {"directory": address, "roles": [], "requires_score": True}
        checkpoint_return(head | {"results": []}, config)
        checkpoint_return(head | {"results": [result]}, config)
        checkpoint_return(
            head | {"results": [result]},
            config,
            derived={name: [Artifact.from_path("scores", score)]},
        )
        score.unlink()
    native.unlink()

    def pull(address, destination):
        # Transfer only Kit's declared payload, as between independent filesystems.
        source = Path(address)
        files = {}
        for line in (source / "SHA256SUMS").read_text().splitlines():
            digest, name = line.split("  ", 1)
            path = destination / name
            path.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(source / name, path)
            assert sha256(path.read_bytes()).hexdigest() == digest
            files[name] = digest
        return {"files": files}

    client = SimpleNamespace(pull=pull)
    for _ in range(2):
        returned = collect_returns(client, assignment, location)
        assert [r["member_id"] for r in returned["results"]] == ["first", "second"]
        art = [r["artifacts"][0] for r in returned["results"]]
        assert [Path(a["path"]).read_text() for a in art] == ["pass", "negative"]
        assert all(
            Path(a["path"]).is_relative_to(local) and a["role"] == "scores" for a in art
        )
        assert all(r["metadata"]["native_files"] == [raw] for r in returned["results"])
    assert not any(p.name.startswith(raw["sha256"]) for p in local.rglob("*"))

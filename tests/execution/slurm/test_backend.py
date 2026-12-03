"""Recorded Kit wire shapes with one isolated subprocess transport."""

import json
import shlex
import subprocess
from dataclasses import replace

import pytest
from protrelay.execution.coordinator import Assignment

from protrelay.integrations.sherlock_kit import (
    KitClient,
    KitError,
    SiteProfile,
    SlurmBackend,
    Submission,
    UnsupportedSchema,
)


class KitReplies:
    def __init__(self, monkeypatch, tmp_path, site="sherlock", version="0.13.0"):
        self.site = site
        self.code = 0
        self.body = {}
        self.calls = []
        self.submit_help = "shk submit [--after-corr JOBID] --after-corr, --aftercorr JOBID"
        self.version = version
        monkeypatch.setattr(subprocess, "run", self.run)
        self.executable = tmp_path / "bound-kit"
        self.executable.touch(mode=0o755)
        self.profile = SiteProfile(
            site, tmp_path, "partition", False, False, tmp_path / "bindings"
        )
        self.job = Submission(tmp_path / "worker.sh", 30, 4, "8G", gpus=1)
        self.assignment = Assignment("token1", site, "shard", "task", {}, ("m",))
        self.backend = SlurmBackend(self.client(), lambda _: self.job)

    def client(self):
        return KitClient(self.profile, self.executable)

    def run(self, command, **kwargs):
        self.calls.append(command)
        if command[-1] == "--version":
            return subprocess.CompletedProcess(
                command, 0, stdout=f"sherlock-kit {self.version} (git abc)\n", stderr=""
            )
        if command[1:] == ["submit", "--help"]:
            return subprocess.CompletedProcess(command, 0, stdout=self.submit_help, stderr="")
        assert command[1:5] == [
            "--site",
            self.site,
            "--project-dir",
            str(self.profile.kit_project),
        ]
        body = {"schema_version": 1, "ok": self.code == 0, **self.body}
        return subprocess.CompletedProcess(
            command, self.code, stdout=json.dumps(body), stderr=""
        )


@pytest.mark.parametrize("version", ["0.13.0", "0.14.1"])
@pytest.mark.parametrize("site", ["sherlock", "marlowe", "another"])
def test_compatible_site_and_schema_additions(monkeypatch, tmp_path, site, version):
    fake = KitReplies(monkeypatch, tmp_path, site, version)
    fake.body = {
        "action": "submitted",
        "job_id": "23",
        "executor": "ssh",
        "future_field": [],
        **({"site": site} if site != "sherlock" else {}),
    }
    observation = fake.backend.submit(fake.assignment)
    assert (observation.state, observation.job_id) == ("pending", "23")
    assert observation.provenance["kit"]["source"] == "git abc"
    assert observation.provenance["kit"]["version"] == version
    args = fake.calls[-1]
    assert args[args.index("--submission-token") + 1] == fake.assignment.token
    assert args[args.index("--task") + 1] == fake.assignment.token


@pytest.mark.parametrize(
    ("after_ok", "after_corr", "expected"),
    [
        ((), (), []),
        (("42_0", "43"), (), ["--after-ok", "42_0", "43"]),
        ((), ("44",), ["--after-corr", "44"]),
        (("42_1",), ("44", "45"), ["--after-ok", "42_1", "--after-corr", "44", "45"]),
    ],
)
def test_submission_dependencies_reach_kit(
    monkeypatch, tmp_path, after_ok, after_corr, expected
):
    fake = KitReplies(monkeypatch, tmp_path)
    fake.job = replace(fake.job, count=2, after_ok=after_ok, after_corr=after_corr)
    assignment = replace(fake.assignment, admit=("a", "b"), shard={"slurm_array_count": 2})
    fake.body = {"action": "submitted", "job_id": "91"}
    assert fake.backend.submit(assignment).state == "pending"
    args = fake.calls[-1]
    assert args[args.index("--array") + 1 :] == ["2", *expected]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("after_ok", "42"),
        ("after_ok", ["42:43"]),
        ("after_ok", [True]),
        ("after_corr", ["42_0"]),
        ("after_corr", ["0"]),
        ("after_corr", None),
    ],
)
def test_submission_rejects_invalid_dependencies(tmp_path, field, value):
    with pytest.raises(ValueError, match=field):
        Submission(tmp_path / "worker.sh", 5, 1, "1G", **{field: value})


def test_submission_freezes_dependency_lists(tmp_path):
    ids = ["23_1"]
    job = Submission(tmp_path / "worker.sh", 5, 1, "1G", after_ok=ids)
    ids.append("24")
    assert job.after_ok == ("23_1",)


def test_unsupported_correlation_releases_claim_without_dispatch(monkeypatch, tmp_path):
    fake = KitReplies(monkeypatch, tmp_path)
    fake.submit_help = "shk submit --after-ok JOBID"
    fake.job = replace(fake.job, after_corr=("23",))
    fake.body = {"action": "submitted", "job_id": "91"}
    result = fake.backend.submit(fake.assignment)
    assert result.state == "not_submitted"
    assert "--after-corr" in result.provenance["reply"]["before_dispatch"]
    assert not any("--submission-token" in call for call in fake.calls)
    with pytest.raises(KitError, match="--after-corr"):
        fake.backend.client.dry_run("worker-fixture", fake.job)
    assert sum(call[1:] == ["submit", "--help"] for call in fake.calls) == 1


def test_old_kit_rejected_before_dispatch(monkeypatch, tmp_path):
    with pytest.raises(KitError, match=">=0.13"):
        KitReplies(monkeypatch, tmp_path, version="0.12.0")


def test_unknown_schema_and_site_mismatch(monkeypatch, tmp_path):
    fake = KitReplies(monkeypatch, tmp_path, "marlowe")
    fake.body = {"schema_version": 2}
    with pytest.raises(UnsupportedSchema):
        fake.backend.submit(fake.assignment)
    fake.body = {"executor": "ssh", "action": "submitted", "job_id": "42"}
    with pytest.raises(KitError, match="different site"):
        fake.backend.submit(fake.assignment)


def test_unknown_reply_and_restart(monkeypatch, tmp_path):
    fake = KitReplies(monkeypatch, tmp_path, "marlowe")
    hint = shlex.join(
        [
            "shk",
            "--project-dir",
            str(tmp_path),
            "--site",
            "marlowe",
            "--executor",
            "ssh",
            "status",
            "--task",
            "token1",
            "--campaign",
            "protrelay",
        ]
    )
    fake.code = 5
    fake.body = {
        "action": "unknown",
        "name": "shk.example.task.id",
        "next": f"{hint} (not before 2040-01-01T00:00:00Z)",
    }
    result = fake.backend.submit(fake.assignment)
    assert result.state == "unknown" and result.next == fake.body["next"]
    assert result.check_after > 60
    fake.body["next"] = fake.body["next"].replace("token1", "wrong")
    with pytest.raises(KitError, match="different task"):
        fake.backend.submit(fake.assignment)

    # Restart opens the same Kit binding and uses the saved token after the deadline.
    def no_preparation(_):
        pytest.fail("status recovery prepared another submission")

    restarted = SlurmBackend(fake.client(), no_preparation)
    fake.code = 0
    fake.body = status_reply("live")
    assert restarted.status(fake.assignment).job_id == "42"
    assert fake.calls[-1][-6:] == [
        "status",
        "--task",
        "token1",
        "--campaign",
        "protrelay",
        "--details",
    ]
    with pytest.raises(KitError, match="deadline"):
        restarted.status(replace(fake.assignment, check_at=10**12))
    fake.body = status_reply("failed")
    terminal = restarted.status(replace(fake.assignment, job_id="42"))
    assert terminal.state == "terminal" and not terminal.restartable


def status_reply(state):
    tasks = {
        "count": 1,
        "missing": 0,
        "pending": int(state == "live"),
        "running": 0,
        "completed": 0,
        "failed": int(state == "failed"),
    }
    details = {
        "queue": [{"comment": "token1"}] if state == "live" else [],
        "jobs": [],
        "complete": True,
    }
    current = {
        "job_id": "42",
        "tasks": tasks,
        "cost": {"final": state == "failed"},
        "anomalies": [],
    }
    return {
        "site": "marlowe",
        "executor": "ssh",
        "truncated": False,
        "details": details,
        "names": [
            {
                "state": state,
                "task": "token1",
                "campaign": "protrelay",
                "current": current,
                "history": [],
            }
        ],
    }


def test_partial_or_unresolved_array_keeps_claim(monkeypatch, tmp_path):
    fake = KitReplies(monkeypatch, tmp_path, "marlowe")
    assignment = replace(
        fake.assignment, job_id="42", admit=("a", "b"), shard={"slurm_array_count": 2}
    )
    fake.body = status_reply("failed")
    assert fake.backend.status(assignment).state == "unknown"
    fake.body["details"]["complete"] = False
    assert fake.backend.status(fake.assignment).state == "unknown"
    fake.body = status_reply("live")
    fake.body["details"]["queue"][0]["comment"] = "other"
    assert fake.backend.status(fake.assignment).state == "unknown"
    fake.body = status_reply("new")
    fake.body["names"][0]["current"] = None
    assert fake.backend.status(fake.assignment).state == "unknown"


def test_reservations_cover_every_element_and_restart(monkeypatch, tmp_path):
    fake = KitReplies(monkeypatch, tmp_path, "marlowe")
    fake.backend.client.profile = replace(fake.profile, billed=True)
    fake.job = replace(
        fake.job, count=2, restarts=1, authorized_core_hours=8, authorized_gpu_hours=2
    )
    assignment = replace(
        fake.assignment, admit=("a", "b"), shard={"slurm_array_count": 2}
    )
    result = fake.backend.submit(assignment)
    assert result.state == "not_submitted" and "reservation" in str(result.provenance)
    assert all(call[-1] == "--version" for call in fake.calls)
    reserved = {"billed": True, "core_hours": 8, "gpu_hours": 2}
    assignment = replace(assignment, provenance={"reserved_cost": reserved})
    fake.body = {
        "action": "submitted",
        "job_id": "42",
        "executor": "ssh",
        "site": "marlowe",
    }
    assert fake.backend.submit(assignment).state == "pending"
    fake.job = replace(fake.job, authorized_gpu_hours=1.9)
    result = fake.backend.submit(assignment)
    assert result.state == "not_submitted" and "bound" in str(result.provenance)


def test_an_array_size_other_than_the_frozen_shards_is_refused_before_dispatch(
    monkeypatch, tmp_path
):
    fake = KitReplies(monkeypatch, tmp_path)
    fake.body = {"action": "submitted", "job_id": "91"}
    for count, admit in ((2, ("m",)), (1, ("a", "b")), (3, ("a", "b"))):
        fake.job = replace(fake.job, count=count)
        assignment = replace(fake.assignment, admit=admit, shard={"slurm_array_count": 2})
        result = fake.backend.submit(assignment)
        assert result.state == "not_submitted"
        assert "Array size differs from the frozen shard" in str(result.provenance)
    assert all(call[-1] == "--version" for call in fake.calls)
    fake.job = replace(fake.job, count=2)
    assignment = replace(fake.assignment, admit=("a", "b"), shard={"slurm_array_count": 2})
    assert fake.backend.submit(assignment).state == "pending"


def test_an_assignment_for_another_site_never_reaches_the_kit(monkeypatch, tmp_path):
    fake = KitReplies(monkeypatch, tmp_path, "marlowe")
    fake.body = {"action": "submitted", "job_id": "91", "site": "marlowe"}
    foreign = replace(fake.assignment, site="sherlock")
    calls = len(fake.calls)
    for action in (fake.backend.submit, fake.backend.status, fake.backend.collect):
        with pytest.raises(ValueError, match="Assignment and Kit sites differ"):
            action(foreign)
    assert len(fake.calls) == calls
    assert fake.backend.submit(replace(foreign, site="marlowe")).state == "pending"


@pytest.mark.parametrize(
    "reserved",
    [
        {},
        {"core_hours": 1000, "gpu_hours": 1000},
        {"billed": False, "core_hours": 1000, "gpu_hours": 1000},
    ],
    ids=["no reservation", "ample hours without the billed flag", "unbilled reservation"],
)
def test_a_billed_site_needs_a_billed_coordinator_reservation(monkeypatch, tmp_path, reserved):
    fake = KitReplies(monkeypatch, tmp_path, "marlowe")
    fake.backend.client.profile = replace(fake.profile, billed=True)
    fake.job = replace(fake.job, authorized_core_hours=8, authorized_gpu_hours=2)
    fake.body = {"action": "submitted", "job_id": "42", "executor": "ssh", "site": "marlowe"}
    assignment = replace(fake.assignment, provenance={"reserved_cost": reserved})
    result = fake.backend.submit(assignment)
    assert result.state == "not_submitted" and "reservation" in str(result.provenance)
    assert all(call[-1] == "--version" for call in fake.calls)
    granted = {"billed": True, "core_hours": 8, "gpu_hours": 2}
    funded = replace(fake.assignment, provenance={"reserved_cost": granted})
    assert fake.backend.submit(funded).state == "pending"


def test_retryable_refusals_preserve_live_ownership(monkeypatch, tmp_path):
    fake = KitReplies(monkeypatch, tmp_path)
    fake.code = 3
    fake.body = {"error": "live"}
    assert fake.backend.submit(fake.assignment).state == "unknown"
    fake.body = {"action": "preflight", "job_submitted": False}
    assert fake.backend.submit(fake.assignment).state == "not_submitted"


def test_batch_status_resolves_tokens_in_the_returned_order(monkeypatch, tmp_path):
    fake = KitReplies(monkeypatch, tmp_path, "marlowe")
    fake.body = status_reply("failed")
    failed = fake.body["names"][0]
    failed["name"] = "shk.failed"
    pending = status_reply("live")["names"][0]
    pending.update(task="token2", name="shk.pending")
    pending["current"]["job_id"] = "51"
    fake.body["names"] = [pending, failed]
    fake.body["details"]["queue"].append({"name": "shk.pending", "comment": "token2"})
    result = fake.backend.status_many(
        [fake.assignment, replace(fake.assignment, token="token2")]
    )
    assert result["token1"].state == "terminal"
    assert (result["token2"].state, result["token2"].job_id) == ("pending", "51")
    assert fake.calls[-1].count("status") == 1


def test_staging_preserves_request_and_splits_members(monkeypatch, tmp_path):
    from dataclasses import asdict

    from protrelay.execution.worker import task_identity

    from protrelay.contracts import Artifact
    from protrelay.integrations.sherlock_kit import stage_workers

    fake = KitReplies(monkeypatch, tmp_path)
    source = tmp_path / "original.pdb.gz"
    source.write_bytes(b"coords")
    artifact = Artifact.from_path("structure", source)
    shard = {
        "schema_version": 2,
        "kind": "shard",
        "shard_id": "s",
        "tool": "ligandmpnn",
        "protocol": {},
        "members": [
            {"member_id": key, "spec": {"backbone": {"$artifact": "structure"}}}
            for key in ["a", "b", "c"]
        ],
        "inputs": [asdict(artifact)],
        "slurm_array_count": 2,
    }
    assignment = replace(
        fake.assignment,
        shard=shard,
        task_id=task_identity(shard),
        admit=("a", "b", "c"),
    )
    client = fake.client()
    seen = []

    def push(bundle, remote):
        seen.extend(
            json.loads(path.read_text())
            for path in sorted(bundle.glob("worker-*.json"))
        )
        assert (
            bundle / "inputs" / (artifact.sha256 + ".pdb.gz")
        ).read_bytes() == b"coords"
        assert remote == "/input/token1"
        return "e" * 64

    monkeypatch.setattr(client, "stage", push)
    staged = stage_workers(
        client,
        assignment,
        remote_inputs="/input",
        remote_outputs="/output",
        local_scratch=tmp_path,
    )
    assert [doc["admit"] for doc in seen] == [["a", "c"], ["b"]]
    assert all(task_identity(doc) == assignment.task_id for doc in seen)
    assert len(set(staged.output_dirs)) == 2
    assert staged.input_bundle == ("/input/token1", "e" * 64)

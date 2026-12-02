"""Connect durable coordinator attempts to one site's Kit CLI."""

from __future__ import annotations

import math
import re
import shlex
import time
from dataclasses import asdict
from datetime import datetime
from typing import Callable

from protrelay.contracts.attempts import Assignment, Observation, ObservationState

from .client import KitClient, KitError
from .jobs import Submission
from .returns import ReturnLocation, collect_returns, element_count


def _delay(reply: dict, hint_time: str | None = None) -> float:
    timings = [v for v in (reply.get("next_check_after"), hint_time) if v is not None]
    seconds = 60.0
    for value in timings:
        try:
            when = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if when.tzinfo is None:
                raise ValueError("timezone missing")
        except (ValueError, AttributeError) as exc:
            raise KitError(f"Malformed Kit status time: {value}") from exc
        seconds = max(seconds, math.ceil(when.timestamp() - time.time()))
    return seconds


class SlurmBackend:
    """Use the persisted unique token as both the Kit task and Slurm Comment.

    Implements ``protrelay.execution.backends.ExecutionBackend`` with the optional batched
    ``status_many`` and, once a return location is configured, ``collect``.
    """

    def __init__(
        self,
        client: KitClient,
        prepare: Callable[[Assignment], Submission],
        returns: ReturnLocation | None = None,
    ):
        self.client = client
        self.prepare = prepare
        self.returns = returns

    def collect(self, assignment: Assignment) -> dict:
        self._check_assignment(assignment)
        if self.returns is None:
            raise ValueError(
                "Configure a verified return destination or a campaign collector"
            )
        return collect_returns(self.client, assignment, self.returns)

    def _observe(self, state: ObservationState, reply: dict, **kwargs) -> Observation:
        return Observation(
            state=state,
            provenance={
                "kit": asdict(self.client.identity),
                "site": self.client.profile.site,
                "kit_project": str(self.client.profile.kit_project),
                "reply": reply,
            },
            **kwargs,
        )

    def _check_assignment(self, assignment: Assignment) -> None:
        if self.client.profile.site != assignment.site:
            raise ValueError("Assignment and Kit sites differ")

    def submit(self, assignment: Assignment) -> Observation:
        self._check_assignment(assignment)
        try:
            job = self.prepare(assignment)
            self._validate_cost(assignment, job)
            self.client.check_dependencies(job)
        except (ValueError, OSError, RuntimeError) as exc:
            return self._observe(
                "not_submitted", {"before_dispatch": str(exc)}, restartable=False
            )
        code, reply = self.client._request(assignment.token, job, dry_run=False)
        return self._submission_observation(assignment, code, reply)

    def _validate_cost(self, assignment: Assignment, job: Submission):
        if job.count != element_count(assignment):
            raise ValueError("Array size differs from the frozen shard")
        if self.client.profile.billed:
            reserve = assignment.provenance.get("reserved_cost", {})
            hours = job.count * job.minutes * (1 + job.restarts) / 60
            if not reserve.get("billed") or any(
                not math.isfinite(reserve.get(unit, -1))
                or amount > reserve.get(unit, -1)
                for unit, amount in (
                    ("core_hours", hours * job.cpus),
                    ("gpu_hours", hours * job.gpus),
                )
            ):
                raise ValueError(
                    "Billed assignment exceeds the coordinator reservation"
                )
        job.check_budget(self.client.profile)

    def _submission_observation(self, assignment: Assignment, code: int, reply: dict):
        action = reply.get("action")
        if code == 5 and action == "unknown":
            # Validate the hint and save its deadline. Reconstruct the scoped read
            # with argv rather than passing Kit output to a shell.
            hint = reply.get("next", "")
            match = re.fullmatch(r"(.+) \(not before ([^()]+)\)", hint)
            if not match:
                raise KitError(f"Malformed unknown-submission hint: {hint}")
            argv = shlex.split(match[1])
            self._validate_hint(assignment, argv)
            return self._observe(
                "unknown", reply, next=hint, check_after=_delay(reply, match[2])
            )
        if code == 0 and reply["ok"] and action == "submitted":
            job_id = str(reply.get("job_id", ""))
            if not re.fullmatch(r"[1-9][0-9]*", job_id):
                raise KitError("Submit reply lacks a positive base job id")
            return self._observe(
                "pending", reply, job_id=job_id, check_after=_delay(reply)
            )
        if code in {1, 2, 3, 4} and not reply["ok"]:
            # A duplicate guard can indicate a live job from an earlier lost reply.
            if reply.get("error") in {"live", "finished", "done", "failed"}:
                return self._observe("unknown", reply, check_after=_delay(reply))
            return self._observe("not_submitted", reply, restartable=False)
        raise KitError(f"Unexpected submit response (exit {code}): {reply}")

    def _validate_hint(self, assignment: Assignment, argv: list[str]) -> None:
        if "status" not in argv or not argv or argv[0] != "shk":
            raise KitError("Kit hint does not identify a status read")
        status = argv.index("status")
        if argv[status + 1 :] != [
            "--task",
            assignment.token,
            "--campaign",
            "protrelay",
        ]:
            raise KitError("Kit hint identifies a different task")
        flags = argv[1:status]
        if len(flags) % 2:
            raise KitError("Unexpected global options in Kit hint")
        options = dict(zip(flags[::2], flags[1::2]))
        if (
            options.get("--site", "sherlock") != assignment.site
            or options.get("--project-dir") != str(self.client.profile.kit_project)
            or options.get("--executor") != "ssh"
        ):
            raise KitError("Kit hint identifies a different execution context")

    def status(self, assignment: Assignment) -> Observation:
        return self.status_many([assignment])[assignment.token]

    def status_many(self, assignments: list[Assignment]) -> dict[str, Observation]:
        """Read due tasks for one site together, matching unordered replies by token."""
        if not assignments:
            return {}
        args = ["status"]
        for assignment in assignments:
            self._check_assignment(assignment)
            if assignment.check_at > time.time():
                raise KitError("The persisted next-check deadline has not arrived")
            args.extend(["--task", assignment.token])
        code, reply = self.client._call(*args, "--campaign", "protrelay", "--details")
        delay = _delay(reply)
        if code != 0 or not reply["ok"]:
            return {
                a.token: self._observe(
                    "unknown", reply, job_id=a.job_id, check_after=delay
                )
                for a in assignments
            }
        names = reply.get("names")
        if not isinstance(names, list) or not all(
            isinstance(row, dict) for row in names
        ):
            raise KitError("Malformed Kit status list")
        by_token = {row.get("task"): row for row in names}
        if (
            len(by_token) != len(names)
            or set(by_token) != {a.token for a in assignments}
            or any(row.get("campaign") != "protrelay" for row in names)
        ):
            raise KitError("Status reply identifies different tasks")
        return {
            a.token: self._status(a, by_token[a.token], reply, delay)
            for a in assignments
        }

    def _status(
        self, assignment: Assignment, name: dict, reply: dict, delay: float
    ) -> Observation:
        expected_count = element_count(assignment)

        def unresolved():
            return self._observe(
                "unknown", reply, job_id=assignment.job_id, check_after=delay
            )

        if reply.get("truncated") is not False or name.get("history") != []:
            return unresolved()
        current = name.get("current")
        if not current:  # A lost reply can predate the accounting row.
            return unresolved()
        job_id = str(current.get("job_id", ""))
        if not re.fullmatch(r"[1-9][0-9]*", job_id) or assignment.job_id not in (
            None,
            job_id,
        ):
            return unresolved()
        details = reply.get("details", {})
        queue = [
            row
            for row in details.get("queue", [])
            if row.get("name") == name.get("name")
        ]
        control = [
            row
            for row in details.get("jobs", [])
            if row.get("name") == name.get("name")
        ]
        if current.get("anomalies") != [] or any(
            row.get("comment") not in (None, "", assignment.token)
            for row in queue + control
        ):
            return unresolved()
        tasks = current.get("tasks", {})
        state = name.get("state")
        if state == "live":
            return self._observe(
                "running" if tasks.get("running", 0) else "pending",
                reply,
                job_id=job_id,
                check_after=delay,
            )
        if (
            state in {"failed", "done"}
            and details.get("complete") is True
            and isinstance(details.get("queue"), list)
            and not queue
            and current.get("cost", {}).get("final") is True
            and tasks.get("count") == expected_count
            and tasks.get("missing") == 0
            and tasks.get("pending") == 0
            and tasks.get("running") == 0
            and tasks.get("completed", -1) + tasks.get("failed", -1) == expected_count
        ):
            return self._observe("terminal", reply, job_id=job_id, restartable=False)
        return unresolved()

"""Join verified array-element return bundles."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath

from protrelay.contracts import identity, wire
from protrelay.execution.checkpoints import checkpoint_return as checkpoint_return
from protrelay.execution.checkpoints import object_locator
from protrelay.contracts.attempts import Assignment
from protrelay.pipeline import view_result
from protrelay.pipeline.manifests import worker_results

from .client import KitClient, KitRefusal


def element_count(assignment: Assignment) -> int:
    requested = assignment.shard.get("slurm_array_count", 1)
    if type(requested) is not int or requested < 1 or not assignment.admit:
        raise ValueError("Expected a positive array size and unfinished members")
    if "unit_spec" in assignment.shard and requested > 1:
        raise ValueError("A native replay unit belongs to one worker")
    return min(requested, len(assignment.admit))


@dataclass(frozen=True)
class ReturnLocation:
    """Attempt-specific site export root and verified workstation destination."""

    remote_root: str
    local_root: Path

    def dirs(self, assignment: Assignment):
        if not PurePosixPath(self.remote_root).is_absolute():
            raise ValueError("Expected an absolute return root")
        for index in range(element_count(assignment)):
            subpath = PurePosixPath(assignment.token) / f"element-{index}"
            yield (
                str(PurePosixPath(self.remote_root) / subpath),
                self.local_root / subpath,
            )


def _never_started(assignment: Assignment, index: int, count: int) -> bool:
    reply = assignment.provenance.get("reply", {})
    details = reply.get("details", {})
    if not assignment.job_id or details.get("complete") is not True:
        return False
    job = assignment.job_id if count == 1 else f"{assignment.job_id}_{index}"
    rows = [r for r in details.get("accounting", []) if r.get("job_id") == job]
    return bool(rows) and all(
        r.get("state", "").split(" ")[0] == "CANCELLED"
        and r.get("allocated_cpus") == 0
        and r.get("elapsed_seconds") == 0
        and "started_at" in r
        and r["started_at"] is None
        for r in rows
    )


def collect_returns(
    client: KitClient,
    assignment: Assignment,
    location: ReturnLocation,
    *,
    views: Path | None = None,
) -> dict:
    """Pull every array snapshot, verify local bytes and combine disjoint rows.

    Returned artifacts are the pulled ``objects/<sha256>`` files, which carry no suffix.
    When ``views`` names a directory each is replaced by a suffixed view of the same bytes
    (same role, same digest) that tools can read.
    """
    head = {
        "schema_version": 1,
        "attempt": assignment.token,
        "task_id": assignment.task_id,
        "shard_id": assignment.shard_id,
        "protocol_id": identity(assignment.shard["protocol"]),
    }
    rows = []
    count = element_count(assignment)
    for index, (remote, local) in enumerate(location.dirs(assignment)):
        local.parent.mkdir(parents=True, exist_ok=True)
        try:
            receipt = client.pull(remote, local)
        except KitRefusal as exc:
            if exc.reply.get("error") == "manifest_unavailable" and _never_started(
                assignment, index, count
            ):
                continue
            raise
        allowed = {digest: local / name for name, digest in receipt["files"].items()}
        if "return.json" not in receipt["files"]:
            raise ValueError("Kit payload lacks return.json")
        # One read of the bytes serves the digest check, the locator checks and the results.
        data = (local / "return.json").read_bytes()
        if hashlib.sha256(data).hexdigest() != receipt["files"]["return.json"]:
            raise ValueError("return.json differs from the digest the transfer verified")
        document = wire.loads(data, "worker_result", refusal="Unsupported worker result schema")
        for row in document["results"]:
            if "artifacts" not in row:
                raise ValueError("A returned member lacks its artifact list")
            for art in row["artifacts"]:
                name = object_locator(art["sha256"])
                if art["path"] != name or receipt["files"].get(name) != art["sha256"]:
                    raise ValueError("Artifact outside the verified return payload")
        provenance, results = worker_results(document, relocated=allowed)
        if {"schema_version": 1, **provenance} != head:
            raise ValueError("Unexpected returned assignment")
        admitted = set(assignment.admit[index::count])
        for result in results:
            if (
                result.member_id not in admitted
                or result.tool != assignment.shard["tool"]
            ):
                raise ValueError("Returned member was owned by another element or tool")
            if views is not None:
                result = view_result(result, views).result
            rows.append(asdict(result))
    return head | {"results": rows}

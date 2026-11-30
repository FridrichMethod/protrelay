"""Publish compact return checkpoints and join verified array-element bundles."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath

from protrelay.execution.coordinator import Assignment
from protrelay.pipeline import read_worker_results

from protrelay.contracts import Artifact, file_digest, identity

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


def _object(source: Artifact, store: Path) -> Path:
    """Keep a verified independent copy; hard-link it into successive checkpoints."""
    if len(source.sha256) != 64 or any(
        c not in "abcdef0123456789" for c in source.sha256
    ):
        raise ValueError("Malformed return artifact identity")
    path = store / source.sha256
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=store, delete=False) as handle:
            pending = Path(handle.name)
        try:
            shutil.copyfile(source.verify(), pending)
            if file_digest(pending) != source.sha256:
                raise ValueError("Artifact changed while exporting")
            try:
                os.link(pending, path)
            except FileExistsError:
                pass
        finally:
            pending.unlink(missing_ok=True)
    if file_digest(path) != source.sha256:
        raise ValueError("Cached transfer object changed")
    return path


def checkpoint_return(
    envelope: dict, config: dict, *, derived: dict[str, list[Artifact]] | None = None
):
    """Publish a consistent Kit bundle with explicit roles and optional site scores.

    The destination is a symlink to a complete immutable snapshot. A killed job
    leaves the last complete one readable. Snapshots share content-addressed data.
    """
    destination = Path(config["directory"])
    roles = config["roles"]
    if not destination.is_absolute() or not isinstance(roles, list):
        raise ValueError("Require absolute export directory and explicit output roles")
    if destination.exists() and not destination.is_symlink():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    depot = destination.with_name("." + destination.name + "-checkpoints")
    objects = depot / "objects"
    objects.mkdir(parents=True, exist_ok=True)
    retained = {}
    records = []
    derived = derived or {}
    for row in envelope["results"]:
        member = row["member_id"]
        artifacts = [
            Artifact(**art) for art in row["artifacts"] if art["role"] in roles
        ]
        artifacts += derived.get(member, [])
        metadata = dict(row["metadata"])
        # Keep raw signal identities and site locators available for future reevaluation.
        metadata["native_files"] = row["artifacts"]
        state = row["state"]
        if (
            state == "complete"
            and config.get("requires_score")
            and not derived.get(member)
        ):
            state = "failed"
            metadata["return_error"] = "Site score unavailable"
        files = []
        for artifact in artifacts:
            object_path = _object(artifact, objects)
            retained[artifact.sha256] = object_path
            files.append(asdict(artifact) | {"path": "objects/" + artifact.sha256})
        records.append(row | {"artifacts": files, "metadata": metadata, "state": state})
    if derived.keys() - {row["member_id"] for row in records}:
        raise ValueError("Site score belongs to an unexpected worker member")
    document = envelope | {"results": records}
    snapshot = depot / identity(document)
    if not snapshot.exists():
        with tempfile.TemporaryDirectory(dir=depot) as scratch:
            stage = Path(scratch) / "bundle"
            stage.mkdir()
            blob = stage / "objects"
            blob.mkdir()
            hashes = {}
            for digest, path in retained.items():
                os.link(path, blob / digest)
                hashes["objects/" + digest] = digest
            result = stage / "return.json"
            result.write_text(
                json.dumps(document, sort_keys=True, allow_nan=False) + "\n"
            )
            hashes["return.json"] = file_digest(result)
            (stage / "SHA256SUMS").write_text(
                "".join(
                    f"{digest}  {name}\n" for name, digest in sorted(hashes.items())
                )
            )
            os.rename(stage, snapshot)
    pointer = destination.with_name(f".{destination.name}-{uuid.uuid4().hex}")
    pointer.symlink_to(snapshot.relative_to(destination.parent))
    try:
        os.replace(pointer, destination)
    finally:
        pointer.unlink(missing_ok=True)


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
    client: KitClient, assignment: Assignment, location: ReturnLocation
) -> dict:
    """Pull every array snapshot, verify local bytes and combine disjoint rows."""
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
        data = json.loads((local / "return.json").read_bytes())
        for row in data["results"]:
            for art in row["artifacts"]:
                name = "objects/" + art["sha256"]
                if art["path"] != name or receipt["files"].get(name) != art["sha256"]:
                    raise ValueError("Artifact outside the verified return payload")
        provenance, results = read_worker_results(
            local / "return.json", relocated=allowed
        )
        if {"schema_version": 1, **provenance} != head:
            raise ValueError("Unexpected returned assignment")
        admitted = set(assignment.admit[index::count])
        for result in results:
            if (
                result.member_id not in admitted
                or result.tool != assignment.shard["tool"]
            ):
                raise ValueError("Returned member was owned by another element or tool")
            rows.append(asdict(result))
    return head | {"results": rows}

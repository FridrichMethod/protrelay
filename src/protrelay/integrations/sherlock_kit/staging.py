"""Bind a coordinator assignment to receipts and worker paths at a remote site."""

from __future__ import annotations

import json
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from protrelay.contracts import Artifact, file_digest, wire
from protrelay.contracts.attempts import Assignment
from protrelay.execution.protocol import bind_shard, shard_identity
from protrelay.execution.worker import members_of

from .client import KitClient
from .returns import ReturnLocation, element_count


@dataclass(frozen=True)
class StagedWorkers:
    input_bundle: tuple[str, str]
    manifests: list[str]
    output_dirs: list[str]


def _stage_inputs(shard: dict, bundle: Path, remote_root: PurePosixPath) -> list[dict]:
    """Copy verified input bytes and prove native document links survive relocation."""
    _, slots = bind_shard(shard, strict=True)
    linked = {
        role
        for slot in slots
        if "document" in slot
        for role in (slot["document"], slot["role"])
    }
    sources = {
        entry["role"]: Path(os.path.abspath(Artifact(**entry).verify()))
        for entry in shard.get("inputs", [])
    }
    # Preserve a shared namespace for files named inside unchanged native documents.
    # Absolute, normalized locators keep the native filenames even for symlinked files.
    if linked:
        ancestor = Path(os.path.commonpath([sources[role].parent for role in linked]))

    local_inputs, remote_inputs = [], []
    for entry in shard.get("inputs", []):
        role, digest = entry["role"], entry["sha256"]
        if role in linked:
            relative = Path("inputs/native") / sources[role].relative_to(ancestor)
        else:
            relative = Path("inputs") / (digest + "".join(sources[role].suffixes))
        target = bundle / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(sources[role], target)
        if file_digest(target) != digest:
            raise ValueError(f"Input changed while staging {role}")
        local_inputs.append(entry | {"path": str(target)})
        remote_inputs.append(entry | {"path": str(remote_root / relative)})

    if linked:
        # A literal absolute reference may point back into the source installation.
        # Only the files and locators in the assembled transfer may satisfy the reader.
        try:
            _, staged_slots = bind_shard(shard | {"inputs": local_inputs}, strict=True)
            if staged_slots != slots:
                raise ValueError("A native reference changed its declared input role")
        except ValueError as error:
            raise ValueError(
                f"Native document inputs cannot be relocated: {error}. "
                "Use relative references supported by the tool, or an inline specification "
                'with {"$artifact": role} for the file slot.'
            ) from error
    return remote_inputs


def stage_workers(
    client: KitClient,
    assignment: Assignment,
    *,
    remote_inputs: str,
    remote_outputs: str,
    local_scratch: Path,
    returns: ReturnLocation | None = None,
    roles: list[str] | None = None,
    requires_score: bool = False,
) -> StagedWorkers:
    """Push declared inputs and worker documents as one checksummed attempt bundle."""
    if client.profile.site != assignment.site:
        raise ValueError("Stage an assignment to its recorded site")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", assignment.token):
        raise ValueError("Invalid staging token")
    for path in (remote_inputs, remote_outputs):
        if not PurePosixPath(path).is_absolute() or ".." in PurePosixPath(path).parts:
            raise ValueError("Absolute deployment paths are required")
    root = PurePosixPath(remote_inputs) / assignment.token
    output_root = PurePosixPath(remote_outputs) / assignment.token
    count = element_count(assignment)
    export_dirs = list(returns.dirs(assignment)) if returns else []
    if returns is not None and roles is None:
        raise ValueError("Select the artifact roles to return")
    docs = []
    outputs = []
    with TemporaryDirectory(dir=local_scratch) as tmp:
        bundle = Path(tmp)
        members_of(assignment.shard)
        inputs = _stage_inputs(assignment.shard, bundle, root)
        for i in range(count):
            output = output_root / f"element-{i}"
            document = assignment.worker_document() | {
                "inputs": inputs,
                "admit": list(assignment.admit[i::count]),
                "output_dir": str(output),
            }
            if returns is not None:
                document["return_checkpoint"] = {
                    "directory": export_dirs[i][0],
                    "roles": roles,
                    "requires_score": requires_score,
                }
            wire.check(document, "shard")
            if shard_identity(document) != assignment.task_id:
                raise ValueError("Staging changed the frozen scientific request")
            filename = f"worker-{i}.json"
            (bundle / filename).write_text(
                json.dumps(document, sort_keys=True, allow_nan=False)
            )
            docs.append(str(root / filename))
            outputs.append(str(output / assignment.token))
        digest = client.stage(bundle, str(root))
    return StagedWorkers((str(root), digest), docs, outputs)

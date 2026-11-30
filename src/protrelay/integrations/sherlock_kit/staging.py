"""Bind a coordinator assignment to receipts and worker paths at a remote site."""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from protrelay.execution.coordinator import Assignment
from protrelay.execution.worker import task_identity

from protrelay.contracts import Artifact, file_digest

from .client import KitClient
from .returns import ReturnLocation, element_count


@dataclass(frozen=True)
class StagedWorkers:
    input_bundle: tuple[str, str]
    manifests: list[str]
    output_dirs: list[str]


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
        (bundle / "inputs").mkdir()
        inputs = []
        for data in assignment.shard.get("inputs", []):
            art = Artifact(**data)
            source = art.verify()
            # Preserve native format suffixes; use identity for collision-free staging.
            name = art.sha256 + "".join(source.suffixes)
            target = bundle / "inputs" / name
            if not target.exists():
                shutil.copyfile(source, target)
            if file_digest(target) != art.sha256:
                raise ValueError(f"Input changed while staging {art.role}")
            inputs.append(data | {"path": str(root / "inputs" / name)})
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
            if task_identity(document) != assignment.task_id:
                raise ValueError("Staging changed the frozen scientific request")
            filename = f"worker-{i}.json"
            (bundle / filename).write_text(
                json.dumps(document, sort_keys=True, allow_nan=False)
            )
            docs.append(str(root / filename))
            outputs.append(str(output / assignment.token))
        digest = client.stage(bundle, str(root))
    return StagedWorkers((str(root), digest), docs, outputs)

"""Portable submission data and the shared worker entry in Slurm batch scripts."""

from __future__ import annotations

import json
import math
import re
import shlex
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Never


@dataclass(frozen=True)
class SiteProfile:
    site: str
    kit_project: Path
    partition: str
    billed: bool
    requeue: bool
    runtime_bindings: Path

    @classmethod
    def load(cls, path: Path, *, project_dir: Path | None = None) -> SiteProfile:
        path = Path(path)
        data = json.loads(path.read_text())
        for key in ("billed", "requeue"):
            if type(data[key]) is not bool:
                raise ValueError(f"Expected a boolean for {key}")
        return cls(
            site=data["site"],
            kit_project=Path(
                project_dir or path.parent / data["kit_project"]
            ).resolve(),
            partition=data["partition"],
            billed=data["billed"],
            requeue=data["requeue"],
            runtime_bindings=(path.parent / data["runtime_bindings"]).resolve(),
        )

    @classmethod
    def example(cls, site: str, **kwargs) -> Never:
        """Direct callers of the packaged examples to a project-owned profile."""
        if site not in ("marlowe", "sherlock"):
            raise ValueError(f"No example profile for {site}")
        raise ValueError(
            f"Copy examples/sherlock-kit/{site}/ from the ProtRelay source repository. "
            "Load your copy with SiteProfile.load(Path('/path/to/profile.json')) or run "
            "protrelay sherlock-kit dry-run /path/to/profile.json --shk /path/to/shk."
        )


@dataclass(frozen=True)
class Submission:
    """A finite resource request, one disjoint worker manifest per array element."""

    script: Path
    minutes: int
    cpus: int
    memory: str
    gpus: int = 0
    count: int = 1
    throttle: int | None = None
    restarts: int = 0
    authorized_core_hours: float = 0
    authorized_gpu_hours: float = 0
    constraint: str | None = None
    prefer: str | None = None
    after_ok: tuple[str, ...] = ()
    after_corr: tuple[str, ...] = ()

    def __post_init__(self):
        for name, minimum in (
            ("cpus", 1),
            ("minutes", 1),
            ("gpus", 0),
            ("count", 1),
            ("restarts", 0),
        ):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"Invalid {name}")
        if self.throttle is not None and (
            type(self.throttle) is not int
            or not 1 <= self.throttle <= self.count
            or self.count == 1
        ):
            raise ValueError("Invalid array throttle")
        for name, pattern in (
            ("after_ok", r"[1-9][0-9]*(?:_[0-9]+)?"),
            ("after_corr", r"[1-9][0-9]*"),
        ):
            ids = getattr(self, name)
            if not isinstance(ids, (tuple, list)) or any(
                not isinstance(job_id, str) or not re.fullmatch(pattern, job_id) for job_id in ids
            ):
                raise ValueError(f"Invalid {name} job IDs")
            object.__setattr__(self, name, tuple(ids))
        for bound in (self.authorized_core_hours, self.authorized_gpu_hours):
            if isinstance(bound, bool) or not math.isfinite(bound) or bound < 0:
                raise ValueError("Expected finite nonnegative authorization bounds")

    def check_budget(self, profile: SiteProfile) -> None:
        hours = (1 + self.restarts) * self.count * self.minutes / 60
        if profile.billed and (
            hours * self.cpus > self.authorized_core_hours
            or hours * self.gpus > self.authorized_gpu_hours
        ):
            raise ValueError(
                "The request exceeds the authorized CPU-hour or GPU-hour bound"
            )


def render_worker_script(
    worker: str,
    manifests: list[str],
    *,
    restarts: int = 0,
    input_bundle: tuple[str, str] | None = None,
    returns: list[str] | None = None,
    remote_kit: str | None = None,
    site: str | None = None,
    score_commands: list[list[str]] | None = None,
) -> str:
    """Render absolute, shell-quoted paths and an optional staged input manifest check."""
    if not manifests or len(set(manifests)) != len(manifests):
        raise ValueError("Supply one distinct manifest per array element")
    if not all(PurePosixPath(p).is_absolute() for p in (worker, *manifests)):
        raise ValueError("Deployment paths must be absolute")
    if type(restarts) is not int or restarts < 0:
        raise ValueError("Invalid restart limit")
    lines = ["#!/bin/bash", "set -euo pipefail"]
    lines.append(f"if (( ${{SLURM_RESTART_COUNT:-0}} > {restarts} )); then exit 75; fi")
    if input_bundle is not None:
        directory, digest = input_bundle
        if not PurePosixPath(directory).is_absolute() or not re.fullmatch(
            r"[a-f0-9]{64}", digest
        ):
            raise ValueError("Expected staged input directory and SHA256SUMS digest")
        lines.extend(
            [
                f"(cd -- {shlex.quote(directory)}",
                f" echo '{digest}  SHA256SUMS' | sha256sum -c --status",
                " sha256sum -c --status SHA256SUMS)",
            ]
        )
    if returns is not None:
        if (
            not site
            or not remote_kit
            or not PurePosixPath(remote_kit).is_absolute()
            or len(returns) != len(manifests)
            or len(set(returns)) != len(returns)
            or not all(PurePosixPath(path).is_absolute() for path in returns)
        ):
            raise ValueError(
                "Provide a distinct export directory per worker, a site and absolute Kit"
            )
    if score_commands is not None and (
        len(score_commands) != len(manifests)
        or any(
            not command or not PurePosixPath(command[0]).is_absolute()
            for command in score_commands
        )
    ):
        raise ValueError(
            "Provide a site-scoring argv per worker with an absolute executable"
        )
    lines.append('case "${SLURM_ARRAY_TASK_ID:-0}" in')
    for index, path in enumerate(manifests):
        export = f" output={shlex.quote(returns[index])}" if returns is not None else ""
        score = (
            f" score=({shlex.join(score_commands[index])})"
            if score_commands is not None
            else ""
        )
        lines.append(f"{index}) shard={shlex.quote(path)}{export}{score} ;;")
    lines.extend(["*) exit 64 ;;", "esac"])
    worker_command = f'{shlex.quote(worker)} worker "$shard"'
    if score_commands is None and returns is None:
        lines.append("exec " + worker_command)
    else:
        lines.append(worker_command)
        if score_commands is not None:
            lines.append('"${score[@]}"')
        if returns is not None:
            lines.append(
                f'exec {shlex.quote(remote_kit)} --site {shlex.quote(site)} manifest "$output"'
            )
    return "\n".join(lines) + "\n"

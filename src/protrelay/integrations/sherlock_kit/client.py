"""Versioned interface to the public sherlock-kit executable."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path

from protrelay.contracts import file_digest, wire

from .jobs import SiteProfile, Submission

MINIMUM_VERSION = (0, 13, 0)


class KitError(RuntimeError):
    """Unexpected CLI output, version, or refusal."""


class KitRefusal(KitError):
    def __init__(self, code: int, reply: dict):
        self.code = code
        self.reply = reply
        super().__init__(f"Kit exit {code}: {reply}")


class UnsupportedSchema(KitError):
    """The caller must upgrade its response reader."""


@dataclass(frozen=True)
class KitIdentity:
    executable: str
    version: str
    source: str
    version_line: str


def _default_executable() -> str:
    if override := os.environ.get("SHK"):
        return override
    # Calling an environment's console script directly does not activate its PATH.
    if sys.prefix != sys.base_prefix or (Path(sys.prefix) / "conda-meta").is_dir():
        local = Path(sysconfig.get_path("scripts")) / "shk"
        if local.is_file():
            return str(local)
    return "shk"


class KitClient:
    """One external Kit executable and a single configured site."""

    def __init__(self, profile: SiteProfile, executable: str | Path | None = None):
        self.profile = profile
        if executable is None:
            executable = _default_executable()
        path = shutil.which(os.fspath(executable))
        if not path:
            raise KitError(
                f"Unable to resolve Kit executable {executable}. Install shk or set --shk."
            )
        # Keep the probed installation if a shared launcher link changes mid-run.
        self.executable = str(Path(path).resolve(strict=True))
        result = subprocess.run(
            [self.executable, "--version"], capture_output=True, text=True, check=False
        )
        if result.returncode:
            detail = result.stderr.strip() or result.stdout.strip() or "no output"
            raise KitError(f"{self.executable} --version failed (exit {result.returncode}): {detail}")
        line = result.stdout.strip()
        match = re.fullmatch(r"sherlock-kit (\d+\.\d+(?:\.\d+)?) \(([^\n]+)\)", line)
        if not match:
            raise KitError(f"Unrecognized Kit release: {line}")
        version, source = match.groups()
        release = tuple(map(int, version.split(".")))
        if (*release, 0)[:3] < MINIMUM_VERSION:
            raise KitError(f"Slurm dispatch requires sherlock-kit>=0.13, found {line}")
        self.identity = KitIdentity(self.executable, version, source, line)

    def _call(self, *argv: str) -> tuple[int, dict]:
        command = [
            self.executable,
            "--site",
            self.profile.site,
            "--project-dir",
            str(self.profile.kit_project),
            *argv,
        ]
        # Kit owns the transport deadlines. Killing it early can lose a submit reply.
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        try:
            data = json.loads(result.stdout)
        except ValueError as exc:
            raise KitError(
                f"Invalid Kit reply (exit {result.returncode}): {result.stderr.strip()}"
            ) from exc
        if (
            not isinstance(data, dict)
            or type(data.get("schema_version")) is not int
            or data["schema_version"] != 1
        ):
            raise UnsupportedSchema(
                f"Unsupported sherlock-kit response schema: {data!r}"
            )
        if type(data.get("ok")) is not bool:
            raise KitError("Kit reply lacks boolean ok")
        if "executor" in data and data.get("site", "sherlock") != self.profile.site:
            raise KitError(f"Reply is from a different site than {self.profile.site}")
        return result.returncode, data

    @staticmethod
    def _success(result: tuple[int, dict], *actions: str) -> dict:
        code, data = result
        if code != 0 or not data["ok"] or data.get("action") not in actions:
            raise KitRefusal(code, data)
        return data

    @cached_property
    def _supports_after_corr(self) -> bool:
        result = subprocess.run(
            [self.executable, "submit", "--help"], capture_output=True, text=True, check=False
        )
        if result.returncode:
            raise KitError(f"Unable to read submit options from {self.executable}")
        return any(word.rstrip(",") == "--after-corr" for word in result.stdout.split())

    def check_dependencies(self, job: Submission) -> None:
        """Check optional Kit flags locally before dispatching a dependent job."""
        if job.after_corr and not self._supports_after_corr:
            raise KitError(f"{self.executable} submit does not support --after-corr")

    def _request(
        self, task: str, job: Submission, *, dry_run: bool
    ) -> tuple[int, dict]:
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,127}", task):
            raise ValueError("Invalid submission token")
        if not dry_run:
            job.check_budget(self.profile)
        args = [
            "submit",
            "--task",
            task,
            "--campaign",
            "protrelay",
            "--submission-token",
            task,
            "--script",
            str(Path(job.script).resolve()),
            "--partition",
            self.profile.partition,
            "--cpus",
            str(job.cpus),
            "--gpus",
            str(job.gpus),
            "--mem",
            job.memory,
            "--time",
            f"{job.minutes}m",
            "--requeue" if self.profile.requeue else "--no-requeue",
        ]
        if job.count > 1:
            args.extend(
                [
                    "--array",
                    str(job.count) + (f"%{job.throttle}" if job.throttle else ""),
                ]
            )
        for key in ("constraint", "prefer"):
            value = getattr(job, key)
            if value:
                args.extend([f"--{key}", value])
        if job.after_ok:
            args.extend(["--after-ok", *job.after_ok])
        if job.after_corr:
            args.extend(["--after-corr", *job.after_corr])
        if dry_run:
            args.append("--dry-run")
        return self._call(*args)

    def dry_run(self, task: str, job: Submission) -> dict:
        self.check_dependencies(job)
        data = self._success(self._request(task, job, dry_run=True), "dry_run")
        spec = data.get("spec", {})
        if (
            spec.get("submission_token") != task
            or spec.get("task") != task
            or not data.get("argv")
        ):
            raise KitError("Dry run does not identify the requested task")
        return {"kit": asdict(self.identity), "site": self.profile.site, "reply": data}

    def capacity(self, job: Submission) -> dict:
        """Read one union snapshot for the requested shape across listed partitions."""
        args = ["resources", "--summary", "--by", "sku"]
        for partition in self.profile.partition.split(","):
            args.extend(["--partition", partition])
        args.extend(
            ["--shape", f"worker:cpus={job.cpus},mem={job.memory},gpus={job.gpus}"]
        )
        code, reply = self._call(*args)
        slots = reply.get("summary", {}).get("union", {}).get("slots", {})
        if (
            code != 0
            or not reply["ok"]
            or "worker" not in slots
            or "queried_at" not in reply
        ):
            raise KitError(f"Unexpected capacity snapshot (exit {code}): {reply}")
        return reply

    def stage(self, local: Path, remote: str) -> str:
        """Write SHA256SUMS in a dedicated input tree and push it; return its digest."""
        local = Path(local).resolve()
        manifest = self._success(self._call("manifest", str(local)), "manifest_written")
        if manifest.get("skipped") != [] or not manifest.get("files"):
            raise KitError("Staging expects regular input files")
        digest = file_digest(local / "SHA256SUMS")
        if manifest.get("sha256") != digest:
            raise KitError("Staged manifest changed")
        pushed = self._success(self._call("push", str(local), remote), "pushed")
        if pushed.get("remote") != remote or pushed.get("local") != str(local):
            raise KitError("Push receipt does not identify the selected input bundle")
        return digest

    def pull(self, remote: str, local: Path, *, validator: str | None = None) -> dict:
        """Pull a manifest-selected export and reverify the local bytes on reuse."""
        local = Path(local).absolute()
        args = ["pull", remote, str(local)]
        if validator:
            args.extend(["--validate", validator])
        reply = self._success(self._call(*args), "pulled", "already_present")
        digest = reply.get("manifest_sha256")
        contract = reply.get("payload_contract", {})
        if (
            reply.get("local") != str(local)
            or contract.get("version") != 1
            or contract.get("verified_against") != "SHA256SUMS"
            or not isinstance(digest, str)
            or not re.fullmatch("[a-f0-9]{64}", digest)
            or not local.is_dir()
            or local.is_symlink()
        ):
            raise KitError("Unexpected Kit transfer contract")
        payload = {}
        for path in local.rglob("*"):
            if path.is_symlink() or not (path.is_dir() or path.is_file()):
                raise KitError(f"Unexpected entry in returned payload: {path}")
            if path.is_file():
                payload[path.relative_to(local).as_posix()] = file_digest(path)
        record = {"remote": remote, "manifest_sha256": digest, "files": payload}
        receipt = local.with_name(f".{local.name}.protrelay-digests.json")
        if reply["action"] == "already_present":
            if (
                not receipt.is_file()
                or wire.parse(receipt.read_text(), "payload receipt") != record
            ):
                raise KitError(
                    "Local payload cannot be reverified; pull into a fresh destination"
                )
        else:
            if reply.get("remote") != remote or reply.get("files") != len(payload):
                raise KitError("Promoted payload differs from the Kit transfer receipt")
            with tempfile.NamedTemporaryFile(
                mode="w", dir=local.parent, delete=False
            ) as stream:
                json.dump(record, stream, sort_keys=True)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(stream.name, receipt)
        return record

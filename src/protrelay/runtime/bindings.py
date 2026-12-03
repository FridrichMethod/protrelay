"""Explicit host bindings for already deployed executables and model assets."""

from __future__ import annotations

import json
import os
import re
import subprocess
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from protrelay.contracts import file_digest

from .deployment import Deployment


@lru_cache(maxsize=1024)
def _observed_digest(path: Path, stamp: tuple[int, ...]) -> str:
    digest = file_digest(path)
    if stamp != _stamp(path):
        raise ValueError(f"File changed during verification: {path}")
    return digest


def _stamp(path: Path) -> tuple[int, ...]:
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def observed_digest(path: Path) -> str:
    resolved = path.resolve(strict=True)
    return _observed_digest(resolved, _stamp(resolved))


@dataclass(frozen=True)
class Mount:
    host: str
    guest: str
    writable: bool = False
    host_sha256: str | None = None

    def __post_init__(self):
        for path in (self.host, self.guest):
            if (
                not Path(path).is_absolute()
                or ".." in Path(path).parts
                or any(c in path for c in (",", ":"))
            ):
                raise ValueError(f"Invalid bind path: {path}")
        if type(self.writable) is not bool:
            raise ValueError("writable must be boolean")


@dataclass(frozen=True)
class Binding:
    kind: str
    entrypoint: str
    prefix: str | None = None
    image: str | None = None
    image_sha256: str | None = None
    apptainer: str = "apptainer"
    mounts: tuple[Mount, ...] = ()
    gpu: bool = False
    activation_hooks: tuple[str, ...] = ()
    conda_sh: str | None = None
    env: dict[str, str] = field(default_factory=dict)
    source: dict[str, Any] = field(default_factory=dict)
    assets: dict[str, str] = field(default_factory=dict)
    native: dict[str, Any] = field(default_factory=dict)
    version_argv: tuple[str, ...] = ()

    def __post_init__(self):
        if (
            self.kind not in {"executable", "venv", "conda", "sif"}
            or not self.entrypoint
        ):
            raise ValueError("Binding requires a supported kind and entrypoint")
        if self.kind in {"venv", "conda"} and (
            not self.prefix
            or not Path(self.prefix).is_absolute()
            or "/" in self.entrypoint
        ):
            raise ValueError(
                "A prefix binding needs an absolute prefix and an entry name"
            )
        if self.kind == "sif" and not (
            self.image and Path(self.image).is_absolute() and self.image_sha256
        ):
            raise ValueError("A SIF binding requires an absolute image and its SHA256")
        if self.conda_sh and (
            self.kind not in {"sif", "conda"}
            or not self.prefix
            or not Path(self.prefix).is_absolute()
            or not Path(self.conda_sh).is_absolute()
            or self.activation_hooks
        ):
            raise ValueError(
                "Conda activation needs a prefix and a deployment activation script"
            )
        if self.activation_hooks and self.kind != "conda":
            raise ValueError("Activation hooks apply to Conda prefix bindings")
        if any(
            not name.isidentifier() or not isinstance(value, str)
            for name, value in self.env.items()
        ):
            raise ValueError("Expected environment variable names and string values")
        if {"PYTHONHOME", "PYTHONPATH"} & self.env.keys():
            raise ValueError("Native bindings isolate Python paths")
        if any(not Path(path).is_absolute() for path in self.assets.values()):
            raise ValueError("Asset locations must be absolute")
        if type(self.gpu) is not bool:
            raise ValueError("gpu must be boolean")

    @classmethod
    def parse(cls, binding: dict | Binding) -> Binding:
        if isinstance(binding, cls):
            return binding
        values = dict(binding)
        values["mounts"] = tuple(Mount(**m) for m in values.get("mounts", ()))
        for key in ("activation_hooks", "version_argv"):
            if isinstance(values.get(key), str):
                raise TypeError(f"{key} requires an argument list")
            values[key] = tuple(values.get(key, ()))
        return cls(**values)

    def registered_assets(self) -> dict[str, dict]:
        """Check a deployment's asset records without touching its filesystem."""
        inventory = self.native.get("asset_inventory")
        digests = self.source.get("asset_digests")
        if not isinstance(inventory, dict) or not isinstance(digests, dict):
            raise TypeError("Expected a registered asset inventory and source digests")
        if (
            not inventory
            or inventory.keys() != self.assets.keys()
            or digests.keys() != inventory.keys()
        ):
            raise ValueError("Deployment asset role sets differ or are empty")
        for role, record in inventory.items():
            if not isinstance(record, dict) or (
                record.get("path") != self.assets[role]
                or record.get("sha256") != digests[role]
                or not isinstance(digests[role], str)
                or not re.fullmatch(r"[0-9a-f]{64}", digests[role])
                or type(record.get("size")) is not int
                or record["size"] < 0
            ):
                raise ValueError(f"Inconsistent deployment asset record: {role}")
        return inventory

    def asset_records(self) -> dict[str, dict] | None:
        """Return the verified path, size and digest records a record-form binding hands over.

        A deployment may state `native.assets` as one record per role next to the plain
        locators in `assets`. The records must equal the registered inventory, which in turn
        must agree with the locators and the pinned digests. A binding without records, or
        without locators to compare them with, has no record form and returns None.
        """
        records = self.native.get("assets")
        if not (
            self.assets
            and isinstance(records, dict)
            and records
            and all(isinstance(record, dict) for record in records.values())
        ):
            return None
        if records != self.registered_assets():
            raise ValueError("Native asset records differ from the registered inventory")
        return records

    def runtime_assets(self, runtime: dict) -> dict:
        """Present the plain locators of a prepared runtime as this binding's asset records.

        The installation states one representation of its assets. A prepared request that
        names the same files by plain locator is presented in that representation, so the
        launcher compares like with like; any other value is left for the launcher to refuse.
        """
        records = self.asset_records()
        if records is not None and runtime.get("assets") == self.assets:
            return {**runtime, "assets": records}
        return runtime

    def check_assets(self) -> dict[str, str]:
        """Verify bound files against any registered source and asset inventories."""
        receipt = self.source.get("asset_receipt")
        inventory = {}
        if receipt:
            path = Path(receipt)
            if observed_digest(path) != self.source.get("asset_receipt_sha256"):
                raise ValueError(f"Changed asset receipt: {receipt}")
            record = json.loads(path.read_text())
            inventory = record.get("identity", record)["assets"]
            if inventory.keys() != self.assets.keys():
                raise ValueError("Binding and receipt name different assets")
        pinned = self.source.get("asset_digests", {})
        if "asset_digests" in self.source and pinned.keys() != self.assets.keys():
            raise ValueError("Binding and recorded digest set name different assets")
        registered = {}
        if "asset_digests" in self.source and isinstance(
            self.native.get("asset_inventory"), dict
        ):
            registered = self.registered_assets()
        observed = {}
        for role, filename in self.assets.items():
            if not Path(filename).is_file():
                raise FileNotFoundError(filename)
            if (
                role in registered
                and Path(filename).stat().st_size != registered[role]["size"]
            ):
                raise ValueError(f"Changed native asset size: {role}")
            digest = observed_digest(Path(filename))
            if role in pinned and pinned[role] != digest:
                raise ValueError(f"Changed native asset: {role}")
            if role in inventory and inventory[role]["sha256"] != digest:
                raise ValueError(f"Changed native asset: {role}")
            observed[role] = digest
        return observed

    def check_source(self) -> str | None:
        checkout = self.source.get("checkout")
        if not checkout:
            return None
        head = subprocess.check_output(
            ["git", "-C", checkout, "rev-parse", "HEAD"], text=True, timeout=10
        ).strip()
        if self.source.get("revision", head) != head:
            raise ValueError(f"Bound source revision changed: {checkout}")
        return head


def load_binding(profile: Path, tool: str) -> Binding:
    """Resolve a named installation from a deployment profile.

    When the profile deploys `tool` as a container, the binding states that container's
    identity as `source.container`, so a worker can compare it with what its launcher reports.
    """
    payload = json.loads(Path(profile).read_text())
    if payload.get("schema_version") != 1:
        raise ValueError("Unsupported binding profile")
    values = payload["bindings"][tool]
    deployment = Deployment.parse(payload)
    if deployment is not None and tool in deployment.containers:
        expected = deployment.identity(tool)
        source = dict(values.get("source", {}))
        if source.setdefault("container", expected) != expected:
            raise ValueError(f"Binding {tool} states another container identity than its profile")
        values = {**values, "source": source}
    return Binding.parse(values)


def environment(binding: Binding) -> dict[str, str]:
    env = {
        name: value
        for name, value in os.environ.items()
        if name
        not in {
            "PYTHONHOME",
            "PYTHONPATH",
            "VIRTUAL_ENV",
            "CONDA_PREFIX",
            "CONDA_DEFAULT_ENV",
            "PYTHONSTARTUP",
        }
        and not name.startswith(("APPTAINERENV_", "SINGULARITYENV_"))
    }
    env.update(PYTHONNOUSERSITE="1", PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1")
    if binding.kind != "sif":
        env.update(binding.env)
    if binding.kind in {"venv", "conda"}:
        prefix = Path(binding.prefix)
        inherited_bins = {
            str(Path(os.environ[key]) / "bin")
            for key in ("VIRTUAL_ENV", "CONDA_PREFIX")
            if os.environ.get(key)
        }
        path = [
            p
            for p in env.get("PATH", os.defpath).split(os.pathsep)
            if p not in inherited_bins
        ]
        env["PATH"] = os.pathsep.join([str(prefix / "bin"), *path])
        if not binding.conda_sh:
            env["VIRTUAL_ENV" if binding.kind == "venv" else "CONDA_PREFIX"] = str(
                prefix
            )
    return env


def conda_activate(binding: Binding, argv: list[str]) -> list[str]:
    """Enter a recorded Conda prefix using its deployment-provided activation function."""
    if not binding.conda_sh:
        return argv
    if not Path(binding.conda_sh).is_file():
        raise FileNotFoundError(binding.conda_sh)
    return [
        "/bin/bash",
        "-c",
        'set -e; source "$1"; conda activate "$2"; shift 2; unset PYTHONHOME PYTHONPATH; exec "$@"',
        "activate-prefix",
        binding.conda_sh,
        binding.prefix,
        *argv,
    ]

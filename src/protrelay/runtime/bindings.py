"""Explicit host bindings for already deployed executables and model assets."""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from protrelay.contracts import file_digest

from .deployment import Deployment, _host_path, _keys, _mapping, _sha256


def check_records(assets: Any) -> dict[str, dict]:
    """Return a binding's asset records after checking their form.

    `assets` maps each role to a `{path, sha256, size}` record: an absolute path without
    `..`, 64 lowercase hex digits and a byte count >= 0. Any other value raises ValueError.
    """
    for role, record in _mapping(assets, "assets").items():
        where = f"assets.{role}"
        _keys(_mapping(record, where), where, {"path", "sha256", "size"})
        _host_path(record["path"], f"{where}.path")
        _sha256(record["sha256"], f"{where}.sha256")
        if type(record["size"]) is not int or record["size"] < 0:
            raise ValueError(f"{where}.size must be an integer >= 0")
    return assets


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
    assets: dict[str, dict] = field(default_factory=dict)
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
        check_records(self.assets)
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

    def check_assets(self) -> dict[str, str]:
        """Verify every bound file against its record; return the observed digest by role."""
        observed = {}
        for role, record in self.assets.items():
            path = Path(record["path"])
            if path.stat().st_size != record["size"]:
                raise ValueError(f"Changed native asset size: {role}")
            observed[role] = observed_digest(path)
            if observed[role] != record["sha256"]:
                raise ValueError(f"Changed native asset: {role}")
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

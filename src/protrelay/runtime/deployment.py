"""Container deployment sections of a runtime profile.

A runtime profile that deploys tools as container images states three sections next to
its `bindings`: `site_runtime` (how a launcher on the site finds Apptainer, the object
sources, the node cache, the job directory and the optional project directory bound
read-only at `/project`), `controller` (the controller object mounted at `/ctl`) and
`containers` (per label: the image, its bundles, its kernel seeds and its GPU
requirements). The three sections are all present or all absent.

A launcher exports the identity of the container it started as `PROTRELAY_CONTAINER_*`
variables; `check_container` compares them with the identity a binding states.
"""

from __future__ import annotations

import itertools
import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

_SECTIONS = ("site_runtime", "controller", "containers")
# $NAME or ${NAME}; exactly one of the two groups holds the name.
_VAR = r"\$(?:\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))"
_SITE_EXPRESSION = re.compile(rf"(?:/|{_VAR})(?:[A-Za-z0-9_./-]|{_VAR})*")
_OBJECT_PATH = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]*(?:/[A-Za-z0-9][A-Za-z0-9._+-]*)*")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_PASS_ENV = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\*?")
_RESERVED_ENV = ("PROTRELAY_CONTAINER_", "APPTAINER", "SINGULARITY")
_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_CAPABILITY = re.compile(r"[0-9]+\.[0-9]+")
_RESERVED_GUESTS = (
    PurePosixPath("/ctl"),
    PurePosixPath("/cache"),
    PurePosixPath("/tmp"),
    PurePosixPath("/project"),
)
_OBJECT_KEYS = frozenset({"path", "sha256", "size"})


def gpu_model_token(name: str) -> str:
    """Return a GPU model name with every character outside [A-Za-z0-9._-] replaced by "_"."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)


def _mapping(value: Any, where: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{where} must be an object")  # noqa: TRY004 - every bad section is a ValueError
    return value


def _keys(value: dict, where: str, required: set[str], optional: set[str] = frozenset()) -> None:
    unknown = sorted(set(value) - required - optional)
    if unknown:
        raise ValueError(f"{where}.{unknown[0]} is not a known key")
    missing = sorted(required - set(value))
    if missing:
        raise ValueError(f"{where}.{missing[0]} is required")


def _list(value: Any, where: str) -> list:
    if not isinstance(value, list):
        raise ValueError(f"{where} must be a list")  # noqa: TRY004 - see _mapping
    return value


def _string(value: Any, where: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{where} must be a string")  # noqa: TRY004 - see _mapping
    return value


def _host_path(value: Any, where: str) -> str:
    path = _string(value, where)
    if not path.startswith("/") or ".." in PurePosixPath(path).parts:
        raise ValueError(f"{where} must be an absolute POSIX path without '..': {path!r}")
    return path


def _site_expression(value: Any, where: str) -> str:
    expression = _string(value, where)
    if not _SITE_EXPRESSION.fullmatch(expression) or ".." in expression.split("/"):
        raise ValueError(f"{where} is not a plain site path expression: {expression!r}")
    return expression


def _sha256(value: Any, where: str) -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ValueError(f"{where} must be 64 lowercase hex digits")
    return value


def _script(assignments: Iterable[str], *bodies: str) -> str:
    """Return a bash script: the strict-mode header, one assignment per line, the bodies."""
    return "\n".join(["#!/bin/bash", "set -euo pipefail", *assignments]) + "\n" + "".join(bodies)


def _write_executable(path: Path, text: str) -> None:
    path.write_text(text)
    path.chmod(0o755)


@dataclass(frozen=True)
class StoredObject:
    path: str
    sha256: str
    size: int

    @classmethod
    def parse(cls, value: Any, where: str, extra: frozenset[str] = frozenset()) -> StoredObject:
        value = _mapping(value, where)
        _keys(value, where, set(_OBJECT_KEYS), set(extra))
        path, sha256, size = value["path"], value["sha256"], value["size"]
        if not isinstance(path, str) or not _OBJECT_PATH.fullmatch(path):
            raise ValueError(f"{where}.path is not a relative object path: {path!r}")
        _sha256(sha256, f"{where}.sha256")
        if type(size) is not int or size <= 0:
            raise ValueError(f"{where}.size must be a positive integer")
        return cls(path, sha256, size)


@dataclass(frozen=True)
class Bundle:
    object: StoredObject
    guest: str


@dataclass(frozen=True)
class Container:
    image: StoredObject
    bundles: tuple[Bundle, ...]
    kernels: dict[str, StoredObject]
    gpu: bool
    compute_capabilities: tuple[str, ...]


@dataclass(frozen=True)
class SiteRuntime:
    apptainer: str
    sources: tuple[str, ...]
    node_cache: str
    job_dir: str
    binds: tuple[str, ...]
    pass_env: tuple[str, ...]
    project: str | None = None


def _site_runtime(value: Any) -> SiteRuntime:
    where = "site_runtime"
    value = _mapping(value, where)
    _keys(
        value,
        where,
        {"apptainer", "sources", "node_cache", "job_dir"},
        {"binds", "pass_env", "project"},
    )
    sources = _list(value["sources"], f"{where}.sources")
    if not sources:
        raise ValueError(f"{where}.sources must not be empty")
    pass_env = _list(value.get("pass_env", []), f"{where}.pass_env")
    for i, name in enumerate(pass_env):
        if not isinstance(name, str) or not _PASS_ENV.fullmatch(name):
            raise ValueError(f"{where}.pass_env[{i}] is not an environment name: {name!r}")
        if name.startswith(_RESERVED_ENV):
            raise ValueError(f"{where}.pass_env[{i}] names a reserved variable: {name}")
    binds = _list(value.get("binds", []), f"{where}.binds")
    return SiteRuntime(
        apptainer=_host_path(value["apptainer"], f"{where}.apptainer"),
        sources=tuple(
            _site_expression(source, f"{where}.sources[{i}]") for i, source in enumerate(sources)
        ),
        node_cache=_site_expression(value["node_cache"], f"{where}.node_cache"),
        job_dir=_site_expression(value["job_dir"], f"{where}.job_dir"),
        binds=tuple(_host_path(bind, f"{where}.binds[{i}]") for i, bind in enumerate(binds)),
        pass_env=tuple(pass_env),
        project=(
            _site_expression(value["project"], f"{where}.project") if "project" in value else None
        ),
    )


def _guest(value: Any, where: str) -> PurePosixPath:
    guest = _string(value, where)
    path = PurePosixPath(guest)
    if (
        not guest.startswith("/")
        or guest.startswith("//")
        or str(path) != guest
        or ".." in path.parts
        or guest == "/"
        or any(path.is_relative_to(reserved) for reserved in _RESERVED_GUESTS)
    ):
        raise ValueError(
            f"{where} must be an absolute normalized path outside "
            f"/, /ctl, /cache, /tmp and /project: {guest!r}"
        )
    return path


def _container(label: Any, value: Any, bindings: dict) -> Container:
    where = f"containers.{label}"
    if not isinstance(label, str) or not _LABEL.fullmatch(label):
        raise ValueError(f"{where} is not a valid container label")
    binding = bindings.get(label)
    if not isinstance(binding, dict):
        raise ValueError(f"{where} needs a binding of the same label")  # noqa: TRY004
    if binding.get("kind") == "sif":
        raise ValueError(f"{where} cannot use a binding of kind sif")
    value = _mapping(value, where)
    _keys(value, where, {"image", "gpu"}, {"bundles", "kernels", "compute_capabilities"})
    bundles: list[Bundle] = []
    for i, item in enumerate(_list(value.get("bundles", []), f"{where}.bundles")):
        item_where = f"{where}.bundles[{i}]"
        stored = StoredObject.parse(item, item_where, frozenset({"guest"}))
        if "guest" not in item:
            raise ValueError(f"{item_where}.guest is required")
        guest = _guest(item["guest"], f"{item_where}.guest")
        for earlier in bundles:
            other = PurePosixPath(earlier.guest)
            if guest.is_relative_to(other) or other.is_relative_to(guest):
                raise ValueError(
                    f"{item_where}.guest overlaps another bundle guest: {guest} and {other}"
                )
        bundles.append(Bundle(stored, str(guest)))
    kernels = {}
    for token, item in _mapping(value.get("kernels", {}), f"{where}.kernels").items():
        if gpu_model_token(token) != token:
            raise ValueError(f"{where}.kernels.{token} is not a GPU model token")
        kernels[token] = StoredObject.parse(item, f"{where}.kernels.{token}")
    gpu = value["gpu"]
    if type(gpu) is not bool:
        raise ValueError(f"{where}.gpu must be a boolean")
    capabilities = _list(value.get("compute_capabilities", []), f"{where}.compute_capabilities")
    if any(not isinstance(c, str) or not _CAPABILITY.fullmatch(c) for c in capabilities):
        raise ValueError(f"{where}.compute_capabilities entries must look like '8.0'")
    numeric = [tuple(int(part) for part in c.split(".")) for c in capabilities]
    if any(a >= b for a, b in itertools.pairwise(numeric)):
        raise ValueError(f"{where}.compute_capabilities must be unique and ascending")
    if gpu and not capabilities:
        raise ValueError(f"{where}.compute_capabilities must not be empty for a GPU container")
    return Container(
        image=StoredObject.parse(value["image"], f"{where}.image"),
        bundles=tuple(bundles),
        kernels=kernels,
        gpu=gpu,
        compute_capabilities=tuple(capabilities),
    )


@dataclass(frozen=True)
class Deployment:
    site_runtime: SiteRuntime
    controller: StoredObject
    controller_inputs: dict[str, str]
    containers: dict[str, Container]

    @classmethod
    def parse(cls, payload: dict) -> Deployment | None:
        """Validate the deployment sections of a profile; None when the profile has none."""
        payload = _mapping(payload, "profile")
        present = [name for name in _SECTIONS if name in payload]
        if not present:
            return None
        missing = [name for name in _SECTIONS if name not in payload]
        if missing:
            raise ValueError(
                f"Deployment sections must all be present or all absent; missing: "
                f"{', '.join(missing)}"
            )
        if payload.get("schema_version") != 1:
            raise ValueError("schema_version must be 1")
        bindings = _mapping(payload.get("bindings", {}), "bindings")
        controller = _mapping(payload["controller"], "controller")
        inputs = _mapping(controller.get("inputs", {}), "controller.inputs")
        for name, text in inputs.items():
            _string(text, f"controller.inputs.{name}")
        containers = _mapping(payload["containers"], "containers")
        return cls(
            site_runtime=_site_runtime(payload["site_runtime"]),
            controller=StoredObject.parse(controller, "controller", frozenset({"inputs"})),
            controller_inputs=dict(inputs),
            containers={
                label: _container(label, value, bindings) for label, value in containers.items()
            },
        )

    @classmethod
    def load(cls, profile: Path) -> Deployment | None:
        """Read a runtime profile and validate its deployment sections."""
        return cls.parse(json.loads(Path(profile).read_text()))

    def identity(self, label: str) -> dict:
        """Return the container identity a launcher for `label` presents."""
        container = self.containers[label]
        return {
            "image": container.image.sha256,
            "controller": self.controller.sha256,
            "bundles": {bundle.guest: bundle.object.sha256 for bundle in container.bundles},
        }


def _launcher_bundles(text: str) -> dict[str, str]:
    """Parse `PROTRELAY_CONTAINER_BUNDLES`: `guest=sha256` joined by ",", empty for none.

    A guest may contain "=" and a sha256 never does, so each entry splits at its last "=".
    """
    bundles: dict[str, str] = {}
    for entry in text.split(",") if text else ():
        guest, separator, sha256 = entry.rpartition("=")
        if not separator or not guest or guest in bundles:
            raise ValueError(f"PROTRELAY_CONTAINER_BUNDLES has an invalid entry: {entry!r}")
        bundles[guest] = sha256
    return bundles


def check_container(binding: Mapping, environ: Mapping[str, str]) -> dict | None:
    """Compare the container identity a binding states with the one its launcher reports.

    A binding states the identity as `source.container`; a launcher reports it in the
    `PROTRELAY_CONTAINER_*` variables. Neither returns None. Both must agree on the image,
    the controller and the bundles; the observed identity is returned with the label, the
    node, the GPU model, the kernel seed and the host path of the project directory (None
    when the launcher reports none). The project directory is recorded, not compared: it
    is no part of the identity a binding states, and its content is mutable.
    """
    expected = binding.get("source", {}).get("container")
    inside = "PROTRELAY_CONTAINER_IMAGE" in environ
    if expected is None and not inside:
        return None
    if expected is None or not inside:
        raise ValueError(
            "Container identity is stated by the binding and reported by the launcher together"
        )
    if not isinstance(expected, Mapping):
        raise ValueError("Binding source.container must be an object")  # noqa: TRY004
    observed = {
        "image": environ["PROTRELAY_CONTAINER_IMAGE"],
        "controller": environ.get("PROTRELAY_CONTAINER_CONTROLLER"),
        "bundles": _launcher_bundles(environ.get("PROTRELAY_CONTAINER_BUNDLES", "")),
    }
    for key, value in observed.items():
        if expected.get(key) != value:
            raise ValueError(f"Container {key} differs from the binding")
    return observed | {
        "label": environ.get("PROTRELAY_CONTAINER_LABEL"),
        "node": environ.get("PROTRELAY_CONTAINER_NODE"),
        "gpu_model": environ.get("PROTRELAY_CONTAINER_GPU_MODEL") or None,
        "seed": environ.get("PROTRELAY_CONTAINER_SEED") or None,
        "project": environ.get("PROTRELAY_CONTAINER_PROJECT") or None,
    }

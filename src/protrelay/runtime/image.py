"""Render tool image builds and write the receipt of a built image.

A tool image holds one tool at `/opt/protrelay/<directory>`: its source checkout in
`src`, its installation in `env` (the Conda prefix is `env/prefix`) and `receipt.json`.
`render_build_script` returns a bash script, `#!/bin/bash`, `set -euo pipefail`,
assignments that carry one build and then the static body `image_build.sh`. The script
expands a base image into a sandbox under a work directory, installs the tool there, runs
the gates, writes the receipt and packs the sandbox into a SIF that it copies to a store.

`write_receipt` runs inside the sandbox from the build environment and records what the
installation holds; `validate_receipt` checks a receipt strictly.
"""

from __future__ import annotations

import json
import re
import shlex
import subprocess
import tempfile
from collections.abc import Sequence
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path, PurePosixPath
from typing import Any

from protrelay import provision, revisions
from protrelay.tools import TOOLS

# label -> directory name under /opt/protrelay; labels of one family share it.
TOOL_DIRECTORIES = {
    "esmfold2-fast": "esmfold2",
    "esmfold2-full": "esmfold2",
    "esm3dg": "absolute-stability",
    "saprotdg": "absolute-stability",
}
RECEIPT_SCHEMA_VERSION = 1
RECEIPT_KEYS = frozenset(
    {
        "schema_version",
        "label",
        "directory",
        "revision",
        "resolution",
        "base_image_sha256",
        "python",
        "accelerator",
        "protrelay",
        "packages",
    }
)
ARCH_QUERY = "import torch; print(torch._C._cuda_getArchFlags())"
_SHA256 = re.compile(r"[0-9a-f]{64}")
_GIT_SHA = re.compile(r"[0-9a-f]{40}")
_ID = re.compile(r"[A-Za-z0-9._+-]+")
_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]*")
_SM = re.compile(r"sm_(\d+)(\d)([af]?)")
_ARCH = re.compile(r"(?:sm|compute)_\d+[af]?")
_CAPABILITY = re.compile(r"(\d+)\.(\d)")


def tool_directory(label: str) -> str:
    """Return the directory of `label` under `/opt/protrelay`."""
    if label not in TOOLS:
        raise ValueError(f"Unknown label {label!r}")
    return TOOL_DIRECTORIES.get(label, label)


def served(arch_list: Sequence[str], capability: str) -> bool:
    """Whether kernels compiled for `arch_list` run on a GPU of compute `capability`.

    `capability` is `"X.Y"`. An entry `sm_XZ` (or the family form `sm_XZf`) serves X.Y
    when Z <= Y; an architecture-specific `sm_XZa` serves X.Z only. Other entries, such
    as `compute_XZ` (PTX), serve nothing here.
    """
    wanted = _CAPABILITY.fullmatch(capability)
    if wanted is None:
        raise ValueError(f"A compute capability is 'X.Y', not {capability!r}")
    major, minor = int(wanted[1]), int(wanted[2])
    for arch in arch_list:
        found = _SM.fullmatch(arch)
        if found is None or int(found[1]) != major:
            continue
        arch_minor = int(found[2])
        if arch_minor == minor or (found[3] != "a" and arch_minor < minor):
            return True
    return False


def _absolute(name: str, value: str) -> str:
    path = PurePosixPath(value)
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{name} must be an absolute path without '..': {value!r}")
    return str(path)


def _digest(name: str, value: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{name} must be 64 lowercase hex digits")
    return value


def render_build_script(
    label: str,
    *,
    resolution: str,
    resolution_sha256: str,
    base: str,
    base_sha256: str,
    protrelay_wheel: str,
    store: str,
    work: str,
    apptainer: str = "apptainer",
    mksquashfs: str = "mksquashfs",
    prebuild: str | None = None,
) -> str:
    """Return the bash script that builds the tool image of `label`.

    The resolution is staged and validated now, which names the registered revision the
    image holds; a local resolution is copied into the build when the script runs, a URL
    is passed to `protrelay install`, which fetches it inside the sandbox. `base`,
    `protrelay_wheel`, `store`, `work` and `prebuild` are absolute paths on the host that
    runs the script; `work` must not contain ',' or ':', since it is part of a bind. A
    resolution that records `policy.requires_prebuild` is refused without `prebuild`.
    """
    if label not in provision.BACKENDS:
        raise ValueError(f"No resolution build is registered for {label!r}")
    _digest("resolution_sha256", resolution_sha256)
    _digest("base_sha256", base_sha256)
    paths = {
        "base": base,
        "protrelay_wheel": protrelay_wheel,
        "store": store,
        "work": work,
    }
    if prebuild is not None:
        paths["prebuild"] = prebuild
    paths = {name: _absolute(name, value) for name, value in paths.items()}
    if re.search(r"[,:]", paths["work"]):
        raise ValueError(f"work must not contain ',' or ':': {work!r}")
    if not PurePosixPath(paths["protrelay_wheel"]).name.endswith(".whl"):
        raise ValueError(f"protrelay_wheel must name a .whl file: {protrelay_wheel!r}")
    location = str(resolution)
    with tempfile.TemporaryDirectory(prefix="protrelay-resolution-") as staging:
        staged = provision.stage_resolution(location, resolution_sha256, Path(staging))
        record = provision.validate_resolution(label, staged)
    if prebuild is None and record["policy"].get("requires_prebuild"):
        raise ValueError(
            f"The {label} resolution {record['profile']!r} records policy.requires_prebuild; "
            "pass a prebuild file (--prebuild)"
        )
    local = ""
    if "://" not in location:
        directory = Path(location).absolute()
        if not directory.is_dir() and directory.name == "resolution.json":
            directory = directory.parent
        local = location = str(directory)
    revision = revisions.lock(label).select(record["source_sha"])
    if not revision.source_url:
        raise ValueError(f"Revision {revision.id} of {label} states no source.url")
    module = provision.BACKENDS[label].module
    assignments = {
        "PR_LABEL": label,
        "PR_DIR": tool_directory(label),
        "PR_REVISION_ID": revision.id,
        "PR_SOURCE_URL": revision.source_url,
        "PR_SOURCE_SHA": revision.sha,
        "PR_PROFILE": record["profile"],
        "PR_MODULE": module or "",
        "PR_RESOLUTION": location,
        "PR_RESOLUTION_DIR": local,
        "PR_RESOLUTION_SHA256": resolution_sha256,
        "PR_BASE": paths["base"],
        "PR_BASE_SHA256": base_sha256,
        "PR_WHEEL": paths["protrelay_wheel"],
        "PR_STORE": paths["store"],
        "PR_WORK": paths["work"],
        "PR_PREBUILD": paths.get("prebuild", ""),
        "PR_APPTAINER": apptainer,
        "PR_MKSQUASHFS": mksquashfs,
    }
    lines = ["#!/bin/bash", "set -euo pipefail"]
    lines.extend(f"{name}={shlex.quote(value)}" for name, value in assignments.items())
    body = files("protrelay.runtime").joinpath("image_build.sh").read_text()
    return "\n".join(lines) + "\n" + body


def _read(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as error:
        raise ValueError(f"{path} is not valid JSON: {error}") from None


def _package(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def write_receipt(
    label: str, root: Path, *, base_sha256: str, resolution_location: str, output: Path
) -> dict:
    """Write and return the receipt of the installation of `label` under `root`.

    `root` is `/opt/protrelay/<directory>` inside the sandbox. The receipt is read from
    `env/installation.json`, `env/binding.json` and `env/installed.json`; for an
    environment with torch, the architecture list comes from the prefix python.
    """
    root = Path(root)
    env = root / "env"
    installation = _read(env / "installation.json")
    binding = _read(env / "binding.json")
    installed = _read(env / "installed.json")
    try:
        source = binding["source"]
        resolution = {
            "profile": source["resolution"]["profile"],
            "sha256": source["resolution"]["sha256"],
            "location": resolution_location,
        }
        revision = revisions.lock(label).select(source["revision"])
        python = installed["python"].split()[0]
        packages = {_package(item["name"]): item["version"] for item in installed["packages"]}
    except (KeyError, TypeError, AttributeError, IndexError) as error:
        raise ValueError(f"The installation under {root} is incomplete: {error!r}") from None
    if (installation.get("resolution"), installation.get("profile")) != (
        resolution["sha256"],
        resolution["profile"],
    ):
        raise ValueError(
            f"{env / 'installation.json'} and {env / 'binding.json'} name different resolutions"
        )
    accelerator = None
    if "torch" in packages:
        try:
            printed = subprocess.check_output(
                [str(env / "prefix/bin/python"), "-I", "-c", ARCH_QUERY], text=True
            )
        except subprocess.CalledProcessError as error:
            raise ValueError(
                f"The prefix python cannot report the torch architecture list "
                f"(exit status {error.returncode})"
            ) from None
        accelerator = {
            "framework": "torch",
            "version": packages["torch"],
            "arch_list": printed.split(),
        }
    elif "jax" in packages:
        accelerator = {"framework": "jax", "version": packages["jax"]}
    record = validate_receipt(
        {
            "schema_version": RECEIPT_SCHEMA_VERSION,
            "label": label,
            "directory": tool_directory(label),
            "revision": {"id": revision.id, "sha": revision.sha},
            "resolution": resolution,
            "base_image_sha256": base_sha256,
            "python": python,
            "accelerator": accelerator,
            "protrelay": {"version": version("protrelay")},
            "packages": packages,
        }
    )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    provision.write_json(output, record)
    return record


def _object(record: Any, keys: set[str], what: str) -> dict:
    if not isinstance(record, dict) or set(record) != keys:
        raise ValueError(f"receipt {what} must be an object with exactly {sorted(keys)}")
    return record


def _text(value: Any, what: str, pattern: re.Pattern | None = None) -> None:
    if not isinstance(value, str) or not value or (pattern and not pattern.fullmatch(value)):
        raise ValueError(f"receipt {what} is not valid: {value!r}")


def validate_receipt(record: dict) -> dict:
    """Return `record` when it is a valid receipt; raise ValueError otherwise."""
    _object(record, set(RECEIPT_KEYS), "")
    if type(record["schema_version"]) is not int or (
        record["schema_version"] != RECEIPT_SCHEMA_VERSION
    ):
        raise ValueError(f"receipt schema_version must be the integer {RECEIPT_SCHEMA_VERSION}")
    _text(record["label"], "label")
    if record["directory"] != tool_directory(record["label"]):
        raise ValueError(
            f"receipt directory must be {tool_directory(record['label'])!r} for "
            f"{record['label']!r}"
        )
    revision = _object(record["revision"], {"id", "sha"}, "revision")
    _text(revision["id"], "revision id", _ID)
    _text(revision["sha"], "revision sha", _GIT_SHA)
    resolution = _object(record["resolution"], {"profile", "sha256", "location"}, "resolution")
    _text(resolution["profile"], "resolution profile", _LABEL)
    _text(resolution["sha256"], "resolution sha256", _SHA256)
    _text(resolution["location"], "resolution location")
    _text(record["base_image_sha256"], "base_image_sha256", _SHA256)
    _text(record["python"], "python")
    accelerator = record["accelerator"]
    if accelerator is not None:
        framework = accelerator.get("framework") if isinstance(accelerator, dict) else None
        if framework == "torch":
            _object(accelerator, {"framework", "version", "arch_list"}, "accelerator")
            arch_list = accelerator["arch_list"]
            if not isinstance(arch_list, list):
                raise ValueError("receipt accelerator arch_list must be a list")
            for arch in arch_list:
                _text(arch, "accelerator arch_list entry", _ARCH)
        elif framework == "jax":
            _object(accelerator, {"framework", "version"}, "accelerator")
        else:
            raise ValueError("receipt accelerator must be null or a torch or jax object")
        _text(accelerator["version"], "accelerator version")
    protrelay = _object(record["protrelay"], {"version"}, "protrelay")
    _text(protrelay["version"], "protrelay version")
    packages = record["packages"]
    if not isinstance(packages, dict) or not all(
        isinstance(name, str) and isinstance(value, str) for name, value in packages.items()
    ):
        raise ValueError("receipt packages must map package names to version strings")
    return record

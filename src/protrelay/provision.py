"""Provision a tool environment independently of the CPU distribution."""

from __future__ import annotations

import fcntl
import json
import re
import subprocess
from importlib.resources import files
from pathlib import Path
from typing import Any

from .contracts import file_digest as sha256
from .tools import TOOLS


def write_json(path: Path, data: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def source_identity(source: Path) -> dict:
    """Require a clean exact source checkout and capture its build metadata."""
    source = source.resolve(strict=True)

    def git(*args):
        return subprocess.check_output(["git", "-C", str(source), *args], text=True).strip()

    if Path(git("rev-parse", "--show-toplevel")).resolve() != source:
        raise ValueError("Runtime source must be an exact vendor checkout root")
    if git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Runtime source has tracked changes")
    return {
        "source_sha": git("rev-parse", "HEAD"),
        "source_tree": git("rev-parse", "HEAD^{tree}"),
        "pyproject_sha256": sha256(source / "pyproject.toml"),
    }


def validate_requirements(path: Path) -> dict[str, str]:
    """Reject unpinned, unhashed or executable/direct-source package specifications."""
    lines = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    chunks = "\n".join(lines).replace("\\\n", " ").splitlines()
    packages = {}
    for chunk in chunks:
        match = re.fullmatch(
            r"([A-Za-z0-9_.-]+)==([A-Za-z0-9!+_.-]+)(?:\s+;[^\\]+?)?"
            r"(?:\s+--hash=sha256:[0-9a-f]{64})+",
            chunk.strip(),
        )
        if match is None:
            raise ValueError("Runtime requirements must be exact, SHA256-locked packages")
        name = re.sub(r"[-_.]+", "-", match[1]).lower()
        if name in packages:
            raise ValueError("Runtime requirements contain duplicate locked packages")
        packages[name] = match[2]
    if not packages:
        raise ValueError("Runtime requirements must contain locked packages")
    return packages


def _validated_resolution(path: Path, source: Path) -> tuple[dict, Path, Path]:
    record = json.loads(path.read_text(encoding="utf-8"))
    requirements, explicit = path.parent / "requirements.txt", path.parent / "conda-explicit.txt"
    if record.get("schema_version") != 1 or record.get("gpu_validation") != "pending":
        raise ValueError("Unsupported runtime resolution")
    if (
        sha256(requirements) != record["requirements_sha256"]
        or sha256(explicit) != record["conda_explicit_sha256"]
    ):
        raise ValueError("Locked runtime package bytes changed")
    if validate_requirements(requirements) != record["packages"]:
        raise ValueError("Runtime package identity differs")
    identity = source_identity(source)
    if any(record.get(key) != value for key, value in identity.items()):
        raise ValueError("Runtime source/build metadata changed after resolution")
    return record, requirements, explicit


def inspect(prefix: Path, source: Path, backend: str) -> dict:
    """Record installed distributions and actual -I import origins without loading models."""
    module = {"bindcraft2": "bindcraft", "rfd4-proteina": "rfd4_proteina"}[backend]
    code = """import importlib.metadata as m,importlib.util,json,platform,sys
module=sys.argv[1]; spec=importlib.util.find_spec(module)
packages=sorted([{'name':d.metadata['Name'],'version':d.version,'direct_url':d.read_text('direct_url.json')} for d in m.distributions()],key=lambda d:d['name'].lower())
print(json.dumps({'python':sys.version,'executable':sys.executable,'libc':platform.libc_ver(),'packages':packages,'import_origin':None if spec is None else {'origin':spec.origin,'locations':list(spec.submodule_search_locations or [])}}))
"""
    record = json.loads(
        subprocess.check_output(
            [str(prefix / "bin/python"), "-I", "-c", code, module],
            text=True,
        )
    )
    origin = record["import_origin"]
    paths = (
        []
        if origin is None
        else [
            p
            for p in [origin["origin"], *origin["locations"]]
            if p and p not in {"namespace", "built-in"}
        ]
    )
    if not paths or any(
        not Path(path).resolve().is_relative_to(source.resolve()) for path in paths
    ):
        raise ValueError("Actual isolated import origin does not match canonical source")
    record.update(
        source_identity(source), source_dir=str(source.resolve()), gpu_validation="pending"
    )
    return record


def _install_packages(
    record: dict, requirements: Path, source: Path, prefix: Path, uv_binary: Path, receipts: Path
) -> Path:
    """Install and check the same locked wheels and source in either form of prefix."""
    uv = [str(uv_binary), "pip"]
    sync = [
        *uv,
        "install",
        "--python",
        str(prefix / "bin/python"),
        "--require-hashes",
        "--requirements",
        str(requirements),
    ]
    if record["policy"]["torch_backend"]:
        sync.extend(["--torch-backend", record["policy"]["torch_backend"]])
    subprocess.run(sync, check=True)
    editable = str(source.resolve())
    if record["policy"]["extra"]:
        editable += "[" + record["policy"]["extra"] + "]"
    subprocess.run(
        [
            *uv,
            "install",
            "--python",
            str(prefix / "bin/python"),
            "--editable",
            editable,
            "--no-build-isolation",
            "--offline",
            "--constraint",
            str(requirements),
        ],
        check=True,
    )
    subprocess.run(
        [*uv, "check", "--python", str(prefix / "bin/python")],
        check=True,
    )
    inspected = inspect(prefix, source, record["backend"])
    actual = {
        re.sub(r"[-_.]+", "-", item["name"]).lower(): item["version"]
        for item in inspected["packages"]
    }
    if any(actual.get(name) != version for name, version in record["packages"].items()):
        raise ValueError("Installed distribution versions differ from the resolved lock")
    write_json(receipts / "installed.json", inspected)
    (receipts / "requirements.resolved.txt").write_text(
        subprocess.check_output(
            [*uv, "freeze", "--python", str(prefix / "bin/python")],
            text=True,
        ),
        encoding="utf-8",
    )
    return receipts / "installed.json"


def install_plan(tool: str) -> dict:
    """Read the upstream installation instructions and available frozen resolutions."""
    package = files(TOOLS[tool])
    guide = next((item for item in package.iterdir() if item.name.lower() == "install.md"), None)
    if guide is None:
        raise ValueError(f"Installation guide unavailable for {tool}")
    locks = package.joinpath("locks")
    profiles = (
        sorted(path.name for path in locks.iterdir() if path.is_dir()) if locks.is_dir() else []
    )
    plan = {
        "tool": tool,
        "instructions": guide.read_text(encoding="utf-8"),
        "locked_profiles": profiles,
        "lock": json.loads(package.joinpath("lock.json").read_text()),
    }
    if profiles:
        plan["source_sha"] = json.loads(locks.joinpath(profiles[0], "resolution.json").read_text())[
            "source_sha"
        ]
    return plan


def install_runtime(tool: str, profile: str, source: Path, destination: Path) -> dict:
    """Build or resume an explicitly selected locked Conda prefix and return a binding."""
    if profile not in install_plan(tool)["locked_profiles"]:
        raise ValueError(f"Use the upstream installation recipe for {tool}")
    source = source.resolve(strict=True)
    resolution = Path(str(files(TOOLS[tool]).joinpath("locks", profile, "resolution.json")))
    record, requirements, explicit = _validated_resolution(resolution, source)
    destination = destination.absolute()
    destination.parent.mkdir(parents=True, exist_ok=True)
    lock = destination.parent / (destination.name + ".install.lock")
    with lock.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        marker = destination / "installation.json"
        expected = {"source": str(source), "resolution": sha256(resolution)}
        if destination.exists():
            if (
                destination.is_symlink()
                or not marker.is_file()
                or json.loads(marker.read_text()) != expected
            ):
                raise ValueError("Destination contains another installation")
        else:
            destination.mkdir()
            write_json(marker, expected)
        prefix = destination / "prefix"
        if not (prefix / "conda-meta/history").is_file():
            subprocess.run(
                ["conda", "create", "-y", "--prefix", str(prefix), "--file", str(explicit)],
                check=True,
            )
        _install_packages(record, requirements, source, prefix, prefix / "bin/uv", destination)
        binding = {
            "kind": "conda",
            "entrypoint": "python",
            "prefix": str(prefix),
            "source": {"checkout": str(source), "revision": record["source_sha"]},
        }
        write_json(destination / "binding.json", binding)
        return binding

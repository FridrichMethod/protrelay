"""Provision a tool environment independently of the CPU distribution.

The environment of a tool in ``BACKENDS`` is built from a frozen resolution supplied at
installation: a directory, or the http(s) URL of its ``resolution.json``, holding
``resolution.json``, ``requirements.txt`` and ``conda-explicit.txt``. The wheel ships no
resolution (the repository keeps a standard set under ``examples/resolutions``); each one is
checked against the tool's registered revisions before it is used.
"""

from __future__ import annotations

import copy
import fcntl
import http.client
import json
import posixpath
import re
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from importlib import import_module
from importlib.resources import files
from pathlib import Path
from typing import Any

from . import revisions
from .contracts import file_digest as sha256
from .contracts import wire
from .tools import TOOLS


@dataclass(frozen=True)
class Backend:
    """How ``install_runtime`` builds and checks one tool's environment.

    ``name`` is the ``backend`` a resolution of the tool records; labels of one family share
    it, with one ``module`` and ``project``. ``module`` is the module whose isolated import
    origin must lie inside the source checkout, or None when nothing is importable from the
    checkout. ``project`` is the checkout's project file, ``"pyproject.toml"`` or
    ``"setup.py"``, which identifies the checkout and is installed editable; None for a
    checkout without one, which only the locked requirements install.
    """

    name: str
    module: str | None
    project: str | None = "pyproject.toml"


# The tools whose environment install_runtime builds from a frozen resolution, and how. Every
# other tool is installed with its upstream recipe. A label enters this table together with its
# resolutions under examples/resolutions.
BACKENDS = {
    "rfd4": Backend("rfd4-proteina", "rfd4_proteina"),
    "bindcraft2": Backend("bindcraft2", "bindcraft"),
    "boltzgen": Backend("boltzgen", "boltzgen"),
    "pxdesign": Backend("pxdesign", "pxdesign", "setup.py"),
    "ligandmpnn": Backend("ligandmpnn", None, None),
    "esmfold2-fast": Backend("esmfold2", "esm"),
    "esmfold2-full": Backend("esmfold2", "esm"),
    "boltz": Backend("boltz", "boltz"),
    "protenix": Backend("protenix", "protenix", "setup.py"),
    "opendde": Backend("opendde", "opendde"),
    "bioemu2": Backend("bioemu2", "bioemu2"),
    "esm3dg": Backend("absolute-stability", "model_utils"),
    "saprotdg": Backend("absolute-stability", "model_utils"),
}
RESOLUTION_FILES = ("resolution.json", "requirements.txt", "conda-explicit.txt")
# The Conda packages every resolution provides: install_runtime runs the prefix's python and uv.
CONDA_TOOLS = ("python", "uv")
RESOLUTION_SCHEMA_VERSION = 1
MAX_RESOLUTION_FILE_BYTES = 64 * 1024 * 1024
FETCH_TIMEOUT_SECONDS = 60
_SHA256 = re.compile(r"[0-9a-f]{64}")
_GIT_OBJECT = re.compile(r"[0-9a-f]{40}")
_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]*")
_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
# The package names validate_requirements accepts.
_PACKAGE_NAME = re.compile(r"[A-Za-z0-9_.-]+")
_OVERRIDE = re.compile(r"([A-Za-z0-9][A-Za-z0-9._-]*)==([A-Za-z0-9][A-Za-z0-9._!+-]*)")
# What `uv pip check` prints for a version conflict, after its count of incompatibilities.
_INCOMPATIBILITIES = re.compile(r"Found (\d+) incompatibilit(?:y|ies)")
_INCOMPATIBLE = re.compile(
    r"The package `([^`]+)` requires `([A-Za-z0-9._-]+)([^`]*)`, but `([^`]+)` is installed"
)
# What `uv pip check` prints for a dependency that no installed distribution provides.
_NOT_INSTALLED = re.compile(
    r"The package `([^`]+)` requires `([A-Za-z0-9._-]+)([^`]*)`, but it's not installed"
)


def write_json(path: Path, data: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def source_identity(source: Path, project: str | None = "pyproject.toml") -> dict:
    """Require a clean exact source checkout and capture its build metadata.

    ``pyproject_sha256`` is the sha256 of the checkout's ``project`` file, None without one.
    """
    source = source.resolve(strict=True)

    def git(*args):
        try:
            return subprocess.check_output(
                ["git", "-C", str(source), *args], text=True, stderr=subprocess.PIPE
            ).strip()
        except subprocess.CalledProcessError as error:
            raise ValueError(
                f"Runtime source {source} is not a readable git checkout: "
                f"{(error.stderr or '').strip() or error}"
            ) from None

    if Path(git("rev-parse", "--show-toplevel")).resolve() != source:
        raise ValueError("Runtime source must be an exact vendor checkout root")
    if git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Runtime source has tracked changes")
    return {
        "source_sha": git("rev-parse", "HEAD"),
        "source_tree": git("rev-parse", "HEAD^{tree}"),
        "pyproject_sha256": None if project is None else sha256(source / project),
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


def validate_conda_explicit(path: Path) -> list[tuple[str, str]]:
    """Reject a Conda explicit file whose packages are not https URLs pinned by sha256.

    Returns the ``(url, sha256)`` of every package line, in file order.
    """
    lines = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not lines or lines[0] != "@EXPLICIT":
        raise ValueError("A Conda explicit file must start with @EXPLICIT")
    packages = []
    for line in lines[1:]:
        url, separator, digest = line.rpartition("#")
        parts = urllib.parse.urlsplit(url)
        if (
            not separator
            or _SHA256.fullmatch(digest) is None
            or parts.scheme != "https"
            or not parts.hostname
            or "@" in parts.netloc
            or parts.query
            or parts.fragment
        ):
            raise ValueError("Conda explicit packages must be https URLs pinned by sha256")
        packages.append((url, digest))
    if not packages:
        raise ValueError("A Conda explicit file must list locked packages")
    if len(set(packages)) != len(packages):
        raise ValueError("A Conda explicit file lists a package twice")
    return packages


def _distribution(name: str) -> str:
    """The normalized form of a distribution name."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _git_sources(record: dict) -> list[dict]:
    """Check the form of a resolution's ``git_sources``; absent means none.

    Each entry is ``{"name", "url", "sha"}``: a package name that no locked package has, an
    https URL and a 40-hex commit. The list is ordered by name and names each package once.
    """
    entries = record.get("git_sources", [])
    if not isinstance(entries, list) or not all(isinstance(e, dict) for e in entries):
        raise ValueError("resolution.json git_sources must be a list of objects")
    seen = set()
    for entry in entries:
        name, url, sha = entry.get("name"), entry.get("url"), entry.get("sha")
        if not isinstance(name, str) or _PACKAGE_NAME.fullmatch(name) is None:
            raise ValueError(f"resolution.json git_sources entry {name!r} must have a package name")
        prefix = f"resolution.json git_sources entry {name!r} must have"
        if not isinstance(url, str) or not url.startswith("https://"):
            raise ValueError(f"{prefix} a url that starts with https://")
        if not isinstance(sha, str) or _GIT_OBJECT.fullmatch(sha) is None:
            raise ValueError(f"{prefix} a sha of 40 lowercase hex digits")
        if _distribution(name) in seen:
            raise ValueError(f"resolution.json git_sources names {name!r} twice")
        seen.add(_distribution(name))
        if _distribution(name) in record["packages"]:
            raise ValueError(
                f"resolution.json git_sources entry {name!r} shadows the locked package "
                f"{_distribution(name)}"
            )
    if [e["name"] for e in entries] != sorted(e["name"] for e in entries):
        raise ValueError("resolution.json git_sources must be ordered by name")
    return entries


def _overrides(record: dict) -> dict[str, str]:
    """Check the form of a resolution's ``policy.overrides``; absent means none.

    Each entry is ``NAME==VERSION`` and names one locked package at its locked version; the
    local version suffix may be left out, so ``torch==2.9.0`` names the locked
    ``2.9.0+cu128``. Returns the locked version of every overridden package by its
    normalized name.
    """
    if "overrides" not in record["policy"]:
        return {}
    entries = record["policy"]["overrides"]
    if not isinstance(entries, list) or not entries:
        raise ValueError("resolution.json policy overrides must be a non-empty list")
    locked = {}
    for entry in entries:
        match = _OVERRIDE.fullmatch(entry) if isinstance(entry, str) else None
        if match is None:
            raise ValueError(f"resolution.json policy override {entry!r} must be NAME==VERSION")
        name, version = _distribution(match[1]), match[2]
        if name in locked:
            raise ValueError(f"resolution.json policy overrides name {name} twice")
        installed = record["packages"].get(name)
        if installed is None:
            raise ValueError(f"resolution.json policy override {entry!r} names no locked package")
        if version not in (installed, installed.partition("+")[0]):
            raise ValueError(
                f"resolution.json policy override {entry!r} differs from the locked "
                f"{name}=={installed}"
            )
        locked[name] = installed
    return locked


def _excluded(record: dict) -> list[str]:
    """Check the form of a resolution's ``policy.excluded_requirements``; absent means none.

    Each entry is the name of a distribution that locked packages may require and that the
    environment must not hold, such as a wheel for another CUDA major version. No locked
    package and no Git source has it, and the list names it once. Returns the normalized
    names in list order.
    """
    if "excluded_requirements" not in record["policy"]:
        return []
    entries = record["policy"]["excluded_requirements"]
    prefix = "resolution.json policy excluded_requirements"
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{prefix} must be a non-empty list")
    sources = {_distribution(entry["name"]) for entry in record.get("git_sources", [])}
    names = []
    for entry in entries:
        if not isinstance(entry, str) or _TOKEN.fullmatch(entry) is None:
            raise ValueError(f"{prefix} entry {entry!r} must be a package name")
        name = _distribution(entry)
        if name in names:
            raise ValueError(f"{prefix} names {name} twice")
        if name in record["packages"]:
            raise ValueError(f"{prefix} entry {entry!r} names the locked package {name}")
        if name in sources:
            raise ValueError(f"{prefix} entry {entry!r} names a Git source")
        names.append(name)
    return names


def _requires_prebuild(record: dict) -> bool:
    """Check the form of a resolution's ``policy.requires_prebuild``; absent means False.

    True declares that the locked packages do not make a complete environment: a prebuild
    file must run after the installation, as the compiled extensions of a tool for a CUDA
    release that its wheels do not carry need.
    """
    if "requires_prebuild" not in record["policy"]:
        return False
    if record["policy"]["requires_prebuild"] is not True:
        raise ValueError("resolution.json policy requires_prebuild must be true when present")
    return True


def exclusion_override(name: str) -> str:
    """The ``uv`` override line that drops every requirement on ``name``.

    Its marker holds on no platform, so ``uv`` neither resolves nor installs the package.
    """
    return f'{_distribution(name)} ; sys_platform == "never"'


def conda_package_name(url: str) -> str:
    """The package name of a Conda package URL, ``.../<name>-<version>-<build>.conda``."""
    filename = posixpath.basename(urllib.parse.urlsplit(url).path)
    for extension in (".conda", ".tar.bz2"):
        if filename.endswith(extension):
            parts = filename[: -len(extension)].rsplit("-", 2)
            if len(parts) == 3 and all(parts):
                return parts[0]
    raise ValueError(f"Conda package URL {url} does not name <name>-<version>-<build>")


def _backend(tool: str) -> Backend:
    """The backend of a tool that install_runtime builds; refuse every other tool."""
    if tool not in BACKENDS:
        raise ValueError(f"Use the upstream installation recipe for {tool}")
    return BACKENDS[tool]


def _family(name: str) -> Backend:
    """The backend that a resolution's ``backend`` name records."""
    return next(backend for backend in BACKENDS.values() if backend.name == name)


def _require(record: dict, key: str, check, what: str) -> Any:
    value = record.get(key)
    if key not in record or not check(value):
        raise ValueError(f"resolution.json {key} must be {what}")
    return value


def _is_hex(pattern: re.Pattern):
    return lambda value: isinstance(value, str) and pattern.fullmatch(value) is not None


def _is_token_or_none(value: Any) -> bool:
    return value is None or (isinstance(value, str) and _TOKEN.fullmatch(value) is not None)


def validate_resolution(tool: str, directory: Path | str) -> dict:
    """Check a frozen resolution directory of ``tool`` and return its ``resolution.json``.

    The check needs no source checkout. ``resolution.json`` must be schema 1 for the tool's
    backend; its ``profile`` is a free label. ``requirements.txt`` and ``conda-explicit.txt``
    must have the digests it records and pin every package by sha256, with the packages it
    lists. Its ``source_sha`` must be a registered revision of the tool. Its optional
    ``git_sources`` must each be a ``(url, sha)`` that the revision registers under
    ``transitive_sources``. Its optional ``policy.overrides`` must each name a locked package
    at its locked version, and its optional ``policy.excluded_requirements`` distributions
    that it does not install. Its optional ``policy.requires_prebuild`` is True. Raises
    ``ValueError`` (``revisions.UnregisteredRevision`` for an unregistered sha) and
    ``OSError`` for a file that cannot be read.
    """
    backend = _backend(tool)
    directory = Path(directory)
    data = (directory / "resolution.json").read_bytes()
    try:
        record = wire.parse(data, "resolution")
    except wire.WireError as error:
        raise ValueError(f"resolution.json is not valid JSON: {error}") from None
    if not isinstance(record, dict):
        raise ValueError("resolution.json must be a JSON object")  # noqa: TRY004 - one error type
    _require(
        record,
        "schema_version",
        lambda v: type(v) is int and v == RESOLUTION_SCHEMA_VERSION,
        f"the integer {RESOLUTION_SCHEMA_VERSION}",
    )
    _require(record, "backend", lambda v: v == backend.name, f"{backend.name!r} for {tool}")
    if record.get("project_file", "pyproject.toml") != backend.project:
        expected = "null" if backend.project is None else repr(backend.project)
        raise ValueError(f"resolution.json project_file must be {expected} for {tool}")
    _require(record, "gpu_validation", lambda v: v == "pending", "'pending'")
    _require(
        record,
        "profile",
        lambda v: isinstance(v, str) and _LABEL.fullmatch(v) is not None,
        "a label matching [A-Za-z0-9][A-Za-z0-9._+-]*",
    )
    for key in ("source_sha", "source_tree"):
        _require(record, key, _is_hex(_GIT_OBJECT), "40 lowercase hex digits")
    if backend.project is None:
        _require(record, "pyproject_sha256", lambda v: v is None, "null without a project file")
    else:
        _require(record, "pyproject_sha256", _is_hex(_SHA256), "64 lowercase hex digits")
    for key in ("requirements_sha256", "conda_explicit_sha256"):
        _require(record, key, _is_hex(_SHA256), "64 lowercase hex digits")
    _require(
        record,
        "packages",
        lambda v: isinstance(v, dict) and all(isinstance(x, str) for x in v.values()),
        "an object of package versions",
    )
    _require(
        record,
        "conda_packages",
        lambda v: (
            isinstance(v, list)
            and all(
                isinstance(p, dict)
                and isinstance(p.get("name"), str)
                and isinstance(p.get("url"), str)
                and isinstance(p.get("sha256"), str)
                for p in v
            )
        ),
        "a list of objects with name, url and sha256",
    )
    _require(
        record,
        "policy",
        lambda v: (
            isinstance(v, dict)
            and {"torch_backend", "extra"} <= v.keys()
            and _is_token_or_none(v["torch_backend"])
            and _is_token_or_none(v["extra"])
        ),
        "an object whose torch_backend and extra are null or a plain token",
    )
    if backend.project is None and record["policy"]["extra"] is not None:
        raise ValueError(
            f"resolution.json policy extra must be null for {tool}, which has no project file"
        )
    requirements = directory / "requirements.txt"
    explicit = directory / "conda-explicit.txt"
    if sha256(requirements) != record["requirements_sha256"]:
        raise ValueError("requirements.txt differs from the requirements_sha256 of resolution.json")
    if sha256(explicit) != record["conda_explicit_sha256"]:
        raise ValueError(
            "conda-explicit.txt differs from the conda_explicit_sha256 of resolution.json"
        )
    if validate_requirements(requirements) != record["packages"]:
        raise ValueError("requirements.txt and resolution.json packages differ")
    git_sources = _git_sources(record)
    _overrides(record)
    _excluded(record)
    _requires_prebuild(record)
    listed = sorted((p["url"], p["sha256"]) for p in record["conda_packages"])
    if sorted(validate_conda_explicit(explicit)) != listed:
        raise ValueError("conda-explicit.txt and resolution.json conda_packages differ")
    for package in record["conda_packages"]:
        if conda_package_name(package["url"]) != package["name"]:
            raise ValueError(
                f"resolution.json conda_packages name {package['name']!r} differs from the "
                f"package of {package['url']}"
            )
    missing = sorted(set(CONDA_TOOLS) - {p["name"] for p in record["conda_packages"]})
    if missing:
        raise ValueError(f"resolution.json conda_packages must provide {', '.join(missing)}")
    revision = revisions.lock(tool).select(record["source_sha"])
    registered = {
        (source.get("url"), source.get("sha"))
        for source in revision.documentation.get("transitive_sources", [])
        if isinstance(source, dict)
    }
    for entry in git_sources:
        if (entry["url"], entry["sha"]) not in registered:
            raise ValueError(
                f"resolution.json git_sources entry {entry['name']!r} "
                f"({entry['url']}@{entry['sha']}) is not a transitive source of revision "
                f"{revision.id}"
            )
    return record


def _fetch(url: str, target: Path) -> None:
    """Download ``url`` into ``target``, refusing a body above the resolution size limit."""
    try:
        with (
            urllib.request.urlopen(url, timeout=FETCH_TIMEOUT_SECONDS) as response,
            target.open("wb") as stream,
        ):
            remaining = MAX_RESOLUTION_FILE_BYTES
            while chunk := response.read(1 << 20):
                remaining -= len(chunk)
                if remaining < 0:
                    raise ValueError(f"{url} exceeds {MAX_RESOLUTION_FILE_BYTES} bytes")
                stream.write(chunk)
    except urllib.error.URLError as error:
        raise OSError(f"cannot fetch {url}: {error.reason}") from error
    except (OSError, http.client.HTTPException) as error:
        raise OSError(f"cannot fetch {url}: {type(error).__name__}: {error}") from error


def _resolution_url(location: str) -> urllib.parse.SplitResult | None:
    """The parts of a resolution URL, or None for a local path."""
    if "://" not in location:
        return None
    parts = urllib.parse.urlsplit(location)
    if (
        parts.scheme not in {"http", "https"}
        or not parts.hostname
        or "@" in parts.netloc
        or parts.query
        or parts.fragment
        or not parts.path.endswith("/resolution.json")
    ):
        raise ValueError(
            "A resolution URL must be an http(s) URL of resolution.json without credentials, "
            "query or fragment"
        )
    return parts


def stage_resolution(location: str | Path, expected_sha256: str | None, staging: Path) -> Path:
    """Copy or download a resolution into ``staging`` and return that directory.

    ``location`` is a local directory holding the three resolution files, the path of its
    ``resolution.json``, or the http(s) URL of a ``resolution.json`` whose sibling files are
    read from the same base URL. A URL requires ``expected_sha256``, the sha256 of
    ``resolution.json``; for a local location it is optional. Raises ``ValueError`` for a
    refused location or digest and ``OSError`` for a file or URL that cannot be read.
    """
    if expected_sha256 is not None and _SHA256.fullmatch(expected_sha256) is None:
        raise ValueError("The resolution sha256 must be 64 lowercase hex digits")
    staging = Path(staging)
    location = str(location)
    url = _resolution_url(location)
    if url is None:
        directory = Path(location)
        if not directory.is_dir() and directory.name == "resolution.json":
            directory = directory.parent
        for name in RESOLUTION_FILES:
            shutil.copyfile(directory / name, staging / name)
    elif expected_sha256 is None:
        raise ValueError("A resolution URL requires the sha256 of its resolution.json")
    else:
        _fetch(location, staging / "resolution.json")
    actual = sha256(staging / "resolution.json")
    if expected_sha256 is not None and actual != expected_sha256:
        raise ValueError(f"resolution.json has sha256 {actual}, expected {expected_sha256}")
    if url is not None:
        for name in RESOLUTION_FILES[1:]:
            _fetch(urllib.parse.urljoin(location, name), staging / name)
    return staging


def _place_resolution(staged: Path, target: Path) -> None:
    """Keep a copy of the validated resolution in the installation; never replace one."""
    if target.is_symlink() or (target.exists() and not target.is_dir()):
        raise ValueError(f"{target} is not a directory of this installation")
    target.mkdir(exist_ok=True)
    for name in RESOLUTION_FILES:
        copy_path = target / name
        if copy_path.is_symlink() or (copy_path.exists() and not copy_path.is_file()):
            raise ValueError(f"{copy_path} is not a regular file")
        if copy_path.exists():
            if sha256(copy_path) != sha256(staged / name):
                raise ValueError(f"{copy_path} differs from the resolution of this installation")
            continue
        partial = target / (name + ".partial")
        shutil.copyfile(staged / name, partial)
        partial.replace(copy_path)


def inspect(prefix: Path, source: Path, backend: str) -> dict:
    """Record installed distributions and actual -I import origins without loading models.

    A backend without a module skips the import-origin check and records ``import_origin``
    null.
    """
    family = _family(backend)
    code = """import importlib.metadata as m,importlib.util,json,platform,sys
module=sys.argv[1] if len(sys.argv)>1 else None
spec=None if module is None else importlib.util.find_spec(module)
packages=sorted([{'name':d.metadata['Name'],'version':d.version,'direct_url':d.read_text('direct_url.json')} for d in m.distributions()],key=lambda d:d['name'].lower())
print(json.dumps({'python':sys.version,'executable':sys.executable,'libc':platform.libc_ver(),'packages':packages,'import_origin':None if spec is None else {'origin':spec.origin,'locations':list(spec.submodule_search_locations or [])}}))
"""
    command = [str(prefix / "bin/python"), "-I", "-c", code]
    if family.module is not None:
        command.append(family.module)
    record = json.loads(subprocess.check_output(command, text=True))
    if family.module is None:
        record["import_origin"] = None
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
    if family.module is not None and (
        not paths
        or any(not Path(path).resolve().is_relative_to(source.resolve()) for path in paths)
    ):
        raise ValueError("Actual isolated import origin does not match canonical source")
    record.update(
        source_identity(source, family.project),
        source_dir=str(source.resolve()),
        gpu_validation="pending",
    )
    return record


def _metadata_conflicts(
    uv: list[str], prefix: Path, overrides: dict[str, str], excluded: list[str]
) -> list[dict]:
    """Run ``uv pip check`` on the prefix and return the conflicts the policy explains.

    Without overrides and excluded requirements the check must pass. With either it may
    report incompatibilities. The report is the lines after the one line
    ``Found N incompatibilities``: there must be N of them, each a version requirement on an
    overridden package whose installed version is the locked one, or a missing dependency
    that the policy excludes. Any other missing dependency, a conflict on another package and
    a report of another shape are refused. Each returned conflict is
    ``{"package", "requires", "installed"}``, ``installed`` null for an excluded dependency.
    """
    command = [*uv, "check", "--python", str(prefix / "bin/python")]
    if not overrides and not excluded:
        subprocess.run(command, check=True)
        return []
    # The report is parsed as text, and uv colors it when the environment forces color.
    command += ["--color", "never"]
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    if result.returncode == 0:
        return []
    lines = [line.strip() for line in (result.stdout + result.stderr).splitlines() if line.strip()]
    counts = [index for index, line in enumerate(lines) if _INCOMPATIBILITIES.fullmatch(line)]
    reported = lines[counts[0] + 1 :] if len(counts) == 1 else []
    if not reported or len(reported) != int(_INCOMPATIBILITIES.fullmatch(lines[counts[0]])[1]):
        raise ValueError(
            f"uv pip check exited with status {result.returncode} and its report is not "
            f"recognized: {' | '.join(lines)}"
        )
    conflicts = []
    for line in reported:
        version = _INCOMPATIBLE.fullmatch(line)
        missing = _NOT_INSTALLED.fullmatch(line)
        if version and overrides.get(_distribution(version[2])) == version[4]:
            match, installed = version, version[4]
        elif missing and _distribution(missing[2]) in excluded:
            match, installed = missing, None
        else:
            raise ValueError(
                f"uv pip check reports a conflict the resolution policy does not explain: {line}"
            )
        conflicts.append(
            {"package": match[1], "requires": match[2] + match[3], "installed": installed}
        )
    return conflicts


def _run_with_overrides(command: list[str], name: str, lines: list[str]) -> None:
    """Run a ``uv pip install``, passing ``lines`` as an ``--override`` file when any."""
    if not lines:
        subprocess.run(command, check=True)
        return
    with tempfile.TemporaryDirectory(prefix="protrelay-overrides-") as scratch:
        listed = Path(scratch) / name
        listed.write_text("".join(f"{line}\n" for line in lines), encoding="ascii")
        subprocess.run([*command, "--override", str(listed)], check=True)


def _install_packages(
    record: dict, requirements: Path, source: Path, prefix: Path, uv_binary: Path, receipts: Path
) -> Path:
    """Install and check the same locked wheels and source in either form of prefix.

    The hashed requirements install first, then each Git source at its pinned commit without
    its dependencies, then the checkout: editable with a project file, not at all without one.
    Every Git source's ``direct_url.json`` must record its pinned commit. The overrides of
    ``policy.overrides`` apply to the editable install; the exclusions of
    ``policy.excluded_requirements`` apply to the hashed install and the editable one, and no
    excluded distribution may be installed. The final ``uv pip check`` accepts only the
    conflicts that these explain; ``installed.json`` then lists those as
    ``metadata_conflicts``, and the excluded names as ``excluded_requirements``.
    """
    uv = [str(uv_binary), "pip"]
    overrides = _overrides(record)
    excluded = _excluded(record)
    exclusions = [exclusion_override(name) for name in excluded]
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
    _run_with_overrides(sync, "exclusions.txt", exclusions)
    git_sources = record.get("git_sources", [])
    for entry in git_sources:
        subprocess.run(
            [
                *uv,
                "install",
                "--python",
                str(prefix / "bin/python"),
                "--no-deps",
                "--constraint",
                str(requirements),
                f"{entry['name']} @ git+{entry['url']}@{entry['sha']}",
            ],
            check=True,
        )
    if _family(record["backend"]).project is not None:
        editable = str(source.resolve())
        if record["policy"]["extra"]:
            editable += "[" + record["policy"]["extra"] + "]"
        install = [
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
        ]
        pins = record["policy"]["overrides"] if overrides else []
        _run_with_overrides(install, "overrides.txt", [*pins, *exclusions])
    conflicts = _metadata_conflicts(uv, prefix, overrides, excluded)
    inspected = inspect(prefix, source, record["backend"])
    if overrides or excluded:
        inspected["metadata_conflicts"] = conflicts
    actual = {
        re.sub(r"[-_.]+", "-", item["name"]).lower(): item["version"]
        for item in inspected["packages"]
    }
    if any(actual.get(name) != version for name, version in record["packages"].items()):
        raise ValueError("Installed distribution versions differ from the resolved lock")
    if excluded:
        present = sorted(set(excluded) & actual.keys())
        if present:
            raise ValueError(
                f"The environment installs excluded requirements: {', '.join(present)}"
            )
        inspected["excluded_requirements"] = sorted(excluded)
    direct_urls = {
        _distribution(item["name"]): item["direct_url"] for item in inspected["packages"]
    }
    for entry in git_sources:
        try:
            commit = json.loads(direct_urls[_distribution(entry["name"])])["vcs_info"]["commit_id"]
        except (KeyError, TypeError, ValueError):
            commit = None
        if commit != entry["sha"]:
            raise ValueError(
                f"The installed {entry['name']} records commit {commit}, not the pinned "
                f"{entry['sha']}"
            )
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
    """Read the upstream installation instructions, the lock and its registered revisions.

    ``resolution_backend`` is the ``backend`` a resolution of the tool must record, or None
    for a tool that ``install_runtime`` does not build.
    """
    package = files(TOOLS[tool])
    guide = next((item for item in package.iterdir() if item.name.lower() == "install.md"), None)
    if guide is None:
        raise ValueError(f"Installation guide unavailable for {tool}")
    registry = revisions.lock(tool)
    if registry is None:
        document, rows = json.loads(package.joinpath("lock.json").read_text()), []
    else:
        document = copy.deepcopy(registry.raw)
        rows = [
            {"id": revision.id, "source_sha": revision.sha, "adapter_api": revision.adapter_api}
            for revision in registry.revisions
        ]
    return {
        "tool": tool,
        "instructions": guide.read_text(encoding="utf-8"),
        "resolution_backend": BACKENDS[tool].name if tool in BACKENDS else None,
        "revisions": rows,
        "lock": document,
    }


def install_runtime(
    tool: str,
    resolution: str | Path,
    source: Path,
    destination: Path,
    resolution_sha256: str | None = None,
    *,
    conda: str = "conda",
) -> dict:
    """Build or resume a locked Conda prefix from a frozen resolution and a source checkout.

    The checkout's HEAD must be a registered revision of the tool whose adapter API is served.
    ``resolution`` is staged and checked with ``stage_resolution`` and ``validate_resolution``
    and must have been resolved for exactly this checkout (``source_sha``, ``source_tree`` and
    ``pyproject_sha256``, the sha256 of the backend's project file). ``conda`` names the
    executable that creates the prefix from ``conda-explicit.txt``, such as ``micromamba``.
    The destination keeps a copy of the resolution in ``resolution/``; ``installation.json``
    names the checkout, the sha256 of ``resolution.json`` and its profile label, and a
    resume with any other checkout or resolution is refused.
    """
    backend = _backend(tool)
    registry = revisions.lock(tool)
    source = source.resolve(strict=True)
    identity = source_identity(source, backend.project)
    revision = registry.select(identity["source_sha"])
    revision.require_api(import_module(TOOLS[tool]).ADAPTER_API)
    with tempfile.TemporaryDirectory(prefix="protrelay-resolution-") as staging:
        staged = stage_resolution(resolution, resolution_sha256, Path(staging))
        record = validate_resolution(tool, staged)
        differing = sorted(key for key, value in identity.items() if record[key] != value)
        if differing:
            raise ValueError(
                f"The {tool} resolution {record['profile']!r} was resolved for source_sha "
                f"{record['source_sha']}, not for the checkout at {revision.id} "
                f"({revision.sha}): {', '.join(differing)} differ"
            )
        digest = sha256(staged / "resolution.json")
        destination = destination.absolute()
        destination.parent.mkdir(parents=True, exist_ok=True)
        lock = destination.parent / (destination.name + ".install.lock")
        with lock.open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            marker = destination / "installation.json"
            expected = {"source": str(source), "resolution": digest, "profile": record["profile"]}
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
            copies = destination / "resolution"
            _place_resolution(staged, copies)
            prefix = destination / "prefix"
            if not (prefix / "conda-meta/history").is_file():
                subprocess.run(
                    [
                        conda,
                        "create",
                        "-y",
                        "--prefix",
                        str(prefix),
                        "--file",
                        str(copies / "conda-explicit.txt"),
                    ],
                    check=True,
                )
            _install_packages(
                record, copies / "requirements.txt", source, prefix, prefix / "bin/uv", destination
            )
            binding = {
                "kind": "conda",
                "entrypoint": registry.entry or "python",
                "prefix": str(prefix),
                "source": {
                    "checkout": str(source),
                    "revision": record["source_sha"],
                    "resolution": {"profile": record["profile"], "sha256": digest},
                },
            }
            write_json(destination / "binding.json", binding)
            return binding

"""Render controller builds.

A controller is a squashfs file that a container launcher mounts read-only at `/ctl`: the
Python environment of one consuming repository, with the interpreter that uv installs in
`/ctl/python` and the environment that `uv sync --frozen --no-dev` creates in `/ctl/venv`
from the repository's tree at one commit. The tree is bound at `/project` and the install
runs there, so the environment holds the locked dependencies and the repository itself as an
editable install whose links point at `/project`; a launcher binds the project directory of
the site there. The paths of that tree whose change calls for a new controller are the keys
of the profile's `controller.inputs`, which include `pyproject.toml`, `uv.lock` and
`.python-version`; their git object ids identify the build.

`render_controller_script` returns a bash script, `#!/bin/bash`, `set -euo pipefail`,
assignments that carry one build and then the static body `controller_build.sh`. The script
installs the environment inside a base image, packs it and reads it back mounted at `/ctl`
twice: with nothing at `/project`, ProtRelay and the Kit start; with the tree bound
read-only at `/project`, every editable install points at `/project` or below it, the
repository's own distribution is one of them, its package imports from there and the
receipt is written. It then copies the controller and its receipt to a store.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import subprocess
import tomllib
from collections.abc import Iterable, Mapping
from importlib.resources import files
from pathlib import Path, PurePosixPath

from protrelay.runtime.deployment import _host_path, _mapping, _script, _sha256

# A project name: letters, digits, '.', '_' and '-', starting and ending with a letter or digit.
_NAME = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?")
# The input paths that every controller names: they decide the dependencies, the packaging
# metadata and the interpreter.
_REQUIRED_INPUTS = ("pyproject.toml", "uv.lock", ".python-version")


def _git(repo: str | os.PathLike, *args: str) -> str:
    command = ["git", "-C", os.fspath(repo), *args]
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    if done.returncode:
        detail = " ".join(done.stderr.split()) or f"exit status {done.returncode}"
        raise ValueError(f"{' '.join(command)} failed: {detail}")
    return done.stdout


def controller_inputs(repo: str | os.PathLike, paths: Iterable[str], commit: str) -> dict[str, str]:
    """Return `{path: git object id}` for each of `paths` in `commit` of `repo`.

    The ids are what `git rev-parse <commit>:<path>` prints: a blob for a file, a tree for a
    directory. The mapping is in sorted path order. A path is relative to the repository
    root and normalized (no leading `/`, `./`, trailing `/` or `..`); a path that `commit`
    does not hold is refused.
    """
    inputs = {}
    for path in sorted(paths):
        pure = PurePosixPath(path)
        if pure.is_absolute() or str(pure) != path or path == "." or ".." in pure.parts:
            raise ValueError(f"A controller input is a normalized relative path, not {path!r}")
        inputs[path] = _git(repo, "rev-parse", f"{commit}:{path}").strip()
    return inputs


def inputs_id(inputs: Mapping[str, str]) -> str:
    """Return the first 12 hex digits of the sha256 of the `"<path> <oid>\\n"` lines of
    `inputs`, in sorted path order."""
    lines = "".join(f"{path} {inputs[path]}\n" for path in sorted(inputs))
    return hashlib.sha256(lines.encode()).hexdigest()[:12]


def _blob(repo: str, commit: str, path: str) -> str:
    try:
        return _git(repo, "cat-file", "blob", f"{commit}:{path}")
    except ValueError:
        raise ValueError(f"The commit {commit} of {repo} holds no file {path}") from None


def _controller(profile: str | os.PathLike, repo: str) -> dict:
    """Read the facts of one controller build from `profile` and the clean `repo` HEAD."""
    repo = str(PurePosixPath(_host_path(repo, "repo")))
    payload = _mapping(json.loads(Path(profile).read_text()), "profile")
    controller = _mapping(payload.get("controller", {}), "controller")
    paths = _mapping(controller.get("inputs", {}), "controller.inputs")
    if not paths:
        raise ValueError(f"controller.inputs of the profile {profile} names no path")
    for required in _REQUIRED_INPUTS:
        if required not in paths:
            raise ValueError(f"controller.inputs of the profile {profile} lacks {required}")
    if _git(repo, "rev-parse", "--show-prefix").strip():
        raise ValueError(f"The repository {repo} is not the top level of its checkout")
    if _git(repo, "status", "--porcelain"):
        raise ValueError(f"The repository {repo} has uncommitted changes")
    commit = _git(repo, "rev-parse", "--verify", "HEAD^{commit}").strip()
    try:
        name = tomllib.loads(_blob(repo, commit, "pyproject.toml"))["project"]["name"]
    except (tomllib.TOMLDecodeError, KeyError, TypeError):
        name = None
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise ValueError(f"pyproject.toml of {commit} states no valid [project] name: {name!r}")
    python = _blob(repo, commit, ".python-version").strip()
    if not python or len(python.split()) != 1:
        raise ValueError(f".python-version of {commit} names no single interpreter: {python!r}")
    inputs = controller_inputs(repo, paths, commit)
    return {
        "name": name,
        "commit": commit,
        "repo": repo,
        "python": python,
        "inputs": inputs,
        "id": inputs_id(inputs),
    }


def _render(
    controller: Mapping,
    *,
    base: str,
    base_sha256: str,
    store: str,
    work: str,
    apptainer: str,
    mksquashfs: str,
) -> str:
    _sha256(base_sha256, "base_sha256")
    paths = {"base": base, "store": store, "work": work}
    paths = {name: str(PurePosixPath(_host_path(value, name))) for name, value in paths.items()}
    if re.search(r"[,:]", paths["work"]):
        raise ValueError(f"work must not contain ',' or ':': {work!r}")
    assignments = {
        "PR_NAME": controller["name"],
        "PR_COMMIT": controller["commit"],
        "PR_REPO": controller["repo"],
        "PR_PYTHON": controller["python"],
        "PR_ID": controller["id"],
        "PR_INPUTS": json.dumps(controller["inputs"]),
        "PR_BASE": paths["base"],
        "PR_BASE_SHA256": base_sha256,
        "PR_STORE": paths["store"],
        "PR_WORK": paths["work"],
        "PR_APPTAINER": apptainer,
        "PR_MKSQUASHFS": mksquashfs,
    }
    body = files("protrelay.runtime").joinpath("controller_build.sh").read_text()
    return _script((f"{name}={shlex.quote(value)}" for name, value in assignments.items()), body)


def render_controller_script(
    profile: str | os.PathLike,
    repo: str,
    *,
    base: str,
    base_sha256: str,
    store: str,
    work: str,
    apptainer: str = "apptainer",
    mksquashfs: str = "mksquashfs",
) -> str:
    """Return the bash script that builds the controller of `repo` at its HEAD.

    `repo` must be the top level of a clean git checkout (`git status --porcelain` prints
    nothing). The build takes the full HEAD sha, the project name from `[project].name` of
    its `pyproject.toml`, the interpreter from its `.python-version` and the inputs named by
    the keys of `profile`'s `controller.inputs`, which must include `pyproject.toml`,
    `uv.lock` and `.python-version`; nothing else of `profile` is read. The script installs
    the repository editable, with its links pointing at `/project`. `repo`, `base`, `store`
    and `work` are each a `str` holding an absolute POSIX path on the host that runs the
    script; `work` must not contain ',' or ':', since it is part of a bind.
    """
    return _render(
        _controller(profile, repo),
        base=base,
        base_sha256=base_sha256,
        store=store,
        work=work,
        apptainer=apptainer,
        mksquashfs=mksquashfs,
    )

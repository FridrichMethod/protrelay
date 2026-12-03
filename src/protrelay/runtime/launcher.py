"""Render container launchers for the labels of a deployment.

A launcher is a bash script: `#!/bin/bash`, `set -euo pipefail`, assignments that carry
one label's deployment and then the static body `launcher.sh`. The body needs only bash,
coreutils, `flock`, `sha256sum`, `tar`, `df` and Apptainer on the host; it never calls
Python there.
"""

from __future__ import annotations

import re
import shlex
from importlib.resources import files
from pathlib import Path, PurePosixPath

from protrelay.runtime.deployment import Deployment, StoredObject

ENTRIES = {
    "protrelay": ("/ctl/venv/bin/python", "-m", "protrelay"),
    "python": ("/ctl/venv/bin/python",),
    "shk": ("/ctl/venv/bin/shk",),
}

_VARIABLE = re.compile(r"\$(?:\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))")


def _site_expression(expression: str) -> str:
    """Return a double-quoted bash word for a validated site expression.

    Variables expand when the launcher runs. The word expands to the empty string when
    any variable it references is unset or empty, so an expression such as
    `$JOB_TMP/run` cannot silently become `/run` outside an allocation.
    """
    names: list[str] = []

    def braced(match: re.Match[str]) -> str:
        name = match.group(1) or match.group(2)
        if name not in names:
            names.append(name)
        return "${" + name + "}"

    word = _VARIABLE.sub(braced, expression)
    for name in reversed(names):
        word = "${" + name + ":+" + word + "}"
    return f'"{word}"'


def _array(name: str, words: list[str]) -> str:
    return f"{name}=( {' '.join(words)} )" if words else f"{name}=()"


def _object(stored: StoredObject) -> list[str]:
    return [shlex.quote(stored.path), stored.sha256, str(stored.size)]


def _mirror(mirror: str) -> str:
    if not mirror.startswith("/") or ".." in PurePosixPath(mirror).parts:
        raise ValueError(f"mirror must be an absolute POSIX path without '..': {mirror!r}")
    return shlex.quote(mirror)


def render_launcher(
    deployment: Deployment, label: str, entry: str, *, mirror: str | None = None
) -> str:
    """Return the launcher script that runs `entry` inside the image of `label`."""
    if label not in deployment.containers:
        raise ValueError(f"No container is deployed for label {label!r}")
    if entry not in ENTRIES:
        raise ValueError(f"Unknown launcher entry {entry!r}; expected one of {sorted(ENTRIES)}")
    site = deployment.site_runtime
    container = deployment.containers[label]
    sources = [_site_expression(source) for source in site.sources]
    if mirror is not None:
        sources.insert(0, _mirror(mirror))
    bundles = sorted(container.bundles, key=lambda bundle: bundle.guest)
    lines = [
        "#!/bin/bash",
        "set -euo pipefail",
        f"PR_LABEL={shlex.quote(label)}",
        f"PR_APPTAINER={shlex.quote(site.apptainer)}",
        _array("PR_SOURCES", sources),
        f"PR_NODE_CACHE={_site_expression(site.node_cache)}",
        f"PR_JOB_DIR={_site_expression(site.job_dir)}",
        _array("PR_BINDS", [shlex.quote(bind) for bind in site.binds]),
        _array("PR_PASS_ENV", [shlex.quote(name) for name in site.pass_env]),
        f"PR_GPU={1 if container.gpu else 0}",
        _array("PR_IMAGE", _object(container.image)),
        _array("PR_CONTROLLER", _object(deployment.controller)),
        _array(
            "PR_BUNDLES",
            [
                shlex.quote(f"{b.object.path} {b.object.sha256} {b.object.size} {b.guest}")
                for b in bundles
            ],
        ),
        _array(
            "PR_KERNELS",
            [
                shlex.quote(f"{token} {seed.path} {seed.sha256} {seed.size}")
                for token, seed in sorted(container.kernels.items())
            ],
        ),
        _array("PR_ENTRY", [shlex.quote(word) for word in ENTRIES[entry]]),
    ]
    body = files("protrelay.runtime").joinpath("launcher.sh").read_text()
    return "\n".join(lines) + "\n" + body


def write_launchers(
    deployment: Deployment, label: str, directory: Path, *, mirror: str | None = None
) -> dict[str, Path]:
    """Write one executable launcher per entry of `ENTRIES` into `directory`."""
    scripts = {entry: render_launcher(deployment, label, entry, mirror=mirror) for entry in ENTRIES}
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    for entry, text in scripts.items():
        path = directory / entry
        path.write_text(text)
        path.chmod(0o755)
        paths[entry] = path
    return paths

"""Render container launchers for the labels of a deployment.

A launcher is a bash script: `#!/bin/bash`, `set -euo pipefail`, assignments that carry
one label's deployment and then the static body `launcher.sh`. The body needs only bash,
coreutils, `flock`, `sha256sum`, `tar`, `df` and Apptainer on the host; it never calls
Python there.

A campaign mirror holds copies of the objects a set of labels needs, at their paths
relative to a source root, so launchers can read them before the site sources. The mirror
fill and removal scripts are plain bash as well.
"""

from __future__ import annotations

import re
import shlex
from collections.abc import Sequence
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


def mirror_objects(deployment: Deployment, labels: Sequence[str]) -> list[StoredObject]:
    """Return the objects a mirror for `labels` holds, once each and ordered by path.

    These are the controller and, per label, its image, its bundles and every kernel seed.
    """
    objects = {deployment.controller.path: deployment.controller}
    for label in labels:
        if label not in deployment.containers:
            raise ValueError(f"No container is deployed for label {label!r}")
        container = deployment.containers[label]
        listed = [container.image, *(bundle.object for bundle in container.bundles)]
        listed.extend(container.kernels.values())
        for stored in listed:
            known = objects.setdefault(stored.path, stored)
            if known != stored:
                raise ValueError(
                    f"Object path {stored.path!r} names two different objects "
                    f"({known.sha256} and {stored.sha256})"
                )
    return [objects[path] for path in sorted(objects)]


_MIRROR_LINKED = r"""# Succeed when a directory between PR_MIRROR and the object is a symbolic link:
# writing or deleting through it would reach a path outside the mirror.
pr_linked_dir() {
    local rest=$1 prefix=
    while [[ $rest == */* ]]; do
        prefix+=${rest%%/*}
        rest=${rest#*/}
        [[ -L $PR_MIRROR/$prefix ]] && return 0
        prefix+=/
    done
    return 1
}

"""

_MIRROR_FILL = r"""pr_verified() {
    local file=$1 sha=$2 size=$3 actual sum
    [[ -f $file && ! -L $file ]] || return 1
    actual=$(stat -c %s -- "$file") || return 1
    [[ $actual == "$size" ]] || return 1
    sum=$(sha256sum <"$file") || return 1
    [[ ${sum%% *} == "$sha" ]]
}

if ! mkdir -p -- "$PR_MIRROR"; then
    printf 'protrelay mirror: cannot create %s\n' "$PR_MIRROR" >&2
    exit 66
fi
# The marker must be a regular file of the mirror. noclobber creates it with O_EXCL, so
# a symbolic link planted at its name makes the creation fail instead of being followed.
pr_marker="$PR_MIRROR/.protrelay-mirror"
if [[ -L $pr_marker || (-e $pr_marker && ! -f $pr_marker) ]]; then
    printf 'protrelay mirror: cannot place %s in %s: %s\n' .protrelay-mirror "$PR_MIRROR" \
        'it exists and is not a regular file' >&2
    exit 66
fi
if [[ ! -e $pr_marker ]] && ! (set -o noclobber && : >"$pr_marker"); then
    printf 'protrelay mirror: cannot place %s in %s: %s\n' .protrelay-mirror "$PR_MIRROR" \
        'it cannot be created' >&2
    exit 66
fi
for pr_entry in ${PR_OBJECTS[@]+"${PR_OBJECTS[@]}"}; do
    read -r pr_path pr_sha pr_size <<<"$pr_entry"
    pr_target="$PR_MIRROR/$pr_path"
    if pr_linked_dir "$pr_path"; then
        printf 'protrelay mirror: cannot place %s (%s): %s\n' "$pr_path" "$pr_sha" \
            'a directory on its path is a symbolic link' >&2
        exit 66
    fi
    pr_verified "$pr_target" "$pr_sha" "$pr_size" && continue
    pr_done=0
    for pr_root in ${PR_SOURCES[@]+"${PR_SOURCES[@]}"}; do
        [[ -n $pr_root && -f $pr_root/$pr_path ]] || continue
        # Unlink any leftover .partial first: cp writes through an existing symlink.
        if mkdir -p -- "${pr_target%/*}" && ! pr_linked_dir "$pr_path" &&
            rm -f -- "$pr_target.partial" &&
            cp -- "$pr_root/$pr_path" "$pr_target.partial" &&
            pr_verified "$pr_target.partial" "$pr_sha" "$pr_size" &&
            mv -f -T -- "$pr_target.partial" "$pr_target"; then
            pr_done=1
            break
        fi
        # A .partial that cannot be unlinked (a directory) fails this source; the loop
        # goes on and ends in the exit-66 report below.
        rm -f -- "$pr_target.partial" 2>/dev/null || true
    done
    if ((pr_done == 0)); then
        printf 'protrelay mirror: cannot verify %s (%s) from any source\n' \
            "$pr_path" "$pr_sha" >&2
        exit 66
    fi
done
"""

_MIRROR_REMOVE = r"""if [[ ! -f $PR_MIRROR/.protrelay-mirror || -L $PR_MIRROR/.protrelay-mirror ]]; then
    printf 'protrelay mirror: %s holds no .protrelay-mirror marker; nothing removed\n' \
        "$PR_MIRROR" >&2
    exit 78
fi
for pr_path in ${PR_PATHS[@]+"${PR_PATHS[@]}"}; do
    if pr_linked_dir "$pr_path"; then
        printf 'protrelay mirror: %s: %s; nothing removed\n' "$pr_path" \
            'a directory on its path is a symbolic link' >&2
        exit 78
    fi
    # rm -f unlinks a symbolic link itself and cannot remove a directory.
    for pr_name in "$pr_path" "$pr_path.partial"; do
        if [[ -d $PR_MIRROR/$pr_name && ! -L $PR_MIRROR/$pr_name ]]; then
            printf 'protrelay mirror: %s: %s; nothing removed\n' "$pr_name" \
                'it is a directory' >&2
            exit 78
        fi
    done
done
for pr_path in ${PR_PATHS[@]+"${PR_PATHS[@]}"}; do
    if ! rm -f -- "$PR_MIRROR/$pr_path" "$PR_MIRROR/$pr_path.partial"; then
        printf 'protrelay mirror: cannot remove %s; removal stopped, marker kept\n' \
            "$pr_path" >&2
        exit 78
    fi
done
if ! rm -f -- "$PR_MIRROR/.protrelay-mirror"; then
    printf 'protrelay mirror: cannot remove %s; removal stopped\n' .protrelay-mirror >&2
    exit 78
fi
# rmdir removes only empty directories, so a directory holding anything unlisted stays.
for pr_path in ${PR_PATHS[@]+"${PR_PATHS[@]}"}; do
    while [[ $pr_path == */* ]]; do
        pr_path=${pr_path%/*}
        rmdir -- "$PR_MIRROR/$pr_path" 2>/dev/null || break
    done
done
rmdir -- "$PR_MIRROR" 2>/dev/null || true
"""


def render_mirror_fill(deployment: Deployment, labels: Sequence[str], mirror: str) -> str:
    """Return a bash script that fills `mirror` with the objects of `labels`.

    The script creates the marker `MIRROR/.protrelay-mirror` first, as a regular file. It
    keeps an object whose mirror copy is a regular file with the right size and digest;
    otherwise it unlinks any existing `MIRROR/PATH.partial`, copies the object from the
    first source root that holds it to that fresh `MIRROR/PATH.partial`, verifies size and
    digest and renames it over `MIRROR/PATH`, which replaces a symbolic link there rather
    than writing through it. Every failure exits 66 with a `protrelay mirror:` message
    naming the object: the mirror cannot be created, the marker is a symbolic link or not
    a regular file, a directory between the mirror and the object is a symbolic link, or
    no source yields verified bytes.

    The checks guard against links and files already present, not against a concurrent
    writer: a window remains between each check and the write that follows it, which no
    bash script can close. The mirror directories must not be writable by untrusted users.
    """
    quoted = _mirror(mirror)
    objects = mirror_objects(deployment, labels)
    sources = [_site_expression(source) for source in deployment.site_runtime.sources]
    lines = [
        "#!/bin/bash",
        "set -euo pipefail",
        f"PR_MIRROR={quoted}",
        _array("PR_SOURCES", sources),
        _array(
            "PR_OBJECTS",
            [shlex.quote(f"{obj.path} {obj.sha256} {obj.size}") for obj in objects],
        ),
    ]
    return "\n".join(lines) + "\n" + _MIRROR_LINKED + _MIRROR_FILL


def render_mirror_remove(deployment: Deployment, labels: Sequence[str], mirror: str) -> str:
    """Return a bash script that removes the objects of `labels` from `mirror`.

    The script refuses with exit 78, removing nothing, when `MIRROR/.protrelay-mirror` is
    missing, a symbolic link or not a regular file, when a directory between the mirror and
    a listed path is a symbolic link, or when a listed path or its `.partial` is a
    directory. It removes exactly the listed paths and their `.partial` files (a symbolic
    link there is unlinked, never followed), then the marker, then the directories this
    leaves empty; it never deletes a path it does not list. When an unlink fails it stops
    with exit 78 and keeps the marker so that it can run again. Every refusal prints a
    `protrelay mirror:` message.

    The checks guard against links and directories already present, not against a
    concurrent writer: a window remains between each check and the removal that follows
    it, which no bash script can close. The mirror directories must not be writable by
    untrusted users.
    """
    quoted = _mirror(mirror)
    paths = [shlex.quote(obj.path) for obj in mirror_objects(deployment, labels)]
    lines = [
        "#!/bin/bash",
        "set -euo pipefail",
        f"PR_MIRROR={quoted}",
        _array("PR_PATHS", paths),
    ]
    return "\n".join(lines) + "\n" + _MIRROR_LINKED + _MIRROR_REMOVE

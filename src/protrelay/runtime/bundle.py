"""Render asset bundle builds.

A bundle is a squashfs file that a container launcher mounts read-only at its guest,
`/assets/<directory>`: the model files of the labels whose image directory is `<directory>`,
with `SHA256SUMS` at its root. On the site the files lie in a source directory laid out as
the guest shows them. The roles of a bundle are the asset records of the labels' bindings
whose path lies under the guest; a record elsewhere, such as a file of the tool image under
`/opt/protrelay`, belongs to no bundle.

`render_bundle_script` returns a bash script, `#!/bin/bash`, `set -euo pipefail`,
assignments that carry one build and then the static body `bundle_build.sh`. The script
checks every role file, lists the source directory in `SHA256SUMS`, packs it, unpacks the
pack to check it and copies the bundle and its receipt to a store.
"""

from __future__ import annotations

import json
import os
import re
import shlex
from collections.abc import Iterable
from importlib.resources import files
from pathlib import Path, PurePosixPath

from protrelay.runtime.bindings import Binding
from protrelay.runtime.deployment import _host_path, _mapping, _script

# One segment of an object path: a directory or set name is part of the bundle's file name.
_SEGMENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]*")


def _segment(value, where: str) -> str:
    if not isinstance(value, str) or not _SEGMENT.fullmatch(value):
        raise ValueError(f"{where} must match [A-Za-z0-9][A-Za-z0-9._+-]*: {value!r}")
    return value


def bundle_roles(
    profile: str | os.PathLike, labels: Iterable[str], directory: str
) -> dict[str, dict[str, dict]]:
    """Return `{label: {role: {path, sha256, size}}}` for the bundle at `/assets/<directory>`.

    The records are the asset records of each label's binding in `profile` whose path lies
    under the guest `/assets/<directory>`, with `path` relative to the guest. A label named
    twice, without a valid binding or without such a record is refused, as is a relative path
    that two records state with another sha256 or size, a path holding a newline and the path
    `SHA256SUMS`, which the build writes. A label is a binding name: a ProtRelay label or
    another binding of the same tool.
    """
    _segment(directory, "directory")
    guest = PurePosixPath("/assets", directory)
    labels = list(labels)
    if not labels:
        raise ValueError("A bundle needs at least one label")
    payload = _mapping(json.loads(Path(profile).read_text()), "profile")
    bindings = _mapping(payload.get("bindings", {}), "bindings")
    roles: dict[str, dict[str, dict]] = {}
    stated: dict[str, tuple[str, str, dict]] = {}
    for label in labels:
        if label in roles:
            raise ValueError(f"The label {label} is named twice")
        if label not in bindings:
            raise ValueError(f"The profile {profile} has no binding {label!r}")
        roles[label] = {}
        try:
            binding = Binding.parse(_mapping(bindings[label], f"bindings.{label}"))
        except (TypeError, AttributeError) as error:
            raise ValueError(f"bindings.{label} is not a binding: {error}") from None
        for role, record in binding.assets.items():
            path = PurePosixPath(record["path"])
            if guest not in path.parents:
                continue
            relative = str(path.relative_to(guest))
            if "\n" in relative or relative == "SHA256SUMS":
                raise ValueError(f"{label} assets.{role}.path cannot be bundled: {relative!r}")
            entry = {"path": relative, "sha256": record["sha256"], "size": record["size"]}
            if relative in stated and stated[relative][2] != entry:
                other, other_role, _ = stated[relative]
                raise ValueError(
                    f"{label} assets.{role} and {other} assets.{other_role} state {guest}/"
                    f"{relative} with another sha256 or size"
                )
            stated.setdefault(relative, (label, role, entry))
            roles[label][role] = entry
        if not roles[label]:
            raise ValueError(f"The binding {label} names no asset record under {guest}")
    return roles


def render_bundle_script(
    profile: str | os.PathLike,
    labels: Iterable[str],
    *,
    directory: str,
    set_name: str,
    source: str,
    store: str,
    work: str,
    mksquashfs: str = "mksquashfs",
    unsquashfs: str = "unsquashfs",
) -> str:
    """Return the bash script that builds the bundle `/assets/<directory>` of `labels`.

    `directory` is the image directory the labels share. The roles are those of
    `bundle_roles(profile, labels, directory)`. `set_name` names the set of files in the
    bundle's file name. `source` is the directory laid out as the guest shows it; it is not
    read here. `source`, `store` and `work` are each a `str` holding an absolute POSIX path
    on the host that runs the script; `store` and `work` lie outside `source`.
    """
    roles = bundle_roles(profile, labels, directory)
    _segment(set_name, "set")
    paths = {"source": source, "store": store, "work": work}
    paths = {name: PurePosixPath(_host_path(value, name)) for name, value in paths.items()}
    for name in ("store", "work"):
        if paths[name].is_relative_to(paths["source"]):
            raise ValueError(f"{name} must lie outside source: {paths[name]}")
    checked = {entry["path"]: entry for records in roles.values() for entry in records.values()}
    assignments = {
        "PR_LABELS": json.dumps(list(roles)),
        "PR_DIR": directory,
        "PR_SET": set_name,
        "PR_ROLES": json.dumps(roles),
        "PR_FILES": "\n".join(
            f"{entry['sha256']} {entry['size']} {path}" for path, entry in sorted(checked.items())
        ),
        "PR_SOURCE": str(paths["source"]),
        "PR_STORE": str(paths["store"]),
        "PR_WORK": str(paths["work"]),
        "PR_MKSQUASHFS": mksquashfs,
        "PR_UNSQUASHFS": unsquashfs,
    }
    body = files("protrelay.runtime").joinpath("bundle_build.sh").read_text()
    return _script((f"{name}={shlex.quote(value)}" for name, value in assignments.items()), body)

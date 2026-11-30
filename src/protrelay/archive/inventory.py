"""Inventory, verify and restore directory members with portable byte identities."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import stat
from pathlib import Path, PurePosixPath

from protrelay.contracts import identity

from ._paths import canonical_member_path, open_directory, open_file_at


def _file_bytes(entries: list[dict]) -> int:
    return sum(row["size"] for row in entries if row["type"] == "file")


def validate_tree_manifest(manifest: dict) -> None:
    """Validate the sorted members, direct link targets, byte count and content hash."""
    if (
        not isinstance(manifest, dict)
        or set(manifest) != {"entries", "bytes", "content_sha256"}
        or not isinstance(manifest["entries"], list)
    ):
        raise ValueError("Invalid archive inventory fields")
    entries = manifest["entries"]
    kinds = {}
    targets = []
    for row in entries:
        fields = {"path", "type", "mode", "size"}
        if not isinstance(row, dict) or not fields <= row.keys():
            raise ValueError("Invalid archive inventory row")
        name = canonical_member_path(row["path"])
        kind = row["type"]
        if kind == "file":
            fields.add("sha256")
            digest = row.get("sha256")
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError("Invalid archive inventory digest")
        elif kind == "symlink":
            fields.add("link_target")
            try:
                target = canonical_member_path(row.get("link_target"))
            except ValueError as exc:
                raise ValueError(f"Invalid archive symlink at {name}: {exc}") from exc
            if row.get("size") != len(os.fsencode(str(target))):
                raise ValueError("Invalid archive symlink size")
            targets.append(name.parent / target)
        elif kind != "directory" or row.get("size") != 0:
            raise ValueError("Invalid archive inventory member type or directory size")
        if name in kinds or set(row) != fields:
            raise ValueError("Duplicate archive inventory member or unexpected fields")
        if type(row["mode"]) is not int or not 0 <= row["mode"] <= 0o777:
            raise ValueError("Invalid archive inventory mode")
        if type(row["size"]) is not int or row["size"] < 0:
            raise ValueError("Invalid archive inventory member size")
        kinds[name] = kind

    paths = [row["path"] for row in entries]
    if paths != sorted(paths) or kinds.get(PurePosixPath(".")) != "directory":
        raise ValueError("Archive inventory requires a sorted directory root")
    if any(kinds.get(path.parent) != "directory" for path in kinds):
        raise ValueError("Archive inventory member lacks a real parent directory")
    if any(kinds.get(target) != "file" for target in targets):
        raise ValueError("Archive symlink must point directly to a recorded regular file")
    if type(manifest["bytes"]) is not int or manifest["bytes"] != _file_bytes(entries):
        raise ValueError("Archive inventory byte count differs")
    if manifest["content_sha256"] != identity(entries):
        raise ValueError("Archive inventory content digest differs")


def _scan_directory(
    fd: int,
    path: PurePosixPath,
    entries: list[dict],
    restore_parent: os.stat_result | None,
) -> None:
    directory = os.fstat(fd)
    if restore_parent is not None and os.path.samestat(directory, restore_parent):
        raise ValueError("Archive restore must use an isolated destination")
    entries.append(
        {
            "path": str(path),
            "type": "directory",
            "mode": stat.S_IMODE(directory.st_mode),
            "size": 0,
        }
    )
    for name in os.listdir(fd):
        child = path / name
        info = os.stat(name, dir_fd=fd, follow_symlinks=False)
        if stat.S_ISDIR(info.st_mode):
            with open_directory(Path(name), dir_fd=fd) as subdir:
                _scan_directory(subdir, child, entries, restore_parent)
        elif stat.S_ISREG(info.st_mode):
            with open_file_at(fd, name) as stream:
                info = os.fstat(stream.fileno())
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
                after = os.fstat(stream.fileno())
                if (
                    info.st_size != after.st_size
                    or info.st_mode != after.st_mode
                    or info.st_mtime_ns != after.st_mtime_ns
                    or info.st_ctime_ns != after.st_ctime_ns
                ):
                    raise ValueError(f"Archive member changed during inventory: {child}")
                entries.append(
                    {
                        "path": str(child),
                        "type": "file",
                        "mode": stat.S_IMODE(info.st_mode),
                        "size": info.st_size,
                        "sha256": digest,
                    }
                )
        elif stat.S_ISLNK(info.st_mode):
            target = os.readlink(name, dir_fd=fd)
            entries.append(
                {
                    "path": str(child),
                    "type": "symlink",
                    "mode": stat.S_IMODE(info.st_mode),
                    "size": len(os.fsencode(target)),
                    "link_target": target,
                }
            )
        else:
            raise ValueError(f"Unsupported archive member: {child}")


def _inventory(fd: int, restore_parent: os.stat_result | None = None) -> dict:
    entries: list[dict] = []
    _scan_directory(fd, PurePosixPath("."), entries, restore_parent)
    entries.sort(key=lambda row: row["path"])
    manifest = {
        "entries": entries,
        "bytes": _file_bytes(entries),
        "content_sha256": identity(entries),
    }
    validate_tree_manifest(manifest)
    return manifest


def inventory_tree(root: Path) -> dict:
    """Record each directory, regular file and direct file symlink under a physical root."""
    with open_directory(root) as fd:
        return _inventory(fd)


def _verify(manifest: dict, fd: int, restore_parent: os.stat_result | None = None) -> dict:
    if _inventory(fd, restore_parent) != manifest:
        raise ValueError("Archive payload differs from its inventory")
    return {
        "status": "verified",
        "content_sha256": manifest["content_sha256"],
        "bytes": manifest["bytes"],
    }


def verify_tree(manifest: dict, root: Path) -> dict:
    """Require exact member, byte, link and mode identity at the supplied root."""
    validate_tree_manifest(manifest)
    with open_directory(root) as fd:
        return _verify(manifest, fd)


def _copy_members(entries: list[dict], source: int, dest: int) -> None:
    # Paths are sorted. Parents exist before children and stay writable until
    # their recorded permissions are restored in the final bottom-up pass.
    directories = []
    for row in entries:
        path = Path(row["path"])
        if row["type"] == "directory":
            directories.append((path, row["mode"]))
            if path == Path("."):
                continue
        with open_directory(path.parent, dir_fd=dest) as parent:
            if row["type"] == "directory":
                os.mkdir(path.name, mode=0o700, dir_fd=parent)
            elif row["type"] == "symlink":
                os.symlink(row["link_target"], path.name, dir_fd=parent)
            else:
                with (
                    open_directory(path.parent, dir_fd=source) as origin,
                    open_file_at(origin, path.name) as src,
                ):
                    fd = os.open(
                        path.name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=parent
                    )
                    with os.fdopen(fd, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                        dst.flush()
                        os.fchmod(dst.fileno(), row["mode"])
    for path, mode in reversed(directories):
        with open_directory(path, dir_fd=dest) as directory:
            os.fchmod(directory, mode)


def restore_tree(manifest: dict, root: Path, destination: Path) -> dict:
    """Restore to a new, isolated directory. Preserve partial copies on failure."""
    root, destination = Path(root), Path(destination)
    validate_tree_manifest(manifest)
    target = Path.cwd() / destination
    if target == target.parent:
        raise ValueError("Archive restore destination already exists")
    with open_directory(target.parent) as parent:
        try:
            os.stat(target.name, dir_fd=parent, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise ValueError("Archive restore destination already exists")
        with open_directory(root) as source:
            # Reject a destination parent reachable inside the source, including
            # through another mount or another spelling of its physical path.
            _verify(manifest, source, restore_parent=os.fstat(parent))
            try:
                os.mkdir(target.name, mode=0o700, dir_fd=parent)
            except FileExistsError as exc:
                raise ValueError("Archive restore destination already exists") from exc
            with open_directory(Path(target.name), dir_fd=parent) as dest:
                _copy_members(manifest["entries"], source, dest)
    verify_tree(manifest, root)
    return {
        **verify_tree(manifest, destination),
        "source_unchanged": True,
        "destination": str(destination),
    }

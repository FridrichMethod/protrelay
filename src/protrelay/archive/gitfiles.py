"""Retrieve hash-bound bytes from explicitly selected local Git objects."""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
from pathlib import Path, PurePath

from ._paths import open_directory
from .members import ByteIdentity, _member_name


def _git(repository: Path, *args: str, input_bytes: bytes | None = None) -> bytes:
    repository = Path(repository).absolute()
    with open_directory(repository):
        dot_git = repository / ".git"
        if dot_git.is_symlink():
            raise ValueError(f"Unexpected Git directory symlink in {repository}")
        # --git-dir also accepts a linked worktree's .git file. Setting it
        # explicitly prevents Git from discovering a different parent repository.
        git_dir = dot_git if dot_git.exists() else repository
        env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
        env.update(GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL="", GIT_OPTIONAL_LOCKS="0", LC_ALL="C")
        result = subprocess.run(
            ["git", "--no-replace-objects", "--literal-pathspecs", f"--git-dir={git_dir}", *args],
            cwd=repository,
            env=env,
            input=input_bytes,
            capture_output=True,
            check=False,
            timeout=60,
        )
    if result.returncode:
        detail = os.fsdecode(result.stderr).strip()
        # Git can exit fatally for an absent promised object when fetching is
        # disabled, instead of returning the ordinary batch "missing" record.
        if "from promisor remote" in detail:
            raise FileNotFoundError(f"Missing local Git object in {repository}: {detail}")
        raise ValueError(f"Cannot read local Git repository {repository}: {detail}")
    return result.stdout


def _object_size(repository: Path, oid: str, kind: str) -> int:
    if not isinstance(oid, str) or not re.fullmatch(r"(?:[a-f0-9]{40}|[a-f0-9]{64})", oid):
        raise ValueError(f"Expected a full Git {kind} object ID")
    info = _git(repository, "cat-file", "--batch-check", input_bytes=f"{oid}\n".encode()).split()
    if info == [oid.encode(), b"missing"]:
        raise FileNotFoundError(f"Missing local Git {kind} {oid}")
    if len(info) != 3 or info[:2] != [oid.encode(), kind.encode()]:
        raise ValueError(f"Expected an exact Git {kind} object for {oid}")
    return int(info[2])


def _read_blob(repository: Path, oid: str, expected: ByteIdentity | str) -> bytes:
    size = _object_size(repository, oid, "blob")
    if isinstance(expected, str):
        expected = ByteIdentity(size, expected)
    if size != expected.size:
        raise ValueError(f"Byte identity differs for Git blob {oid}")
    data = _git(repository, "cat-file", "blob", oid)
    expected._check(len(data), hashlib.sha256(data).hexdigest(), f"Git blob {oid}")
    return data


def read_git_blob(repository: Path, *, oid: str, expected: ByteIdentity) -> bytes:
    """Read an exact blob OID and verify its recorded byte count and digest."""
    if not isinstance(expected, ByteIdentity):
        raise TypeError("Git blob requires a byte count and SHA-256")
    return _read_blob(repository, oid, expected)


def read_git_file(
    repository: Path, *, commit: str, relative_path: str | PurePath, expected: ByteIdentity | str
) -> bytes:
    """Verify a regular file in an exact commit by byte identity or recorded SHA-256."""
    name = str(_member_name(relative_path))
    _object_size(repository, commit, "commit")
    entry = _git(repository, "ls-tree", "-z", "--full-tree", commit, "--", name)
    if not entry:
        raise FileNotFoundError(f"Missing {name} in Git commit {commit}")
    metadata, path = entry.removesuffix(b"\x00").split(b"\t", 1)
    mode, kind, oid = metadata.split()
    if mode not in (b"100644", b"100755") or kind != b"blob" or os.fsdecode(path) != name:
        raise ValueError(f"Expected a regular file at {commit}:{name}")
    return _read_blob(repository, oid.decode(), expected)

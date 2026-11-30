"""Descriptor-relative access to physical archive paths on POSIX systems."""

import errno
import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import BinaryIO


def canonical_member_path(value: str) -> PurePosixPath:
    """Parse the archive's portable relative path grammar, including the root '.'."""
    if not isinstance(value, str) or not value or "\\" in value or "\x00" in value:
        raise ValueError("Invalid archive member path")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or str(path) != value:
        raise ValueError("Archive member path must be canonical and relative")
    return path


@contextmanager
def open_directory(path: Path, *, dir_fd: int | None = None) -> Iterator[int]:
    """Open each directory component without following symlinks, pinning the result."""
    path = Path(path)
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    if dir_fd is None:
        path = Path.cwd() / path
        fd = os.open(path.anchor, flags)
        parts = path.parts[1:]
    else:
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Expected a relative archive directory")
        fd = os.dup(dir_fd)
        parts = path.parts
    try:
        for part in parts:
            try:
                child = os.open(part, flags, dir_fd=fd)
            except OSError as exc:
                if exc.errno in (errno.ENOTDIR, errno.ELOOP):
                    raise ValueError(
                        f"Expected directory, found a file or symlink: {path}"
                    ) from exc
                raise
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


@contextmanager
def open_file_at(parent_fd: int, name: str) -> Iterator[BinaryIO]:
    """Open a single regular file in a pinned directory without following links."""
    # O_NONBLOCK avoids waiting on a FIFO substituted between stat and open.
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    if not stat.S_ISREG(os.stat(name, dir_fd=parent_fd, follow_symlinks=False).st_mode):
        raise ValueError(f"Expected a regular file, found a symlink or other member: {name}")
    try:
        fd = os.open(name, flags, dir_fd=parent_fd)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"Unexpected archive file symlink: {name}") from exc
        raise
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"Expected a regular archive file: {name}")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            yield stream
    finally:
        os.close(fd)

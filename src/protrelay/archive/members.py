"""Verify file, gzip and byte-range representations under an explicit archive root."""

from __future__ import annotations

import gzip
import hashlib
import os
import re
import zlib
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePath
from typing import BinaryIO

from ._paths import canonical_member_path, open_directory, open_file_at

_CHUNK_SIZE = 1024 * 1024


@dataclass(frozen=True)
class ByteIdentity:
    """The byte count and lowercase SHA-256 of one recorded representation."""

    size: int
    sha256: str

    def __post_init__(self) -> None:
        if type(self.size) is not int or self.size < 0:
            raise ValueError("Byte identity requires a nonnegative integer size")
        if not isinstance(self.sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", self.sha256):
            raise ValueError("Byte identity requires a lowercase SHA-256 digest")

    def _check(self, size: int, digest: str, label: str) -> None:
        if size != self.size or digest != self.sha256:
            raise ValueError(f"Byte identity differs for {label}")


def _member_name(relative_path: str | PurePath) -> Path:
    if isinstance(relative_path, PurePath):
        relative_path = str(relative_path)
    name = canonical_member_path(relative_path)
    if not name.parts:
        raise ValueError("Expected a relative file path")
    return Path(name)


@contextmanager
def _open_member(root: Path, relative_path: str | PurePath) -> Iterator[tuple[Path, BinaryIO]]:
    path = Path(root).absolute() / _member_name(relative_path)
    with open_directory(path.parent) as directory, open_file_at(directory, path.name) as stream:
        yield path, stream


class _HashingReader:
    """Count and hash the bytes consumed from a stream, including gzip framing."""

    def __init__(self, stream: BinaryIO):
        self.stream = stream
        self.size = 0
        self.digest = hashlib.sha256()

    def read(self, size: int) -> bytes:
        chunk = self.stream.read(size)
        self.size += len(chunk)
        self.digest.update(chunk)
        return chunk


def _verify_stream(stream: BinaryIO, expected: ByteIdentity, label: str) -> None:
    reader = _HashingReader(stream)
    while reader.read(_CHUNK_SIZE):
        if reader.size > expected.size:
            raise ValueError(f"Byte count exceeds recorded size for {label}")
    expected._check(reader.size, reader.digest.hexdigest(), label)


def verify_file(root: Path, relative_path: str | PurePath, expected: ByteIdentity) -> Path:
    """Verify a regular file and return its physical path in the supplied root."""
    with _open_member(root, relative_path) as (path, stream):
        _verify_stream(stream, expected, str(path))
        return path


def verify_gzip(
    root: Path, relative_path: str | PurePath, *, stored: ByteIdentity, decoded: ByteIdentity
) -> None:
    """Verify all stored and decoded bytes from a single open gzip file."""
    with _open_member(root, relative_path) as (path, stream):
        if stored.size == 0 or os.fstat(stream.fileno()).st_size != stored.size:
            raise ValueError(f"Invalid stored gzip size for {path}")
        outer = _HashingReader(stream)
        try:
            with gzip.GzipFile(fileobj=outer, mode="rb") as uncompressed:
                _verify_stream(uncompressed, decoded, f"{path} (decoded)")
        except (gzip.BadGzipFile, EOFError, zlib.error) as exc:
            raise ValueError(f"Invalid gzip data in {path}") from exc
        stored._check(outer.size, outer.digest.hexdigest(), f"{path} (stored)")


def read_range(
    root: Path, relative_path: str | PurePath, *, offset: int, expected: ByteIdentity
) -> bytes:
    """Read and verify an exact byte interval, including any newline bytes."""
    if type(offset) is not int or offset < 0:
        raise ValueError("Byte range requires a nonnegative integer offset")
    with _open_member(root, relative_path) as (path, stream):
        if offset + expected.size > os.fstat(stream.fileno()).st_size:
            raise ValueError(f"Byte range exceeds file size for {path}")
        stream.seek(offset)
        data = stream.read(expected.size)
    expected._check(len(data), hashlib.sha256(data).hexdigest(), f"{path} at {offset}")
    return data

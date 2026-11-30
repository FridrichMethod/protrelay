"""Verify archived representations using explicit roots and byte identities."""

import gzip
import hashlib
import os
from dataclasses import replace
from pathlib import Path

import pytest

from protrelay.archive.members import ByteIdentity, read_range, verify_file, verify_gzip
from protrelay.contracts import Artifact


def identity(data):
    return ByteIdentity(len(data), hashlib.sha256(data).hexdigest())


@pytest.mark.parametrize(
    "size,sha",
    [
        (-1, "0" * 64),
        (True, "0" * 64),
        (1.0, "0" * 64),
        (1, "ab"),
        (1, "A" * 64),
        (1, "g" * 64),
        (1, None),
    ],
)
def test_invalid_identity(size, sha):
    with pytest.raises(ValueError):
        ByteIdentity(size, sha)


def test_verify_file(tmp_path):
    path = tmp_path / "output.dat"
    path.write_bytes(b"payload")
    expected = identity(b"payload")
    assert verify_file(tmp_path, Path("output.dat"), expected) == path
    for changed in [replace(expected, size=8), identity(b"corrupt")]:
        with pytest.raises(ValueError):
            verify_file(tmp_path, "output.dat", changed)
    with pytest.raises(FileNotFoundError):
        verify_file(tmp_path, "absent", expected)


@pytest.mark.parametrize("name", ["/tmp/a", "../x", "./x", "d//x", "x/", ".", "", "a\\x", "x\x00"])
def test_invalid_relative_name(tmp_path, name):
    with pytest.raises(ValueError):
        verify_file(tmp_path, name, identity(b""))


def test_symlinks_in_physical_path_and_file_type(tmp_path):
    root = tmp_path / "payload"
    root.mkdir()
    (root / "file").write_bytes(b"x")
    (root / "alias").symlink_to("file")
    (tmp_path / "directory-link").symlink_to(root)
    os.mkfifo(root / "pipe")
    for bound, member in [
        (root, "alias"),
        (tmp_path, "directory-link/file"),
        (tmp_path / "directory-link", "file"),
        (tmp_path, "payload"),
        (root, "pipe"),
    ]:
        with pytest.raises(ValueError):
            verify_file(bound, member, identity(b"x"))
    assert Artifact.from_path("legacy link", root / "alias").verify() == root / "alias"


def test_ranges_include_newline_and_empty_endpoint(tmp_path):
    (tmp_path / "rows").write_bytes(b"x\nline\n")
    assert read_range(tmp_path, "rows", offset=2, expected=identity(b"line\n")) == b"line\n"
    assert read_range(tmp_path, "rows", offset=7, expected=identity(b"")) == b""
    for offset, data in [(-1, b""), (True, b""), (8, b""), (6, b"\nX"), (2, b"nope\n")]:
        with pytest.raises(ValueError):
            read_range(tmp_path, "rows", offset=offset, expected=identity(data))


def test_gzip_stored_and_decoded_identities(tmp_path):
    content = b"archived member\n" * 70000
    data = gzip.compress(content) + gzip.compress(b"tail") + b"\x00" * 5
    (tmp_path / "member.gz").write_bytes(data)
    stored, decoded = identity(data), identity(content + b"tail")
    assert verify_gzip(tmp_path, "member.gz", stored=stored, decoded=decoded) is None
    for outer, inner in [
        (replace(stored, sha256="0" * 64), decoded),
        (replace(stored, size=1), decoded),
        (stored, replace(decoded, sha256="0" * 64)),
        (stored, replace(decoded, size=1)),
    ]:
        with pytest.raises(ValueError):
            verify_gzip(tmp_path, "member.gz", stored=outer, decoded=inner)


@pytest.mark.parametrize("damage", ["crc", "truncate", "empty"])
def test_gzip_requires_complete_representation(tmp_path, damage):
    data = bytearray(gzip.compress(b"hello"))
    if damage == "crc":
        data[-8] ^= 1
    elif damage == "truncate":
        del data[-1:]
    else:
        data.clear()
    (tmp_path / "member.gz").write_bytes(data)
    with pytest.raises(ValueError):
        verify_gzip(
            tmp_path,
            "member.gz",
            stored=identity(data),
            decoded=identity(b"" if damage == "empty" else b"hello"),
        )

"""Temporary consumer-readable views of content-addressed checkpoint objects.

A checkpoint stores each artifact as `objects/<sha256>` with no suffix, while tool
readers and native loaders dispatch on the file suffix and on compression. An
`ObjectView` is a verified physical file with a suffix chosen from the declared
format, the content, or a known role. The object and the view are both digest
checked; `converted` is True when the view holds different bytes (a decompressed
copy), in which case `source_sha256` and `sha256` differ and are reported together.
"""

from __future__ import annotations

import bz2
import gzip
import hashlib
import io
import lzma
import os
import re
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Self

from protrelay.contracts import Artifact, file_digest

DEFAULT_MAX_DECOMPRESSED_BYTES = 4 * 2**30
_CHUNK = 1 << 20

#: Declared format name to file suffix. A declared string that starts with a dot is used as is.
FORMAT_SUFFIXES = {
    "cif": ".cif",
    "mmcif": ".cif",
    "pdb": ".pdb",
    "json": ".json",
    "npz": ".npz",
    "npy": ".npy",
    "fasta": ".fa",
    "fa": ".fa",
    "a3m": ".a3m",
    "csv": ".csv",
    "tsv": ".tsv",
    "txt": ".txt",
    "tar": ".tar",
}
#: Roles emitted by the adapters whose content is not recognizable from its bytes.
ROLE_SUFFIXES = (
    (re.compile(r"a3m(_.*)?$"), ".a3m"),
    (re.compile(r"sequences(_[0-9]+)?$"), ".fa"),
)
_SUFFIX = re.compile(r"\.[A-Za-z0-9]+(\.[A-Za-z0-9]+)?")
# Sequence text that content sniffing cannot tell apart; a declaration decides among them.
_SEQUENCE_TEXT = {".fa", ".a3m"}


def _decoder(compression: str) -> Callable[[BinaryIO], BinaryIO]:
    if compression == "gz":
        return lambda stream: gzip.GzipFile(fileobj=stream, mode="rb")
    if compression == "bz2":
        return lambda stream: bz2.BZ2File(stream, "rb")
    if compression == "xz":
        return lambda stream: lzma.LZMAFile(stream, "rb")
    if compression == "zst":
        try:
            from compression import zstd  # Python 3.14 and later

            return lambda stream: zstd.ZstdFile(stream, "rb")
        except ImportError:
            pass
        try:
            import zstandard

            return lambda stream: zstandard.ZstdDecompressor().stream_reader(stream)
        except ImportError:
            pass
        raise ValueError("No zstd decoder is available; decompress the object elsewhere")
    raise ValueError(f"Unsupported compression {compression!r}")


class _Decoded:
    """A decoder stream whose failures are a ``ValueError`` that names the stored object."""

    def __init__(self, stream: BinaryIO, compression: str, sha256: str):
        self._stream = stream
        self._what = f"Object {sha256} is not a valid {compression} stream"

    def read(self, size: int = -1) -> bytes:
        try:
            return self._stream.read(size)
        except Exception as exc:  # decoders raise EOFError, OSError, LZMAError, zlib.error, ...
            if isinstance(exc, OSError) and exc.errno is not None:
                raise  # an input error of the file system, not a corrupt stream
            raise ValueError(f"{self._what}: {exc}") from exc

    def __enter__(self) -> Self:
        self._stream.__enter__()
        return self

    def __exit__(self, *exc) -> None:
        self._stream.__exit__(*exc)


def _decoded(raw: BinaryIO, compression: str, sha256: str) -> _Decoded:
    return _Decoded(_decoder(compression)(raw), compression, sha256)


_MAGIC = (
    (b"\x1f\x8b", "gz"),
    (b"BZh", "bz2"),
    (b"\xfd7zXZ\x00", "xz"),
    (b"\x28\xb5\x2f\xfd", "zst"),
)
_COMPRESSION_SUFFIX = {"gz": ".gz", "bz2": ".bz2", "xz": ".xz", "zst": ".zst"}


def _compression(head: bytes) -> str | None:
    for magic, name in _MAGIC:
        if head.startswith(magic):
            return name
    return None


def _sniff(head: bytes) -> str | None:
    """Suffix for already decompressed leading bytes, or None when unrecognized."""
    if len(head) > 262 and head[257:262] == b"ustar":
        return ".tar"
    if head.startswith(b"\x93NUMPY"):
        return ".npy"
    if head.startswith(b"PK\x03\x04"):
        return ".npz"
    try:
        text = head.decode("ascii")
    except UnicodeDecodeError:
        return None
    stripped = text.lstrip()
    if stripped.startswith("data_") or re.match(r"(#[^\n]*\n\s*)+data_", stripped):
        return ".cif"
    if stripped[:1] in ("{", "["):
        return ".json"
    first = [line for line in text.splitlines() if line.strip()][:20]
    if any(
        re.match(r"(ATOM  |HETATM|HEADER|CRYST1|MODEL |REMARK|TER|END)", line) for line in first
    ):
        return ".pdb"
    if stripped.startswith(">"):
        return ".fa"
    return None


def _declared_suffix(format: str | None) -> str | None:
    if format is None:
        return None
    if format.startswith("."):
        if not _SUFFIX.fullmatch(format):
            raise ValueError(f"Invalid suffix {format!r}")
        return format
    try:
        return FORMAT_SUFFIXES[format.lower()]
    except KeyError:
        raise ValueError(f"Unknown format {format!r}; give a suffix such as '.cif'") from None


def _role_suffix(role: str) -> str | None:
    for pattern, suffix in ROLE_SUFFIXES:
        if pattern.fullmatch(role):
            return suffix
    return None


def _choose(sniffed: str | None, formats: tuple[str, ...], role: str) -> str | None:
    """The suffix for sniffed content under the suffixes a declaration accepts."""
    if not formats or sniffed in formats:
        return sniffed
    if sniffed is None or (sniffed in _SEQUENCE_TEXT and formats[0] in _SEQUENCE_TEXT):
        return formats[0]
    raise ValueError(
        f"Content of {role} looks like {sniffed} but its declaration accepts {formats}"
    )


def _copy_digest(source: BinaryIO, target: BinaryIO, limit: int | None) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    while chunk := source.read(_CHUNK):
        size += len(chunk)
        if limit is not None and size > limit:
            raise ValueError(f"Decompressed object exceeds {limit} bytes")
        digest.update(chunk)
        target.write(chunk)
    return digest.hexdigest(), size


def _create(target: Path) -> BinaryIO:
    """Create ``target`` exclusively for writing and reading; it is never a followed link."""
    flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    return os.fdopen(os.open(target, flags, 0o600), "w+b")


def _is_regular(path: Path) -> bool:
    """True for a regular file that is not a link (a dangling link is not a file at all)."""
    return path.is_file() and not path.is_symlink()


class _Hashed(io.RawIOBase):
    """A forward-only reader that hashes the bytes that pass through it."""

    def __init__(self, stream: BinaryIO):
        self._stream = stream
        self._digest = hashlib.sha256()

    def readable(self) -> bool:
        return True

    def close(self) -> None:
        """A decoder that closes its source must not stop the final read of the digest."""

    def readinto(self, buffer) -> int:
        count = self._stream.readinto(buffer)
        self._digest.update(memoryview(buffer)[:count])
        return count

    def hexdigest(self) -> str:
        """The digest of everything the stream held; reads what a decoder left unread."""
        while self.read(_CHUNK):
            pass
        return self._digest.hexdigest()


class _Discard:
    def write(self, chunk: bytes) -> None:
        pass


def _decompressed_digest(source: Path, compression: str, sha256: str, limit: int | None) -> str:
    """The SHA-256 of the decompressed bytes of ``source``, read without storing them."""
    with source.open("rb") as raw, _decoded(raw, compression, sha256) as plain:
        return _copy_digest(plain, _Discard(), limit)[0]


@dataclass
class ObjectView:
    """A verified physical file for one checkpoint object; release it with `close`."""

    role: str
    object_path: Path
    source_sha256: str
    path: Path
    sha256: str
    suffix: str
    compression: str | None  # compression of the view's bytes, if any
    converted: bool  # the view holds different bytes than the object
    _cleanup: list[Path] = field(default_factory=list, repr=False)

    def artifact(self, role: str | None = None) -> Artifact:
        """The view as an Artifact (its own digest), usable with `stage_inputs`."""
        return Artifact(role or self.role, str(self.path), self.sha256)

    def verify(self) -> Path:
        if file_digest(self.path) != self.sha256:
            raise ValueError(f"View of {self.role} changed")
        return self.path

    def close(self) -> None:
        """Remove the view and any directory this module created; safe to repeat."""
        while self._cleanup:
            path = self._cleanup.pop()
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
            else:
                path.unlink(missing_ok=True)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def object_view(
    artifact: Artifact,
    *,
    format: str | None = None,
    decompress: bool = False,
    directory: Path | None = None,
    expected_view_sha256: str | None = None,
    max_decompressed_bytes: int | None = DEFAULT_MAX_DECOMPRESSED_BYTES,
    formats: tuple[str, ...] = (),
    reuse: bool = False,
) -> ObjectView:
    """Materialize `artifact` (an `objects/<sha>` file) under a name readers can dispatch on.

    The object is verified against `artifact.sha256` before and after copying. The
    suffix comes from `format` (a name such as `cif` or a suffix such as `.cif`), else
    from the content, else from the role. A compressed object keeps its compression
    suffix (`.cif.gz`) and its bytes, unless `decompress` is set; that produces the
    decompressed bytes, a different digest (`converted` True) and the suffix of the
    inner format. `expected_view_sha256` pins the decompressed digest when the caller
    knows it. gzip, bzip2 and xz are always readable; zstd needs a decoder. The view
    is read only and lives in `directory` (created and removed with the view when
    omitted). A truncated or corrupt compressed object raises a ``ValueError`` that names
    its digest, also while the inner format is being sniffed.

    `formats` are the suffixes a declaration accepts for the role. Content that sniffs
    to one of them keeps it, content that cannot be sniffed (or sequence text) takes the
    first, and any other content raises. `reuse` accepts an existing file of the view's
    name in `directory` when its digest is right, so two roles with the same digest share
    one file; a reused file is never removed by this view. The right digest of a
    decompressed view is `expected_view_sha256` when given and otherwise the digest of the
    decompressed object, which is read again without being stored.
    """
    source = Path(artifact.path)
    if file_digest(source) != artifact.sha256:
        raise ValueError(f"Object content changed for {artifact.role}")
    declared = _declared_suffix(format)
    with source.open("rb") as stream:
        head = stream.read(512)
    compression = _compression(head)
    if compression is None:
        suffix = declared or _choose(_sniff(head), formats, artifact.role)
        suffix = suffix or _role_suffix(artifact.role)
        inner = suffix
    else:
        inner = declared
        if inner is None:
            with source.open("rb") as raw, _decoded(raw, compression, artifact.sha256) as plain:
                inner = _choose(_sniff(plain.read(512)), formats, artifact.role)
                inner = inner or _role_suffix(artifact.role)
        suffix = inner
    if suffix is None:
        raise ValueError(
            f"Cannot determine the format of {artifact.role}; declare format='cif', '.pdb', ..."
        )
    created: list[Path] = []
    if directory is None:
        folder = Path(tempfile.mkdtemp(prefix="protrelay-object-"))
        created.append(folder)
    else:
        folder = Path(directory)
        folder.mkdir(parents=True, exist_ok=True)
    try:
        converted = compression is not None and decompress
        if compression is None and suffix.endswith(tuple(_COMPRESSION_SUFFIX.values())):
            raise ValueError(f"Object {artifact.role} is not compressed but format says {suffix}")
        if converted and inner.endswith(_COMPRESSION_SUFFIX[compression]):
            suffix = inner = inner.removesuffix(_COMPRESSION_SUFFIX[compression])
        if compression is not None and not converted:
            ending = _COMPRESSION_SUFFIX[compression]
            suffix = inner if inner.endswith(ending) else inner + ending
        target = folder / (artifact.sha256 + suffix)
        if os.path.lexists(target):
            if not reuse or not _is_regular(target):
                raise FileExistsError(target)
            if not converted:
                known = artifact.sha256
            elif expected_view_sha256 is not None:
                known = expected_view_sha256
            else:
                known = _decompressed_digest(
                    source, compression, artifact.sha256, max_decompressed_bytes
                )
            if file_digest(target) != known:
                raise FileExistsError(target)
            return ObjectView(
                role=artifact.role,
                object_path=source,
                source_sha256=artifact.sha256,
                path=target,
                sha256=known,
                suffix=suffix,
                compression=None if converted else compression,
                converted=converted,
                _cleanup=[],
            )
        with _create(target) as out:
            created.insert(0, target)
            if converted:
                with source.open("rb") as raw:
                    seen = _Hashed(raw)
                    with _decoded(seen, compression, artifact.sha256) as plain:
                        view_digest, _ = _copy_digest(plain, out, max_decompressed_bytes)
                    # The bytes that were decoded are the bytes that were verified.
                    if seen.hexdigest() != artifact.sha256:
                        raise ValueError(f"Object {artifact.role} changed while materializing")
                if expected_view_sha256 is not None and view_digest != expected_view_sha256:
                    raise ValueError(
                        f"Decompressed {artifact.role} differs from the expected digest"
                    )
            else:
                with source.open("rb") as raw:
                    written, _ = _copy_digest(raw, out, None)
                if written != artifact.sha256:
                    raise ValueError(f"Object {artifact.role} changed while materializing")
                view_digest = artifact.sha256
                if expected_view_sha256 not in (None, view_digest):
                    raise ValueError(f"View of {artifact.role} differs from the expected digest")
            # The file that was written is read back and checked before it is made read only.
            out.flush()
            out.seek(0)
            if hashlib.file_digest(out, "sha256").hexdigest() != view_digest:
                raise ValueError(f"View of {artifact.role} changed while materializing")
            os.fchmod(out.fileno(), 0o444)
    except BaseException:
        for path in created:
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
            else:
                path.unlink(missing_ok=True)
        raise
    return ObjectView(
        role=artifact.role,
        object_path=source,
        source_sha256=artifact.sha256,
        path=target,
        sha256=view_digest,
        suffix=suffix,
        compression=None if converted else compression,
        converted=converted,
        _cleanup=created,
    )


__all__ = ["ObjectView", "object_view"]

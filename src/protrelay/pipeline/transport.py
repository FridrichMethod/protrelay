"""Read return checkpoints and decompress transported gzip artifacts.

A return checkpoint stores each artifact as ``objects/<sha256><suffix>`` with the suffix of
its native file (``protrelay.execution.checkpoints.object_locator``), and a Kit return pulls
the same files, so tools read the stored objects in place. Decompression is a conversion: the
copy holds other bytes, has another digest, and is reported in a ``Conversion`` record that
keeps the digest of the stored object.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import os
import tempfile
import zlib
from collections.abc import Collection
from dataclasses import dataclass, replace
from pathlib import Path
from typing import BinaryIO

from protrelay.contracts import (
    DEFAULT_MAX_DECOMPRESSED_BYTES,
    Artifact,
    ToolResult,
    file_digest,
    wire,
)
from protrelay.contracts.roles import role_matches
from protrelay.execution.checkpoints import object_locator

from .manifests import worker_results

_CHECKSUMS = "SHA256SUMS"
_CHUNK = 1 << 20


@dataclass(frozen=True)
class Conversion:
    """One artifact whose decompressed copy holds different bytes than the stored object."""

    role: str
    source_sha256: str
    sha256: str
    path: str


def _wants(decompress: bool | Collection[str], role: str) -> bool:
    if isinstance(decompress, bool):
        return decompress
    return any(role_matches(entry, role) for entry in decompress)


def _gunzip(data: bytes, out: BinaryIO, sha256: str) -> str:
    """Write the decompressed ``data`` to ``out`` within the size limit; return its digest."""
    # GzipFile reads an empty stream as empty content; a gzip member starts with this magic.
    if data[:2] != b"\x1f\x8b":
        raise ValueError(f"Object {sha256} is not a valid gzip stream: no gzip header")
    digest, size = hashlib.sha256(), 0
    with gzip.GzipFile(fileobj=io.BytesIO(data)) as plain:
        while True:
            try:
                chunk = plain.read(_CHUNK)
            except (OSError, EOFError, zlib.error) as exc:
                raise ValueError(f"Object {sha256} is not a valid gzip stream: {exc}") from exc
            if not chunk:
                return digest.hexdigest()
            size += len(chunk)
            if size > DEFAULT_MAX_DECOMPRESSED_BYTES:
                raise ValueError(
                    f"Object {sha256} exceeds {DEFAULT_MAX_DECOMPRESSED_BYTES} bytes decompressed"
                )
            digest.update(chunk)
            out.write(chunk)


def _decompressed(artifact: Artifact, directory: Path) -> Artifact:
    """A read-only decompressed copy of a gzip artifact, named by the digest of its bytes."""
    # The bytes that are decompressed are the bytes that were verified.
    data = Path(artifact.path).read_bytes()
    if hashlib.sha256(data).hexdigest() != artifact.sha256:
        raise ValueError(f"Content changed for {artifact.role}")
    directory.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=directory)
    pending = Path(name)
    try:
        with os.fdopen(handle, "wb") as out:
            sha256 = _gunzip(data, out, artifact.sha256)
        pending.chmod(0o444)
        target = directory / (sha256 + Path(artifact.path).with_suffix("").suffix)
        try:
            os.link(pending, target)
        except FileExistsError:
            if target.is_symlink() or not target.is_file() or file_digest(target) != sha256:
                raise
    finally:
        pending.unlink(missing_ok=True)
    return Artifact(artifact.role, str(target), sha256)


def view_result(
    result: ToolResult, directory: Path, *, decompress: bool | Collection[str]
) -> tuple[ToolResult, tuple[Conversion, ...]]:
    """The result with its selected gzip artifacts replaced by decompressed copies.

    ``decompress`` is true for every ``.gz`` artifact or a collection of roles (or role
    templates such as ``draw_{draw}_structure``). A copy is named ``<sha256><inner suffix>``
    in ``directory`` (``.cif.gz`` gives ``.cif``), has the digest of the decompressed bytes
    and is listed in a ``Conversion``; an existing copy with that digest is reused. Every
    other artifact, the roles and the order are kept.
    """
    artifacts, conversions = [], []
    for artifact in result.artifacts:
        if Path(artifact.path).suffix == ".gz" and _wants(decompress, artifact.role):
            plain = _decompressed(artifact, Path(directory))
            conversions.append(Conversion(artifact.role, artifact.sha256, plain.sha256, plain.path))
            artifact = plain
        artifacts.append(artifact)
    return replace(result, artifacts=tuple(artifacts)), tuple(conversions)


def _sums(root: Path, keep: Collection[str] = ()) -> tuple[dict[str, str], dict[str, bytes]]:
    """The verified ``name -> sha256`` table of a bundle's ``SHA256SUMS``.

    A file named in ``keep`` is read once: its digest is checked on the bytes returned with
    the table, so the caller parses exactly the bytes that were verified.
    """
    try:
        listing = (root / _CHECKSUMS).read_bytes().decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError("The checkpoint checksums are not UTF-8 text") from None
    table, kept = {}, {}
    for line in listing.splitlines():
        digest, _, name = line.partition("  ")
        if not name or name in table or Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("Invalid line in the checkpoint checksums")
        path = root / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Checkpoint file {name} is missing")
        with path.open("rb") as stream:
            if name in keep:
                kept[name] = stream.read()
                actual = hashlib.sha256(kept[name]).hexdigest()
            else:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != digest:
            raise ValueError(f"Checkpoint file {name} changed")
        table[name] = digest
    return table, kept


def read_checkpoint(directory: Path) -> tuple[dict, list[ToolResult]]:
    """Read a return checkpoint bundle (``return.json``, ``SHA256SUMS``, ``objects/``).

    Every file named by ``SHA256SUMS`` is verified, every artifact must be a stored object
    of the bundle (``object_locator`` of its digest and path, listed with that digest), and
    the results are read as ``read_worker_results`` reads them, from the very bytes of
    ``return.json`` that were verified. The artifacts point at the stored objects.
    """
    root = Path(directory)
    sums, kept = _sums(root, keep=("return.json",))
    if "return.json" not in sums:
        raise ValueError("Checkpoint lacks return.json")
    document = wire.loads(kept["return.json"], "worker_result")
    for row in document["results"]:
        for artifact in row["artifacts"]:
            name, digest = artifact["path"], artifact["sha256"]
            if name != object_locator(digest, name) or sums.get(name) != digest:
                raise ValueError("Artifact outside the verified checkpoint")
            artifact["path"] = str(root / name)
    return worker_results(document)

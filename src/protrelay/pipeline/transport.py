"""Make transported artifacts readable by the tools that consume them.

A return checkpoint stores each artifact as ``objects/<sha256>`` with no suffix, and a Kit
return pulls the same files. Readers and native loaders dispatch on the suffix, so the
stored object cannot be passed to a tool directly. A *view* is a verified copy under
``<sha256><suffix>`` whose suffix comes from the artifact's declaration, its content or its
role (see ``protrelay.pipeline.objects``). A view of the same bytes keeps the digest: the
artifact that names it has the role and digest of the stored object, so identities and
lineage are the same on the direct path, from a checkpoint and from a Kit return.

Decompression is a conversion: the view holds other bytes, has another digest, and is
reported in a ``Conversion`` record that keeps the digest of the stored object.
"""

from __future__ import annotations

import hashlib
from collections.abc import Collection
from dataclasses import dataclass, replace
from pathlib import Path

from protrelay.contracts import Artifact, ToolResult, wire
from protrelay.contracts.roles import role_matches

from .objects import ObjectView, _compression, object_view

_CHECKSUMS = "SHA256SUMS"
_COMPRESSED = {".gz": "gz", ".bz2": "bz2", ".xz": "xz", ".zst": "zst"}


@dataclass(frozen=True)
class Conversion:
    """One artifact whose consumer view holds different bytes than the stored object."""

    role: str
    source_sha256: str
    sha256: str
    path: str
    operation: str
    compression: str | None


@dataclass
class ConsumableResult:
    """A ``ToolResult`` whose artifacts point at consumer-readable files.

    ``conversions`` lists the artifacts that changed digest. ``views`` are the views this
    call created; ``close`` removes the ones that live in a directory the call made.
    """

    result: ToolResult
    conversions: tuple[Conversion, ...] = ()
    views: tuple[ObjectView, ...] = ()

    def close(self) -> None:
        for view in self.views:
            view.close()


def _formats(tool: str | None, role: str) -> tuple[str, ...]:
    from protrelay import tools

    if tool is None or tool not in tools.TOOLS:
        return ()
    try:
        output, _ = tools.declaration(tool).output(role)
    except KeyError:
        return ()
    return output.formats


def _wants(decompress: bool | Collection[str], role: str) -> bool:
    if isinstance(decompress, bool):
        return decompress
    return any(role_matches(entry, role) for entry in decompress)


def _named_like_a_file(artifact: Artifact) -> bool:
    path = Path(artifact.path)
    return bool(path.suffix) and path.name != artifact.sha256


def view_artifact(
    artifact: Artifact,
    *,
    tool: str | None = None,
    decompress: bool = False,
    directory: Path | None = None,
) -> ObjectView:
    """A verified, suffixed file for ``artifact``; see ``protrelay.pipeline.objects``.

    A file that already has a suffix (a staged bundle member or a worker output) is
    verified and returned as it is. A stored object gets a view next to the others in
    ``directory`` (a temporary directory the view owns when omitted). The artifact's
    declared formats under ``tool`` pick or check the suffix.
    """
    path = Path(artifact.path)
    compression = _COMPRESSED.get(path.suffix)
    if _named_like_a_file(artifact) and not (decompress and compression):
        artifact.verify()
        suffix = "".join(path.suffixes[-2:]) if compression else path.suffix
        return ObjectView(
            role=artifact.role,
            object_path=path,
            source_sha256=artifact.sha256,
            path=path,
            sha256=artifact.sha256,
            suffix=suffix,
            compression=compression,
            converted=False,
        )
    return object_view(
        artifact,
        decompress=decompress,
        directory=directory,
        formats=_formats(tool, artifact.role),
        reuse=directory is not None,
    )


def view_result(
    result: ToolResult,
    directory: Path | None = None,
    *,
    decompress: bool | Collection[str] = False,
) -> ConsumableResult:
    """The result with every stored object replaced by its consumer-readable view.

    Roles and order are kept. Without ``decompress`` every artifact keeps its digest.
    ``decompress`` is true for every compressed artifact or a collection of roles (or
    role templates such as ``draw_{draw}_structure``) to decompress; those artifacts take
    the digest of the decompressed bytes and are listed in ``conversions``.
    """
    views, artifacts, conversions = [], [], []
    try:
        for artifact in result.artifacts:
            view = view_artifact(
                artifact,
                tool=result.tool,
                decompress=_wants(decompress, artifact.role),
                directory=directory,
            )
            views.append(view)
            artifacts.append(view.artifact())
            if view.converted:
                conversions.append(
                    Conversion(
                        artifact.role,
                        view.source_sha256,
                        view.sha256,
                        str(view.path),
                        "decompress",
                        _compression_of(artifact),
                    )
                )
    except BaseException:
        for view in views:
            view.close()
        raise
    return ConsumableResult(
        replace(result, artifacts=tuple(artifacts)), tuple(conversions), tuple(views)
    )


def _compression_of(artifact: Artifact) -> str | None:
    with Path(artifact.path).open("rb") as stream:
        return _compression(stream.read(8))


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


def read_checkpoint(directory: Path, *, views: Path | None = None) -> tuple[dict, list[ToolResult]]:
    """Read a return checkpoint bundle (``return.json``, ``SHA256SUMS``, ``objects/``).

    Every file named by ``SHA256SUMS`` is verified, every artifact must be a stored object
    of the bundle, and the results are read as ``read_worker_results`` reads them, from the
    very bytes of ``return.json`` that were verified. The artifacts point at
    ``objects/<sha256>`` unless ``views`` names a directory: then each is replaced
    by a suffixed view of the same bytes (same role, same digest) that tools can read.
    A bundle written with the old path names reads the same way.
    """
    from protrelay.execution.checkpoints import object_locator

    from .manifests import worker_results

    root = Path(directory)
    sums, kept = _sums(root, keep=("return.json",))
    if "return.json" not in sums:
        raise ValueError("Checkpoint lacks return.json")
    document = wire.loads(kept["return.json"], "worker_result")
    for row in document["results"]:
        for artifact in row["artifacts"]:
            name = object_locator(artifact["sha256"])
            if artifact["path"] != name or sums.get(name) != artifact["sha256"]:
                raise ValueError("Artifact outside the verified checkpoint")
    relocated = {
        digest: root / name for name, digest in sums.items() if name.startswith("objects/")
    }
    provenance, results = worker_results(document, relocated=relocated)
    if views is not None:
        results = [view_result(r, views).result for r in results]
    return provenance, results

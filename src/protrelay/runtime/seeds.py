"""Kernel seed archives exported from a job cache.

A job's cache directory is the host side of `/cache` inside a tool container. After a run
on one GPU model, the compiled kernels under the cache can be exported as a seed: an
uncompressed tar whose first member `seed.json` names the label, image and GPU model and
lists every file with its size and sha256. A launcher unpacks a registered seed into a new
job cache before the tool starts. The same cache content gives the same archive bytes.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import stat
import tarfile
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import BinaryIO

from protrelay.runtime.deployment import gpu_model_token

SCHEMA_VERSION = 1
MANIFEST = "seed.json"
_EXCLUDED = "tmp"
_SHA256 = re.compile(r"[0-9a-f]{64}")
_CHUNK = 1 << 20


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _include(item: str) -> PurePosixPath:
    if not isinstance(item, str):
        raise TypeError(f"include entries must be strings: {item!r}")
    relative = PurePosixPath(item)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ValueError(f"include must name a path inside the cache: {item!r}")
    return relative


def _excluded(root: Path, name: str, real: Path) -> bool:
    if name == _EXCLUDED or name.startswith(f"{_EXCLUDED}/"):
        return True
    if real == root or root not in real.parents:
        return True
    return real.relative_to(root).parts[0] == _EXCLUDED


def _visit(
    root: Path,
    path: Path,
    name: str,
    selected: dict[str, tuple[Path, os.stat_result]],
    skip: frozenset[Path],
    ancestors: frozenset[Path],
) -> None:
    """Select `path` under `name`, following symlinks only while they stay inside `root`."""
    try:
        real = path.resolve(strict=True)
        info = real.stat()
    except (OSError, RuntimeError):
        return
    if _excluded(root, name, real) or real in skip:
        return
    if stat.S_ISREG(info.st_mode):
        selected[name] = (real, info)
    elif stat.S_ISDIR(info.st_mode) and real not in ancestors:
        selected[name] = (real, info)
        for child in sorted(os.listdir(real)):
            _visit(root, real / child, f"{name}/{child}", selected, skip, ancestors | {real})


class _Hashing(io.RawIOBase):
    """Read a file while hashing what tarfile copies, so a change during export is caught."""

    def __init__(self, handle: BinaryIO) -> None:
        self._handle = handle
        self.digest = hashlib.sha256()

    def readable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        data = self._handle.read(size)
        self.digest.update(data)
        return data


def export_seed(
    cache: Path,
    output: Path,
    *,
    label: str,
    image_sha256: str,
    gpu_model: str,
    include: Sequence[str] = ("home",),
) -> dict:
    """Write a kernel seed archive of `include` (paths relative to `cache`) to `output`."""
    if not isinstance(label, str) or not label:
        raise ValueError("label must be a non-empty string")
    if not isinstance(image_sha256, str) or not _SHA256.fullmatch(image_sha256):
        raise ValueError("image_sha256 must be 64 lowercase hexadecimal characters")
    if not isinstance(gpu_model, str) or not gpu_model or gpu_model_token(gpu_model) != gpu_model:
        raise ValueError(f"gpu_model is not a GPU model token: {gpu_model!r}")
    if isinstance(include, str):
        raise TypeError("include must be a sequence of paths, not a string")
    relatives = [_include(item) for item in include]

    root = Path(cache).resolve(strict=True)
    output = Path(output)
    partial = output.with_name(f"{output.name}.partial")
    skip = frozenset(p.resolve() for p in (output, partial))
    selected: dict[str, tuple[Path, os.stat_result]] = {}
    for relative in relatives:
        name = relative.as_posix()
        _visit(root, root / name, name, selected, skip, frozenset({root}))
    if MANIFEST in selected:
        raise ValueError(f"the cache selection may not contain {MANIFEST}")

    files = {
        name: {"size": info.st_size, "sha256": _digest(real)}
        for name, (real, info) in sorted(selected.items())
        if stat.S_ISREG(info.st_mode)
    }
    if not files:
        raise ValueError("No kernel cache files")
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "label": label,
        "image_sha256": image_sha256,
        "gpu_model": gpu_model,
        "files": files,
    }
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()

    try:
        with tarfile.open(partial, "w", format=tarfile.PAX_FORMAT) as archive:
            head = tarfile.TarInfo(MANIFEST)
            head.size = len(manifest_bytes)
            head.mode = 0o644
            head.mtime = 0
            archive.addfile(head, io.BytesIO(manifest_bytes))
            for name, (real, info) in sorted(selected.items()):
                member = tarfile.TarInfo(name)
                member.mode = stat.S_IMODE(info.st_mode)
                member.mtime = info.st_mtime
                member.uid = member.gid = 0
                member.uname = member.gname = ""
                if stat.S_ISDIR(info.st_mode):
                    member.type = tarfile.DIRTYPE
                    archive.addfile(member)
                    continue
                member.size = files[name]["size"]
                with real.open("rb") as handle:
                    reader = _Hashing(handle)
                    archive.addfile(member, reader)
                if reader.digest.hexdigest() != files[name]["sha256"]:
                    raise ValueError(f"cache file changed during export: {name}")
        os.replace(partial, output)
    finally:
        partial.unlink(missing_ok=True)

    return {
        "path": output.name,
        "sha256": _digest(output),
        "size": output.stat().st_size,
        "gpu_model": gpu_model,
    }

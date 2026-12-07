"""Publish compact, verifiable checkpoints for a worker attempt."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import uuid
from dataclasses import asdict
from pathlib import Path, PurePath

from protrelay.contracts import Artifact, file_digest, identity, wire
from protrelay.contracts.roles import role_matches

#: Directory of a checkpoint bundle that holds the stored objects, each named by its digest and
#: native suffix.
OBJECTS = "objects"


def object_locator(sha256: str, path: str | os.PathLike[str]) -> str:
    """The bundle-relative path of the stored object with this digest and the suffix of ``path``.

    The suffix is the last one of ``path``, or the last two when the last is ``.gz``:
    ``model.cif.gz`` is stored as ``objects/<sha256>.cif.gz``.
    """
    name = PurePath(path)
    suffix = "".join(name.suffixes[-2:]) if name.suffix == ".gz" else name.suffix
    return f"{OBJECTS}/{sha256}{suffix}"


def _object(source: Artifact, store: Path) -> Path:
    """Keep a verified independent copy; hard-link it into successive checkpoints."""
    if len(source.sha256) != 64 or any(
        c not in "abcdef0123456789" for c in source.sha256
    ):
        raise ValueError("Malformed return artifact identity")
    path = store / source.sha256
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=store, delete=False) as handle:
            pending = Path(handle.name)
        try:
            shutil.copyfile(source.verify(), pending)
            if file_digest(pending) != source.sha256:
                raise ValueError("Artifact changed while exporting")
            try:
                os.link(pending, path)
            except FileExistsError:
                pass
        finally:
            pending.unlink(missing_ok=True)
    if file_digest(path) != source.sha256:
        raise ValueError("Cached transfer object changed")
    return path


def checkpoint_return(
    envelope: dict, config: dict, *, derived: dict[str, list[Artifact]] | None = None
):
    """Publish a consistent checkpoint bundle with explicit roles and optional site scores.

    The destination is a symlink to a complete immutable snapshot. A killed job
    leaves the last complete one readable. Snapshots share content-addressed data.
    """
    wire.check(envelope, "worker_result")
    destination = Path(config["directory"])
    roles = config["roles"]
    if not destination.is_absolute() or not isinstance(roles, list):
        raise ValueError("Require absolute export directory and explicit output roles")
    if destination.exists() and not destination.is_symlink():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    depot = destination.with_name("." + destination.name + "-checkpoints")
    objects = depot / OBJECTS
    objects.mkdir(parents=True, exist_ok=True)
    retained = {}
    records = []
    derived = derived or {}
    for row in envelope["results"]:
        member = row["member_id"]
        artifacts = [
            Artifact(**art)
            for art in row["artifacts"]
            if any(role_matches(entry, art["role"]) for entry in roles)
        ]
        artifacts += derived.get(member, [])
        metadata = dict(row.get("metadata", {}))
        # Keep raw signal identities and site locators available for future reevaluation.
        metadata["native_files"] = row["artifacts"]
        state = row["state"]
        if (
            state == "complete"
            and config.get("requires_score")
            and not derived.get(member)
        ):
            state = "failed"
            metadata["return_error"] = "Site score unavailable"
        files = []
        for artifact in artifacts:
            # One digest under two suffixes is stored under both names.
            locator = object_locator(artifact.sha256, artifact.path)
            retained[locator] = _object(artifact, objects)
            files.append(asdict(artifact) | {"path": locator})
        records.append(row | {"artifacts": files, "metadata": metadata, "state": state})
    if derived.keys() - {row["member_id"] for row in records}:
        raise ValueError("Site score belongs to an unexpected worker member")
    document = envelope | {"results": records}
    snapshot = depot / identity(document)
    if not snapshot.exists():
        with tempfile.TemporaryDirectory(dir=depot) as scratch:
            stage = Path(scratch) / "bundle"
            stage.mkdir()
            (stage / OBJECTS).mkdir()
            hashes = {}
            for locator, path in retained.items():
                os.link(path, stage / locator)
                hashes[locator] = path.name  # the private depot names an object by its digest
            result = stage / "return.json"
            result.write_text(
                json.dumps(document, sort_keys=True, allow_nan=False) + "\n"
            )
            hashes["return.json"] = file_digest(result)
            (stage / "SHA256SUMS").write_text(
                "".join(
                    f"{digest}  {name}\n" for name, digest in sorted(hashes.items())
                )
            )
            os.rename(stage, snapshot)
    pointer = destination.with_name(f".{destination.name}-{uuid.uuid4().hex}")
    pointer.symlink_to(snapshot.relative_to(destination.parent))
    try:
        os.replace(pointer, destination)
    finally:
        pointer.unlink(missing_ok=True)

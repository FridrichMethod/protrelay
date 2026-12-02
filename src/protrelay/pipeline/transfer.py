"""Stage verified parent geometry and return compact, evaluator-bound scores."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path

from protrelay.contracts import Artifact, file_digest, identity, wire

from .selection import BACKBONE_ROLE, Selected


@dataclass(frozen=True)
class ParentOutcome:
    """One campaign decision for a parent and one shared prediction."""

    parent_id: str
    prediction_id: str
    disposition: str
    measurements: dict[str, float | None]
    evaluator: str
    parameters: dict
    inputs: dict[str, str]
    evidence: dict = field(default_factory=dict)

    def __post_init__(self):
        if not all(
            (self.parent_id, self.prediction_id, self.disposition, self.evaluator, self.inputs)
        ):
            raise ValueError("Incomplete parent outcome provenance")
        if any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
            for v in self.measurements.values()
            if v is not None
        ):
            raise ValueError("Score measurements must be finite scalar values or None")
        if any(not isinstance(v, str) or not v for v in self.inputs.values()):
            raise ValueError("Every score input needs an identity")

    @property
    def score_id(self) -> str:
        """Reuse a measurement only for the same inputs and evaluation protocol."""
        return identity(
            {
                "schema_version": 1,
                "parent_id": self.parent_id,
                "prediction_id": self.prediction_id,
                "evaluator": self.evaluator,
                "parameters": self.parameters,
                "inputs": self.inputs,
            }
        )


def _outcome_index(outcomes: Iterable[ParentOutcome]) -> dict[str, ParentOutcome]:
    indexed = {}
    for outcome in outcomes:
        if outcome.score_id in indexed and indexed[outcome.score_id] != outcome:
            raise ValueError("Conflicting outcome from identical evaluation inputs")
        indexed[outcome.score_id] = outcome
    return indexed


def _atomic_publish(payload: bytes, path: Path) -> None:
    """Publish an immutable receipt; duplicate delivery must match byte for byte."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
            try:
                os.link(temporary, path)
            except FileExistsError:
                if path.read_bytes() != payload:
                    raise ValueError(f"Conflicting existing receipt {path}") from None
        finally:
            temporary.unlink(missing_ok=True)


def write_scores(
    outcomes: Iterable[ParentOutcome], path: Path, *, tagged: bool = False
) -> Artifact:
    """Publish a complete score batch, including negatives and missing measurements.

    The receipt is untagged version 1 unless ``tagged`` adds the explicit ``kind``. An
    explicit receipt is another file: write it to its own path.
    """
    indexed = _outcome_index(outcomes)
    rows = [{"score_id": key, **asdict(indexed[key])} for key in sorted(indexed)]
    document = {"schema_version": 1, "outcomes": rows}
    if tagged:
        document = wire.tag(document, "score_batch")
    encoded = json.dumps(document, sort_keys=True, allow_nan=False)
    _atomic_publish((encoded + "\n").encode(), Path(path))
    return Artifact.from_path("scores", path)


def read_scores(path: Path | Artifact) -> list[ParentOutcome]:
    """Validate evaluator-bound identity and read the compact returned decisions."""
    if isinstance(path, Artifact):
        # The digest is checked on the bytes that are parsed, not on a separate read.
        raw = Path(path.path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != path.sha256:
            raise ValueError(f"Content changed for {path.role}")
    else:
        raw = Path(path).read_bytes()
    data = wire.loads(raw, "score_batch", refusal="Unsupported score manifest schema")
    rows = []
    for row in data["outcomes"]:
        score_id = row.pop("score_id")
        outcome = ParentOutcome(**row)
        if score_id != outcome.score_id:
            raise ValueError("Score inputs or evaluator changed")
        rows.append(outcome)
    if len(_outcome_index(rows)) != len(rows):
        raise ValueError("Duplicate score identity")
    return rows


def _stage(
    assets: Mapping[str, Artifact], destination: Path, *, tagged: bool = False
) -> dict[str, Artifact]:
    """Build a checksummed, immutable directory, atomically visible to another site."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staged = {}
    members = {}
    with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
        bundle = Path(scratch) / "bundle"
        bundle.mkdir()
        for parent, artifact in sorted(assets.items()):
            if not isinstance(parent, str) or not parent:
                raise ValueError("Invalid parent identity")
            source = artifact.verify()
            # The native suffix informs format detection (including compressed CIF).
            suffix = "".join(source.suffixes[-2:]) if source.suffix == ".gz" else source.suffix
            name = artifact.sha256 + suffix
            copy = bundle / name
            if not copy.exists():
                shutil.copyfile(source, copy)
                if file_digest(copy) != artifact.sha256:
                    raise ValueError(f"Source changed during staging for {parent}")
            members[parent] = {"role": artifact.role, "path": name, "sha256": artifact.sha256}
            staged[parent] = Artifact(artifact.role, str(destination / name), artifact.sha256)
        listing = {"schema_version": 1, "members": members}
        document = json.dumps(
            wire.tag(listing, "staged_parents") if tagged else listing, sort_keys=True
        )
        manifest = bundle / "manifest.json"
        manifest.write_text(document + "\n")
        try:
            bundle.rename(destination)
        except OSError:
            if not destination.is_dir():
                raise
            if (destination / "manifest.json").read_bytes() != manifest.read_bytes():
                raise ValueError(
                    f"Destination already contains another bundle: {destination}"
                ) from None
            allowed = {v["path"] for v in members.values()} | {"manifest.json"}
            if {p.name for p in destination.iterdir()} != allowed:
                raise ValueError(f"Unexpected files in staged bundle: {destination}") from None
        for artifact in staged.values():
            artifact.verify()
    return staged


def read_staged_parents(destination: Path, *, views: Path | None = None) -> dict[str, Artifact]:
    """Resolve a transferred bundle relative to its new root and verify every file.

    A staged file already carries its suffix. A member stored without one (an object of a
    return checkpoint) is replaced, when ``views`` names a directory, by a suffixed view of
    the same bytes, so its role and digest are unchanged.
    """
    root = Path(destination)
    document = wire.loads(
        (root / "manifest.json").read_bytes(),
        "staged_parents",
        refusal="Unsupported staged parent schema",
    )
    assets = {}
    for parent, metadata in document["members"].items():
        name = metadata["path"]
        if name in {"", ".", "..", "manifest.json"} or name != Path(name).name:
            raise ValueError("Invalid staged filename")
        path = root / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Expected a regular staged file for {parent}")
        artifact = Artifact(metadata["role"], str(path), metadata["sha256"])
        artifact.verify()
        assets[parent] = artifact
    if views is not None:
        from .transport import view_artifact

        assets = {p: view_artifact(a, directory=views).artifact() for p, a in assets.items()}
    return assets


def stage_parents(
    parents: Mapping[str, Artifact], destination: Path, *, tagged: bool = False
) -> dict[str, Artifact]:
    """Stage the declared lossless parent structures at the scoring site.

    The manifest is untagged version 1 unless ``tagged`` adds the explicit ``kind``; a bundle
    at an existing destination must match the manifest bytes, so an explicit bundle needs its
    own destination.
    """
    return _stage(parents, destination, tagged=tagged)


def _native_backbone(entry: Selected) -> Artifact:
    """The artifact of an explicit selection, if it is native coordinates and not a stand-in."""
    if entry.is_placeholder:
        raise ValueError(
            f"Placeholder structure {entry.role} cannot be exported as the native backbone"
        )
    native = entry.mode == "raw_native" or (
        entry.mode == "placeholder" and entry.placeholder_flag is False
    )
    if entry.kind != "structure" or not native:
        raise ValueError(
            f"Expected a raw native structure, selected {entry.role} "
            f"({entry.kind or 'undeclared'}, {entry.mode or 'undeclared'})"
        )
    return entry.artifact


def export_backbones(
    outcomes: Iterable[ParentOutcome],
    backbones: Mapping[str, Artifact | Selected],
    destination: Path,
    *,
    tagged: bool = False,
) -> dict[str, Artifact]:
    """Fetch only positively selected native binder backbones at the generation site.

    An optional parent_backbone input digest binds the score directly to a native
    backbone. The caller supplies the parent-to-native-backbone map from generation
    lineage when the scored parent geometry and the returned backbone differ.

    A map value is either an ``Artifact`` of role ``backbone`` (the digest is compared when
    the score records one) or an explicit ``Selected`` raw artifact from ``select_artifact``.
    A ``Selected`` value must be native coordinates: a sequence-ready placeholder is an
    error, as is a role that is not a raw structure, and the score must record the digest of
    that file under ``parent_backbone``.
    """
    selected = {}
    for outcome in _outcome_index(outcomes).values():
        if outcome.disposition == "pass":
            entry = backbones[outcome.parent_id]
            if isinstance(entry, Selected):
                artifact = _native_backbone(entry)
                if "parent_backbone" not in outcome.inputs:
                    raise ValueError("The score does not record the digest of its parent backbone")
            else:
                artifact = entry
                if artifact.role != BACKBONE_ROLE:
                    raise ValueError("Expected native backbone artifact from the generation owner")
            if outcome.inputs.get("parent_backbone", artifact.sha256) != artifact.sha256:
                raise ValueError("Returned backbone does not match scored parent")
            selected[outcome.parent_id] = artifact
    return _stage(selected, destination, tagged=tagged)

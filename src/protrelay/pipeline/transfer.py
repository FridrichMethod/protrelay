"""Stage verified parent geometry and return compact, evaluator-bound scores."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path

from protrelay.contracts import Artifact, ToolResult, file_digest, identity, wire

from .handoff import effective_mode
from .selection import BACKBONE_ROLE, declared_roles, select_artifact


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
        for name in ("parent_id", "prediction_id", "disposition", "evaluator"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"Score field {name} requires a nonempty string")
        for name in ("parameters", "evidence", "measurements", "inputs"):
            mapping = getattr(self, name)
            if not isinstance(mapping, dict) or any(not isinstance(k, str) for k in mapping):
                raise ValueError(f"Score field {name} requires a mapping with text keys")
        if any(v is not None and not wire.is_number(v) for v in self.measurements.values()):
            raise ValueError("Score measurements must be finite scalar values or None")
        if not self.inputs or any(not isinstance(v, str) or not v for v in self.inputs.values()):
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


def write_scores(outcomes: Iterable[ParentOutcome], path: Path) -> Artifact:
    """Publish an immutable score batch including negatives and missing measurements."""
    indexed = _outcome_index(outcomes)
    rows = [{"score_id": key, **asdict(indexed[key])} for key in sorted(indexed)]
    document = wire.tag({"outcomes": rows}, "score_batch")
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


def stage_parents(parents: Mapping[str, Artifact], destination: Path) -> dict[str, Artifact]:
    """Build a checksummed, immutable directory, atomically visible to another site."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staged = {}
    members = {}
    with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
        bundle = Path(scratch) / "bundle"
        bundle.mkdir()
        for parent, artifact in parents.items():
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
        document = json.dumps(wire.tag({"members": members}, "staged_parents"), sort_keys=True)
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
        if not parent:
            raise ValueError("Invalid parent identity")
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


def export_backbones(
    outcomes: Iterable[ParentOutcome],
    generation_results: Mapping[str, ToolResult],
    destination: Path,
    *,
    role: str | None = None,
) -> dict[str, Artifact]:
    """Stage the scored native coordinates of every outcome selected by the caller.

    Each score must name the original generation member and record its native artifact
    digest under ``parent_backbone``. The source result supplies the actual member, tool,
    artifact roles and placeholder evidence. By default the adapter's raw native
    structure is selected. An explicit role may identify a byte-identical native alias.
    """
    selected = {}
    for outcome in _outcome_index(outcomes).values():
        parent = outcome.parent_id
        source = generation_results.get(parent)
        if (
            not isinstance(source, ToolResult)
            or source.member_id != parent
            or source.state != "complete"
        ):
            raise ValueError(
                f"Expected a complete generation source result for scored parent {parent!r}"
            )
        if BACKBONE_ROLE not in declared_roles(source.tool, kind="structure"):
            raise ValueError(f"Source tool {source.tool!r} does not produce design backbones")
        entry = select_artifact(
            source, kind="structure", mode="raw_native" if role is None else None, role=role
        )
        if effective_mode(entry) != "raw_native":
            raise ValueError(
                f"Expected a raw native structure for {parent!r}, selected {entry.role!r}"
            )
        expected = outcome.inputs.get("parent_backbone")
        if expected is None:
            raise ValueError(f"The score does not record the digest of parent backbone {parent!r}")
        if entry.artifact.sha256 != expected:
            raise ValueError(f"Returned backbone does not match scored parent {parent!r}")
        selected[parent] = entry.artifact
    return stage_parents(selected, destination)

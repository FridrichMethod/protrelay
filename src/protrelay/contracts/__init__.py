"""Portable records shared by adapters, workers, and science consumers."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from .attempts import Assignment as Assignment, Observation as Observation
from .wire import Wire as Wire, WireError as WireError


def identity(value: Any) -> str:
    """Hash a JSON value independently of mapping order."""
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def file_digest(path: Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True)
class Artifact:
    role: str
    path: str
    sha256: str

    @classmethod
    def from_path(cls, role: str, path: Path) -> Artifact:
        return cls(role, str(path), file_digest(path))

    def verify(self) -> Path:
        path = Path(self.path)
        if file_digest(path) != self.sha256:
            raise ValueError(f"Content changed for {self.role}")
        return path


@dataclass(frozen=True)
class Component:
    instance_id: str
    kind: Literal["protein", "ligand"]
    value: str
    role: str
    encoding: Literal["ccd", "smiles"] | None = None

    def __post_init__(self):
        if self.kind not in ("protein", "ligand") or not all(
            (self.instance_id, isinstance(self.value, str) and self.value.strip(), self.role)
        ):
            raise ValueError("Invalid molecular component")
        if self.kind == "ligand":
            if self.encoding is None:
                object.__setattr__(self, "encoding", "ccd")
            elif self.encoding not in ("ccd", "smiles"):
                raise ValueError("Unknown ligand encoding")
        elif self.encoding is not None:
            raise ValueError("A protein cannot have a ligand encoding")

    def to_dict(self) -> dict:
        data = asdict(self)
        if self.encoding != "smiles":
            # Existing CCD/protein inputs and prediction keys use these four fields.
            del data["encoding"]
        return data


@dataclass(frozen=True)
class Molecule:
    components: tuple[Component, ...]

    def __post_init__(self):
        ids = [c.instance_id for c in self.components]
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("Expected distinct molecular instance IDs")

    def to_dict(self):
        return {"components": [c.to_dict() for c in self.components]}

    @classmethod
    def from_dict(cls, data):
        return cls(tuple(Component(**c) for c in data["components"]))


@dataclass(frozen=True)
class NativeInvocation:
    """Arguments after the binding entry point. Paths on the host are absolute."""

    tool: str
    argv: tuple[str, ...]
    cwd: str
    expected: dict[str, str] = field(default_factory=dict)
    settings: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolResult:
    member_id: str
    tool: str
    state: Literal["complete", "rejected", "failed", "missing"]
    artifacts: tuple[Artifact, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Measurement:
    name: str
    value: float | None
    units: str
    evaluator: str
    parameters: dict[str, Any]
    inputs: tuple[str, ...]

"""Portable records shared by adapters, workers, and science consumers."""

from __future__ import annotations

import hashlib
import json
import numbers
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from .attempts import Assignment as Assignment, Observation as Observation
from .wire import Wire as Wire, WireError as WireError
from .wire import check as _check_wire
from .wire import is_number


#: Availability states of a Measurement.
MEASUREMENT_STATES = ("measured", "not_applicable", "unavailable")
#: Default limit on the bytes a reader takes from a file or from its decompressed content.
DEFAULT_MAX_DECOMPRESSED_BYTES = 4 * 2**30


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

    def content_identity(self, *, include_execution: bool = True) -> str:
        """Identify the returned evidence independently of its transport locators.

        A checkpoint can retain a subset of the native files or add derived files.
        Keep the actual outputs and the claimed native inventory independently so
        that neither can conceal a change in the other. Across attempts, callers
        can omit execution diagnostics that describe the host of that attempt.
        """
        outputs = sorted((asset.role, asset.sha256) for asset in self.artifacts)
        metadata = dict(self.metadata)
        if not include_execution:
            metadata.pop("execution", None)
        native = outputs
        if "native_files" in metadata:
            files = metadata.pop("native_files")
            if not isinstance(files, (list, tuple)):
                raise ValueError("metadata.native_files must be an artifact list")
            for asset in files:
                _check_wire(asset, "artifact")
            native = sorted((asset["role"], asset["sha256"]) for asset in files)
        return identity([self.member_id, self.tool, self.state, outputs, native, metadata])


@dataclass(frozen=True)
class Measurement:
    """One scalar observation with its unit, evaluator, parameters and input identities.

    ``availability`` separates a value that was ``measured`` from one that is
    ``not_applicable`` to the configuration and one that is ``unavailable`` for want of an
    input. Only a measured record has a value, and zero and negative values are values.
    Left empty, it is ``measured`` for a value and ``unavailable`` for ``None``, which is how
    a record of six fields reads. ``reason`` names why a value is absent.
    """

    name: str
    value: float | None
    units: str
    evaluator: str
    parameters: dict[str, Any]
    inputs: tuple[str, ...]
    availability: str = ""
    reason: str = ""

    def __post_init__(self):
        self._normalize()

    def __setstate__(self, state):
        # A record pickled with the six original fields has no availability or reason; the
        # class defaults stand in for them and _normalize derives the availability.
        self.__dict__.update(state)
        self._normalize()

    def _normalize(self):
        value = self.value
        # Integral and Real include the numpy integer and floating scalars. They are stored
        # as int and float, so a record compares and serializes like one built from Python
        # numbers. A bool, NaN, infinity, a numpy duration or date and anything that cannot
        # be converted are not values.
        refused = ValueError(f"Measurement {self.name!r} needs a finite number or None")
        if value is not None and not isinstance(value, bool):
            # numpy registers its timedelta64 as an integer, but its count has a unit.
            if getattr(getattr(value, "dtype", None), "kind", "") in ("m", "M"):
                raise refused
            try:
                if isinstance(value, numbers.Integral):
                    value = int(value)
                elif isinstance(value, numbers.Real):
                    value = float(value)
            except (TypeError, ValueError, ArithmeticError):
                raise refused from None
        if value is not None and not is_number(value):
            raise refused
        state = self.availability or ("measured" if value is not None else "unavailable")
        if state not in MEASUREMENT_STATES:
            raise ValueError(f"Unknown measurement availability {state!r}")
        if (state == "measured") != (value is not None):
            raise ValueError(
                f"Measurement {self.name!r} is {state} and must "
                + ("have a value" if state == "measured" else "have no value")
            )
        object.__setattr__(self, "value", value)
        object.__setattr__(self, "availability", state)

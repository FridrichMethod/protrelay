"""Declarative descriptors of what an adapter consumes, controls and produces.

The module is standard library only so that declarations import in any environment. An
adapter package keeps one ``Declaration`` in its ``_declaration.py`` and callers reach it
through ``protrelay.tools.declaration``. Declarations are data: they never change what
``prepare`` or ``collect`` do.

Field paths address a member or unit specification. Segments are separated by ``.``.
``*`` selects every value of a mapping and ``name[]`` selects every element of the list
under ``name``. A path without wildcards names exactly one value.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any, Literal

CONTENT_KINDS = ("structure", "alignment", "template", "document")
CARDINALITIES = ("one", "many")

_SEGMENT = re.compile(r"(\*|[A-Za-z_][A-Za-z0-9_]*(\[\])?)")


def _segments(field: str) -> list[str]:
    parts = field.split(".")
    if not all(_SEGMENT.fullmatch(p) for p in parts):
        raise ValueError(f"Invalid specification field path: {field!r}")
    return parts


def _is_wildcard(field: str) -> bool:
    return any(p == "*" or p.endswith("[]") for p in _segments(field))


def _walk(
    value: Any,
    parts: list[str],
    path: tuple,
    visit: Callable[[tuple, Any], Any],
) -> Any:
    """Rebuild ``value`` with ``visit`` applied to every leaf the path selects."""
    if not parts:
        return visit(path, value)
    head, rest = parts[0], parts[1:]
    if head == "*":
        if not isinstance(value, dict):
            return value
        return {k: _walk(v, rest, (*path, k), visit) for k, v in value.items()}
    if not isinstance(value, dict):
        return value
    key = head.removesuffix("[]")
    if key not in value:
        return value
    child = value[key]
    if head.endswith("[]"):
        if not isinstance(child, list):
            return value
        child = [_walk(item, rest, (*path, key, i), visit) for i, item in enumerate(child)]
    else:
        child = _walk(child, rest, (*path, key), visit)
    return {**value, key: child}


@dataclass(frozen=True)
class FileSlot:
    """One scientific file input an adapter reads from its specification.

    ``field`` is the specification path, ``kind`` the content kind, ``formats`` the file
    suffixes the adapter accepts (empty when it does not constrain them), ``cardinality``
    ``"many"`` exactly when the path has a wildcard, ``optional`` whether the slot may be
    absent, and ``inline`` whether the adapter also accepts the document itself in place
    of a file reference.
    """

    field: str
    kind: str
    formats: tuple[str, ...] = ()
    cardinality: Literal["one", "many"] = "one"
    optional: bool = False
    inline: bool = False

    def __post_init__(self):
        wildcard = _is_wildcard(self.field)
        if self.kind not in CONTENT_KINDS:
            raise ValueError(f"Unknown content kind {self.kind!r}")
        if self.cardinality not in CARDINALITIES:
            raise ValueError(f"Unknown cardinality {self.cardinality!r}")
        if (self.cardinality == "many") != wildcard:
            raise ValueError(f"Cardinality of {self.field!r} must match its wildcards")
        if any(not re.fullmatch(r"\.[a-z0-9]+", f) for f in self.formats):
            raise ValueError("Formats are lower-case suffixes such as '.pdb'")

    @property
    def root(self) -> str:
        """The top-level specification key the slot reads."""
        return _segments(self.field)[0].removesuffix("[]")

    def rewrite(self, spec: Any, visit: Callable[[tuple, Any], Any]) -> Any:
        """Return a copy of ``spec`` with ``visit(path, value)`` applied to each located value.

        Absent keys and values of an unexpected container type are left untouched; the
        adapter reports those.
        """
        return _walk(spec, _segments(self.field), (), visit)

    def locate(self, spec: Any) -> list[tuple[tuple, Any]]:
        """Return ``(path, value)`` for every value of ``spec`` the slot selects."""
        found: list[tuple[tuple, Any]] = []

        def collect(path, value):
            found.append((path, value))
            return value

        self.rewrite(spec, collect)
        return found


@dataclass(frozen=True)
class OutputRole:
    """Placeholder for a produced artifact role.

    The output vocabulary is not populated yet. The type exists so that ``Declaration``
    reserves its ``outputs`` field; the producer of the output roles defines the final
    fields, and the ones here keep their meaning.
    """

    role: str
    kind: str | None = None


@dataclass(frozen=True)
class Declaration:
    """What one adapter package reads, controls and produces.

    ``inputs`` lists the scientific file slots. ``model``, ``settings`` and ``observed``
    reserve specification and result field paths for model identity, executable settings
    and observable fields. ``outputs`` reserves the emitted artifact roles. The reserved
    containers may be empty.
    """

    adapter: str
    inputs: tuple[FileSlot, ...] = ()
    model: tuple[str, ...] = ()
    settings: tuple[str, ...] = ()
    observed: tuple[str, ...] = ()
    outputs: tuple[OutputRole, ...] = ()

    def __post_init__(self):
        fields = [slot.field for slot in self.inputs]
        if len(set(fields)) != len(fields):
            raise ValueError("Duplicate file slot field")
        for field in (*self.model, *self.settings, *self.observed):
            _segments(field)

    def slot(self, field: str) -> FileSlot:
        for slot in self.inputs:
            if slot.field == field:
                return slot
        raise KeyError(field)

    def __iter__(self) -> Iterator[FileSlot]:
        return iter(self.inputs)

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


class _Unset:
    """Marks a setting whose default depends on other values of the specification."""

    def __repr__(self) -> str:
        return "UNSET"


UNSET = _Unset()


class _Absent:
    """Marks a setting that ``prepare`` leaves out of the request unless a caller sets it."""

    def __repr__(self) -> str:
        return "ABSENT"


ABSENT = _Absent()

NORMALIZERS = ("", "dtype")
MODEL_KINDS = ("name", "revision")
OBSERVATION_SOURCES = ("resident", "metadata")
CAPABILITY_RESULTS = ("supported", "unsupported", "unverifiable")

_NAME = r"[A-Za-z_][A-Za-z0-9_]*"
_DOTTED = rf"{_NAME}(\.{_NAME})*"
_CARRIER = re.compile(rf"(?:argv\[(\d+)\]:)?({_DOTTED})(?:\|(--{_NAME}|{_NAME}=))?")


def check_carrier(locator: str) -> str:
    """Validate a prepared-request locator and return it.

    A locator names where a value sits in the prepared ``NativeInvocation``. ``a.b.c`` walks
    the nested ``settings`` mapping. ``argv[N]:a.b`` walks the JSON document named by
    ``argv[N]``. ``a.b|--flag`` is the list element after ``--flag`` in the list at ``a.b``
    and ``a.b|key=`` the text after ``key=`` in the list element that starts with it.
    """
    if not isinstance(locator, str) or not _CARRIER.fullmatch(locator):
        raise ValueError(f"Invalid prepared-request locator: {locator!r}")
    return locator


def carrier_parts(locator: str) -> tuple[int | None, str, str | None]:
    """Split a validated locator into its argv index, dotted path and list selector."""
    match = _CARRIER.fullmatch(check_carrier(locator))
    index, path, _, selector = match.groups()
    return (None if index is None else int(index)), path, selector


@dataclass(frozen=True)
class ModelField:
    """How an adapter names the effective model or the source revision it runs.

    ``kind`` is ``"name"`` or ``"revision"``. ``applied`` lists the prepared-request
    locators that carry the value after ``prepare``. ``spec`` lists the specification paths
    where a caller selects it and ``default`` the value ``prepare`` applies when none is
    given. ``fixed`` is the only value an adapter applies when the caller cannot select
    one; ``{label}`` stands for the execution label. ``equivalents`` groups the spellings
    that name one model, such as the adapter's name and its registry identifier.
    """

    kind: Literal["name", "revision"] = "name"
    applied: tuple[str, ...] = ()
    spec: tuple[str, ...] = ()
    default: str | None = None
    fixed: str | None = None
    equivalents: tuple[tuple[str, ...], ...] = ()

    def __post_init__(self):
        if self.kind not in MODEL_KINDS:
            raise ValueError(f"Unknown model field kind {self.kind!r}")
        for locator in self.applied:
            check_carrier(locator)
        for path in self.spec:
            _segments(path)
        if self.fixed is not None and (self.spec or self.default is not None):
            raise ValueError("A fixed model has no specification path or default")
        if any(len(group) < 2 for group in self.equivalents):
            raise ValueError("An equivalence group names at least two spellings")


@dataclass(frozen=True)
class SettingField:
    """One executable setting an adapter claims to support.

    ``name`` is the canonical setting name; a protocol states the setting under that name,
    at its top level or in its ``settings`` mapping. ``spec`` lists the specification paths
    ``prepare`` reads, ``default`` the value ``prepare`` applies when none is given (``UNSET``
    when the default depends on other fields, ``ABSENT`` when ``prepare`` then applies
    nothing) and ``values`` the accepted values (empty when
    unconstrained). ``applied`` lists every prepared-request locator that carries the value
    ``prepare`` produced; they must agree. ``normalize`` names the spelling map used to
    compare values: ``"dtype"`` equates ``bf16``, ``bf16-mixed`` and ``torch.bfloat16``.
    """

    name: str
    spec: tuple[str, ...] = ()
    default: Any = UNSET
    values: tuple[Any, ...] = ()
    applied: tuple[str, ...] = ()
    normalize: Literal["", "dtype"] = ""

    def __post_init__(self):
        if not re.fullmatch(_NAME, self.name):
            raise ValueError(f"Invalid setting name {self.name!r}")
        if self.normalize not in NORMALIZERS:
            raise ValueError(f"Unknown normalizer {self.normalize!r}")
        for path in self.spec:
            _segments(path)
        for locator in self.applied:
            check_carrier(locator)


@dataclass(frozen=True)
class ObservedField:
    """One value a producer reports back about how a setting was executed.

    ``source`` is ``"resident"`` for the member record of a resident run
    (``run.provenance["resident"]``) and ``"metadata"`` for ``ToolResult.metadata``. ``path``
    walks the nested mappings of that source.
    """

    setting: str
    source: Literal["resident", "metadata"]
    path: str

    def __post_init__(self):
        if self.source not in OBSERVATION_SOURCES:
            raise ValueError(f"Unknown observation source {self.source!r}")
        if not re.fullmatch(_DOTTED, self.path):
            raise ValueError(f"Invalid observation path {self.path!r}")


@dataclass(frozen=True)
class Capability:
    """Whether an adapter can execute a requested setting value.

    The result is ``"supported"`` when ``prepare`` applies the value and a receipt can show
    it, ``"unsupported"`` when no code path applies it and ``"unverifiable"`` when the code
    cannot establish that the native process ran it. ``given`` restricts the rule to
    requests whose other settings take the listed values. The most specific matching rule
    applies; a value without a rule is supported when the setting is declared.
    """

    setting: str
    value: Any
    result: Literal["supported", "unsupported", "unverifiable"]
    reason: str
    given: tuple[tuple[str, Any], ...] = ()

    def __post_init__(self):
        if self.result not in CAPABILITY_RESULTS:
            raise ValueError(f"Unknown capability result {self.result!r}")
        if not self.reason:
            raise ValueError("A capability result states its reason")


@dataclass(frozen=True)
class Declaration:
    """What one adapter package reads, controls and produces.

    ``inputs`` lists the scientific file slots. ``model`` names the effective model and
    revision fields, ``settings`` the executable settings with their prepared-request
    carriers, ``observed`` the values a producer reports and ``capabilities`` the requests
    whose execution the adapter cannot apply or prove. ``outputs`` reserves the emitted
    artifact roles. The containers may be empty.
    """

    adapter: str
    inputs: tuple[FileSlot, ...] = ()
    model: tuple[ModelField, ...] = ()
    settings: tuple[SettingField, ...] = ()
    observed: tuple[ObservedField, ...] = ()
    outputs: tuple[OutputRole, ...] = ()
    capabilities: tuple[Capability, ...] = ()

    def __post_init__(self):
        fields = [slot.field for slot in self.inputs]
        if len(set(fields)) != len(fields):
            raise ValueError("Duplicate file slot field")
        names = [setting.name for setting in self.settings]
        if len(set(names)) != len(names):
            raise ValueError("Duplicate setting name")
        kinds = [field.kind for field in self.model]
        if len(set(kinds)) != len(kinds):
            raise ValueError("Duplicate model field kind")
        for field in self.observed:
            if field.setting not in names:
                raise ValueError(f"Observed field for undeclared setting {field.setting!r}")
        for rule in self.capabilities:
            if rule.setting not in names or any(key not in names for key, _ in rule.given):
                raise ValueError(f"Capability for undeclared setting {rule.setting!r}")

    def slot(self, field: str) -> FileSlot:
        for slot in self.inputs:
            if slot.field == field:
                return slot
        raise KeyError(field)

    def setting(self, name: str) -> SettingField:
        for setting in self.settings:
            if setting.name == name:
                return setting
        raise KeyError(name)

    def __iter__(self) -> Iterator[FileSlot]:
        return iter(self.inputs)

"""Declarative descriptors of what an adapter consumes, controls and produces.

The module is standard library only so that declarations import in any environment. An
adapter package keeps one ``Declaration`` in its ``_declaration.py`` and callers reach it
through ``protrelay.tools.declaration``. Declarations define scientific input placement and the native fields that
``prepare`` inspects.

Field paths address a member or unit specification. Segments are separated by ``.``.
``*`` selects every value of a mapping and ``name[]`` selects every element of the list
under ``name``. A path without wildcards names exactly one value. Seen from a document
whose root is a list, the first segment is a bare ``[]``.

An ``OutputRole`` declares one emitted artifact role. Its ``role`` is the exact name or a
template whose ``{draw}``, ``{group}``, ``{chain}``, ``{seed}`` and ``{index}`` fields stand
for the dimensions of the output. Role names stay arbitrary strings: a role no adapter
declares is still a valid ``Artifact.role``.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from dataclasses import KW_ONLY, dataclass, replace
from typing import Any, Literal

from .settings import accepted, capability, refusal

CONTENT_KINDS = ("structure", "alignment", "template", "document")
OUTPUT_KINDS = (
    "structure",
    "confidence",
    "sequence",
    "alignment",
    "trajectory",
    "table",
    "score",
    "document",
)
# How an output relates to the native tool: "raw_native" is a file the tool wrote as is,
# "placeholder" a derived structure whose sequence is a stand-in that sequence design
# replaces, "folded" a structure predicted by a fold tool, "receipt" a document that
# records or proves a production step, and "derived" any other file ProtRelay or the
# driver computed from native outputs.
OUTPUT_MODES = ("raw_native", "placeholder", "folded", "receipt", "derived")
DIRECTIONS = ("to_emitted", "from_emitted")
_DIMENSION_PATTERNS = {
    "draw": r"[0-9]+",
    "group": r"[0-9]+",
    "index": r"[0-9]+",
    "seed": r"[0-9]+",
    "chain": r"[^/{}]+",
}
_FIELD = re.compile(r"\{([a-z]+)\}")

_SEGMENT = re.compile(r"(\*|\[\]|[A-Za-z_][A-Za-z0-9_]*(\[\])?)")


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
    if head == "[]":
        if not isinstance(value, list):
            return value
        return [_walk(item, rest, (*path, i), visit) for i, item in enumerate(value)]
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


def _find(
    value: Any,
    parts: list[str],
    path: tuple,
    found: list,
    seen: set | None = None,
) -> None:
    """Append ``(path, leaf)`` for every leaf the path ``parts`` selects, in document order.

    This is the selection of ``_walk`` without rebuilding the document. With ``seen`` a list or
    mapping that several places share (YAML aliases) is walked at the first place that reaches
    it: it is marked by its identity and by the steps of the path that remain for it.
    """
    if not parts:
        found.append((path, value))
        return
    head, rest = parts[0], parts[1:]
    if head == "[]":
        if not isinstance(value, list) or _seen(seen, value, len(parts)):
            return
        for i, item in enumerate(value):
            _find(item, rest, (*path, i), found, seen)
        return
    if head == "*":
        if not isinstance(value, dict) or _seen(seen, value, len(parts)):
            return
        for k, v in value.items():
            _find(v, rest, (*path, k), found, seen)
        return
    if not isinstance(value, dict) or _seen(seen, value, len(parts)):
        return
    key = head.removesuffix("[]")
    if key not in value:
        return
    child = value[key]
    if head.endswith("[]"):
        if isinstance(child, list) and not _seen(seen, child, len(rest) + 1):
            for i, item in enumerate(child):
                _find(item, rest, (*path, key, i), found, seen)
    else:
        _find(child, rest, (*path, key), found, seen)


def _seen(seen: set | None, value: Any, steps: int) -> bool:
    """Whether ``value`` was walked with ``steps`` steps left; marks it when it was not."""
    if seen is None:
        return False
    mark = (id(value), steps)
    if mark in seen:
        return True
    seen.add(mark)
    return False


@dataclass(frozen=True)
class Include:
    """A file of a slot that is itself a specification naming one more file.

    A file of the slot whose suffix is in ``suffixes`` is a YAML document (``yaml.safe_load``)
    that the tool reads again: ``field`` of its root is a file of the slot's kind. That file is
    read as a structure and not followed again, so the inclusion is one level deep. With
    ``elements`` the tool reads every element of a list of files that way whatever its suffix
    (it tests the suffix of a single file only).
    """

    suffixes: tuple[str, ...] = (".yaml", ".yml")
    field: str = "path"
    elements: bool = False

    def __post_init__(self):
        if not self.suffixes or any(not re.fullmatch(r"\.[a-z0-9]+", f) for f in self.suffixes):
            raise ValueError("Include suffixes are lower-case suffixes such as '.yaml'")
        if _is_wildcard(self.field):
            raise ValueError(f"An included file is named at one field: {self.field!r}")


@dataclass(frozen=True)
class FileSlot:
    """One scientific file input an adapter reads from its specification.

    ``field`` is the specification path, ``kind`` the content kind, ``formats`` the file
    suffixes the adapter accepts (empty when it does not constrain them), ``cardinality``
    ``"many"`` exactly when the path has a wildcard, ``optional`` whether the slot may be
    absent, and ``inline`` whether the adapter also accepts the document itself in place
    of a file reference. ``parse`` names how the adapter reads a ``document`` file whatever its
    suffix: JSON, YAML, or BoltzGen YAML with unique explicit keys. ``None`` leaves the
    reader to the suffix (``.json`` is JSON, anything else YAML). ``lists`` marks a field at
    which the adapter accepts one file or a list of files: each element is then a located file.
    ``include`` marks a file kind that may itself be a specification naming one more file (see
    ``Include``). A document is decoded as UTF-8 text, as the adapters read it: a byte-order
    mark or another encoding is no document of the rule. Its ``shape`` is ``"mapping"`` when the
    adapter takes only an object, ``"container"`` when it takes an object or an array, and
    ``finite`` marks a JSON document that the adapter writes out again with ``allow_nan=False``,
    so that a non-finite number (``NaN``, ``Infinity``, ``1e999``) is refused when it reads.
    ``names`` lists the fields of a document (paths from its root, with the wildcards of a field
    path) whose value the tool joins into a path of its own installation, such as a preset or a
    checkpoint: the value is a name, a list of names or a mapping whose keys are names, and a name
    that holds a path separator would make the tool read the file it spells, which no input binds.
    ``nullable`` marks an optional file field at which the tool reads a null or an empty string as
    no file: the slot then selects nothing there. ``mappings`` lists the fields of a document that
    the tool takes as a mapping whenever they are present (a null is no mapping): a value of
    another type makes the tool fail when it builds its settings. ``replaced`` lists the top-level
    keys of a ``finite`` document that the tool sets itself before it writes the document out, so
    that the finite-number rule does not apply to what the document holds there. ``directories``
    lists the fields of ``names`` that the tool also joins as a directory of the path, so that the
    bare name ``..`` is the parent of that directory and reads outside it (a code that the tool
    joins as ``mirror/<code>/<code>.cif`` is one; a stem such as ``<name>.json`` is not).
    ``artifact_locator`` marks a file field inside a document at which the tool also accepts a
    ``{role, path, sha256}`` mapping in place of the path: its path must name a declared input
    and its digest must be that input's digest.
    """

    field: str
    kind: str
    formats: tuple[str, ...] = ()
    _: KW_ONLY
    optional: bool = False
    inline: bool = False
    parse: Literal["json", "yaml", "boltzgen_yaml"] | None = None
    lists: bool = False
    include: Include | None = None
    finite: bool = False
    shape: Literal["mapping", "container"] = "mapping"
    names: tuple[str, ...] = ()
    nullable: bool = False
    mappings: tuple[str, ...] = ()
    replaced: tuple[str, ...] = ()
    directories: tuple[str, ...] = ()
    artifact_locator: bool = False

    def __post_init__(self):
        _segments(self.field)
        if self.kind not in CONTENT_KINDS:
            raise ValueError(f"Unknown content kind {self.kind!r}")
        if any(not re.fullmatch(r"\.[a-z0-9]+", f) for f in self.formats):
            raise ValueError("Formats are lower-case suffixes such as '.pdb'")
        if self.parse not in (None, "json", "yaml", "boltzgen_yaml") or (self.parse and self.kind != "document"):
            raise ValueError(f"Only a document slot is parsed, with a declared decoder: {self.field!r}")
        if self.include is not None and self.kind == "document":
            raise ValueError(f"A document slot is parsed, not included: {self.field!r}")
        if self.shape not in ("mapping", "container"):
            raise ValueError(f"Unknown document shape {self.shape!r}")
        if self.finite and self.parse != "json":
            raise ValueError(f"Only a json document has a finite-number rule: {self.field!r}")
        if (self.names or self.mappings) and self.kind != "document":
            raise ValueError(f"Only a document states fields of its own: {self.field!r}")
        for name in (*self.names, *self.mappings):
            _segments(name)
        if any(name not in self.names for name in self.directories):
            raise ValueError(f"A directory field is one of the names of {self.field!r}")
        if self.replaced and not self.finite:
            raise ValueError(f"Only a finite document replaces fields of its own: {self.field!r}")
        for name in self.replaced:
            if len(_segments(name)) != 1 or _is_wildcard(name):
                raise ValueError(f"A replaced field is a plain top-level key: {name!r}")
        if self.nullable and not self.optional:
            raise ValueError(f"Only an optional slot reads a null as no file: {self.field!r}")

    @property
    def cardinality(self) -> Literal["one", "many"]:
        return "many" if _is_wildcard(self.field) else "one"

    @property
    def root(self) -> str:
        """The top-level specification key the slot reads."""
        return _segments(self.field)[0].removesuffix("[]")

    def rewrite(self, spec: Any, visit: Callable[[tuple, Any], Any]) -> Any:
        """Return a copy of ``spec`` with ``visit(path, value)`` applied to each located value.

        Absent keys and values of an unexpected container type are left untouched; the
        adapter reports those. A ``nullable`` slot leaves a null or an empty string untouched.
        """
        if self.nullable:

            def visit(path, value, visit=visit):
                return value if value is None or value == "" else visit(path, value)

        if self.lists:

            def visit_each(path, value, visit=visit):
                if isinstance(value, list):
                    return [visit((*path, i), item) for i, item in enumerate(value)]
                return visit(path, value)

            return _walk(spec, _segments(self.field), (), visit_each)
        return _walk(spec, _segments(self.field), (), visit)

    def locate(self, spec: Any, *, once: bool = False) -> list[tuple[tuple, Any]]:
        """Return ``(path, value)`` for every value of ``spec`` the slot selects.

        A ``nullable`` slot selects no null and no empty string. With ``once`` a list or mapping
        that several places of a parsed document share (YAML aliases) is walked, and its files
        reported, at the first place that reaches it, so the work is linear in the number of
        distinct nodes of the document and not in the places that name them.
        """
        found: list[tuple[tuple, Any]] = []
        seen: set | None = set() if once else None
        _find(spec, _segments(self.field), (), found, seen)
        selected = []
        for path, value in found:
            if self.lists and isinstance(value, list):
                if _seen(seen, value, 0):
                    continue
                selected.extend(((*path, i), item) for i, item in enumerate(value))
            else:
                selected.append((path, value))
        if self.nullable:
            selected = [(p, v) for p, v in selected if v is not None and v != ""]
        return selected

    def is_element(self, path: tuple) -> bool:
        """Whether the located ``path`` is an element of a list of files (a ``lists`` slot)."""
        depth = sum(
            2 if part.endswith("[]") and part != "[]" else 1 for part in _segments(self.field)
        )
        return self.lists and len(path) == depth + 1

    def validate_document(self, content: Any, field: str = "") -> None:
        """Validate named presets, component codes and parameter mappings in a native document."""
        from reprlib import repr as short_repr

        def where(path):
            return (field or self.field) + "".join(
                f"[{part}]" if isinstance(part, int) else f".{part}" for part in path
            )

        for path, value in self.unmapped(content):
            raise ValueError(f"{where(path)} is {short_repr(value)}, not a mapping")
        for path, name in self.named(content):
            if "/" in name or "\\" in name:
                raise ValueError(
                    f"{where(path)} names {name!r}, a path: give the bare name of a file the tool ships"
                )
        for path in self.parents(content):
            raise ValueError(f"{where(path)} names '..', the parent directory: give a bare name")

    def named(self, content: Any) -> list[tuple[tuple, str]]:
        """Return ``(path, name)`` for every name that the document ``content`` states.

        A field of ``names`` holds a string (one name), a list (each string element is a name) or
        a mapping (each key is a name, as the tool iterates it). Any other value names nothing.
        """
        return self._named_at(content, self.names)

    def parents(self, content: Any) -> list[tuple]:
        """Return the path of each name of a ``directories`` field that is the bare ``..``."""
        return [path for path, name in self._named_at(content, self.directories) if name == ".."]

    @staticmethod
    def _named_at(content: Any, fields: tuple[str, ...]) -> list[tuple[tuple, str]]:
        found: list[tuple[tuple, str]] = []
        for field in fields:
            leaves: list[tuple[tuple, Any]] = []
            _find(content, _segments(field), (), leaves)
            for path, value in leaves:
                if isinstance(value, str):
                    found.append((path, value))
                elif isinstance(value, list):
                    found.extend(
                        ((*path, i), item) for i, item in enumerate(value) if isinstance(item, str)
                    )
                elif isinstance(value, dict):
                    found.extend(((*path, key), key) for key in value)
        return found

    def unmapped(self, content: Any) -> list[tuple[tuple, Any]]:
        """Return ``(path, value)`` for each field of ``mappings`` present as a non-mapping."""
        found: list[tuple[tuple, Any]] = []
        for field in self.mappings:
            leaves: list[tuple[tuple, Any]] = []
            _find(content, _segments(field), (), leaves)
            found.extend((path, value) for path, value in leaves if not isinstance(value, dict))
        return found

    def within(self, field: str) -> FileSlot | None:
        """The slot as seen from the value at ``field``, or None when it is not inside it.

        A document slot at ``field`` holds a settings document, and a slot whose path continues
        ``field`` names a file inside that document. The result addresses the same file from
        the document's root.
        """
        if self.field.startswith(field + "."):
            rest = self.field[len(field) + 1 :]
        elif self.field.startswith(field + "[]") and self.field[len(field) + 2 :][:1] in ("", "."):
            # The document's root is a list: the slot continues the elements of ``field``.
            rest = self.field[len(field) :]
        else:
            return None
        return replace(self, field=rest)

    def included(self) -> FileSlot:
        """The file an included specification names, as a slot of that specification's root."""
        if self.include is None:
            raise ValueError(f"{self.field!r} includes no specification")
        return FileSlot(self.include.field, self.kind, self.formats, optional=True)


@dataclass(frozen=True)
class RoleAlias:
    """A historical name for an emitted role, valid only in one stated context.

    ``name`` is the historical spelling, ``format`` the document or format version in which
    it appears (for example ``"placeholder.json/1"``) and ``direction`` how it translates:
    ``"to_emitted"`` reads the name found in that document as the declared role,
    ``"from_emitted"`` writes the declared role under the historical name for that reader.
    The producer is the adapter whose declaration holds the alias. An alias never makes a
    role resolvable outside its producer, format and direction.
    """

    name: str
    format: str
    direction: Literal["to_emitted", "from_emitted"] = "to_emitted"

    def __post_init__(self):
        if not self.name or not self.format:
            raise ValueError("An alias needs a name and a format")
        if self.direction not in DIRECTIONS:
            raise ValueError(f"Unknown alias direction {self.direction!r}")


@dataclass(frozen=True)
class OutputRole:
    """One artifact role an adapter emits.

    ``role`` is the exact role name or a template over ``dimensions`` (``draw``, ``group``,
    ``chain``, ``seed``, ``index``). ``kind`` is the content kind, ``mode`` how the file
    relates to the native tool (see ``OUTPUT_MODES``), ``producer`` the adapter package
    (filled in by ``Declaration``), ``cardinality`` ``"many"`` exactly when the role has
    dimensions, ``optional`` whether a complete result may lack it, ``formats`` the file
    suffixes of the content and ``aliases`` the historical names with their contexts.
    A role that is the same physical file as another role is still its own declared role.
    """

    role: str
    kind: str | None = None
    mode: str | None = None
    _: KW_ONLY
    producer: str = ""
    optional: bool = False
    formats: tuple[str, ...] = ()
    aliases: tuple[RoleAlias, ...] = ()

    def __post_init__(self):
        if not self.role:
            raise ValueError("An output role needs a name")
        if self.kind is not None and self.kind not in OUTPUT_KINDS:
            raise ValueError(f"Unknown output kind {self.kind!r}")
        if self.mode is not None and self.mode not in OUTPUT_MODES:
            raise ValueError(f"Unknown output mode {self.mode!r}")
        fields = self.dimensions
        if len(set(fields)) != len(fields):
            raise ValueError(f"Dimensions of {self.role!r} must be its template fields")
        if any(f not in _DIMENSION_PATTERNS for f in fields):
            raise ValueError(f"Unknown dimension in {self.role!r}")
        if re.sub(_FIELD, "", self.role).count("{") or re.sub(_FIELD, "", self.role).count("}"):
            raise ValueError(f"Malformed role template {self.role!r}")
        if any(not re.fullmatch(r"\.[a-z0-9]+", f) for f in self.formats):
            raise ValueError("Formats are lower-case suffixes such as '.pdb'")
        keys = {(a.name, a.format, a.direction) for a in self.aliases}
        if len(keys) != len(self.aliases):
            raise ValueError(f"Duplicate alias on {self.role!r}")

    @property
    def dimensions(self) -> tuple[str, ...]:
        return tuple(_FIELD.findall(self.role))

    @property
    def cardinality(self) -> Literal["one", "many"]:
        return "many" if self.dimensions else "one"

    @property
    def pattern(self) -> re.Pattern:
        """The regular expression that a role name of this declaration matches."""
        parts = re.split(_FIELD, self.role)
        text = "".join(
            re.escape(part) if i % 2 == 0 else f"(?P<{part}>{_DIMENSION_PATTERNS[part]})"
            for i, part in enumerate(parts)
        )
        return re.compile(text)

    def match(self, name: str) -> dict[str, str] | None:
        """The dimension values of ``name`` when it is a name of this role, else None."""
        found = self.pattern.fullmatch(name)
        return None if found is None else found.groupdict()

    def name(self, **values: object) -> str:
        """Render the role name for the given dimension values."""
        if set(values) != set(self.dimensions):
            raise ValueError(f"Give exactly the dimensions {self.dimensions} for {self.role!r}")
        name = self.role.format(**values)
        if self.match(name) is None:
            raise ValueError(f"Invalid dimension value for {self.role!r}")
        return name


def role_matches(entry: object, role: str) -> bool:
    """True when ``entry`` names the artifact role ``role``.

    An entry is the exact role string, or a template over dimensions such as
    ``draw_{draw}_structure`` that names the role of every draw. The identical string
    always matches, so a role that merely contains braces stays valid.
    """
    if not isinstance(entry, str):
        return False
    if entry == role:
        return True
    fields = tuple(_FIELD.findall(entry))
    if not fields:
        return False
    try:
        template = OutputRole(entry)
    except ValueError:
        return False
    return template.match(role) is not None


def per_draw(*roles: OutputRole) -> tuple[OutputRole, ...]:
    """Each role as the single-draw name followed by its ``draw_{draw}_`` variant."""
    out = []
    for role in roles:
        out.append(role)
        out.append(
            replace(
                role,
                role="draw_{draw}_" + role.role,
                aliases=(),
            )
        )
    return tuple(out)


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


@dataclass(frozen=True)
class ModelField:
    """How an adapter names the effective model or the source revision it runs.

    ``kind`` is ``"name"`` or ``"revision"``; ``prepare`` records the value it applies as
    ``name`` or ``source_sha`` of the invocation's ``settings["model"]``. ``spec`` lists the
    specification paths where a caller selects it and ``default`` the value ``prepare``
    applies when none is given. ``fixed`` is the only value an adapter applies when the
    caller cannot select one; ``{label}`` stands for the execution label. ``equivalents``
    groups the spellings that name one model, such as the adapter's name and its registry
    identifier.
    """

    kind: Literal["name", "revision"] = "name"
    spec: tuple[str, ...] = ()
    default: str | None = None
    fixed: str | None = None
    equivalents: tuple[tuple[str, ...], ...] = ()

    def __post_init__(self):
        if self.kind not in MODEL_KINDS:
            raise ValueError(f"Unknown model field kind {self.kind!r}")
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
    nothing) and ``values`` the literal spellings ``prepare`` accepts for a specification
    value (empty when unconstrained). ``prepare`` records the value it applies under ``name``
    in the invocation's ``settings["requested"]`` and leaves an ``ABSENT`` setting the caller
    did not state out. ``normalize`` names the spelling map used to compare a protocol value
    with a requested or observed one: ``"dtype"`` equates ``bf16``, ``bf16-mixed`` and
    ``torch.bfloat16``. It never widens ``values``.
    """

    name: str
    spec: tuple[str, ...] = ()
    default: Any = UNSET
    values: tuple[Any, ...] = ()
    normalize: Literal["", "dtype"] = ""

    def __post_init__(self):
        if not re.fullmatch(_NAME, self.name):
            raise ValueError(f"Invalid setting name {self.name!r}")
        if self.normalize not in NORMALIZERS:
            raise ValueError(f"Unknown normalizer {self.normalize!r}")
        for path in self.spec:
            _segments(path)


    def specified(self, spec: dict, default=UNSET):
        """Return the first declared setting present in the specification."""
        for path in self.spec:
            leaves = []
            _find(spec, _segments(path), (), leaves)
            if leaves:
                return leaves[0][1]
        return default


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
class Misplaced:
    """A specification field the adapter does not read where an author is likely to state it.

    ``field`` is the path the specification states the value at, ``expected`` the path the
    adapter reads instead (empty when no field of the adapter takes the value) and ``reason``
    optional context. A conditional entry names the input it requires for the adapter to
    apply its value. The value has no effect where it stands, so a validated shard that
    states it there is refused. Every other spelling of a declared setting is derived from
    the setting's ``spec`` paths and need not be listed.
    """

    field: str
    expected: str = ""
    reason: str = ""
    requires_input: str = ""

    def __post_init__(self):
        for path in (self.field, self.expected):
            if path and not re.fullmatch(_DOTTED, path):
                raise ValueError(f"Invalid specification path {path!r}")
        if self.requires_input and not re.fullmatch(_NAME, self.requires_input):
            raise ValueError(f"Invalid required input name {self.requires_input!r}")
        if not self.field or self.field == self.expected:
            raise ValueError("A misplaced field differs from the path it belongs at")


    def message(self, adapter: str) -> str:
        if self.requires_input:
            return f"Specification field {self.field!r} requires a nonempty {self.requires_input!r} input"
        where = (
            f"state it at {self.expected!r}" if self.expected else f"no field of {adapter} takes it"
        )
        message = f"Specification field {self.field!r} is not read by {adapter} where it stands; {where}"
        return f"{message}: {self.reason}" if self.reason else message


@dataclass(frozen=True)
class GuardFacts:
    """The guards a tool's native modules enforce themselves.

    ``imports`` is true when the native side checks that the vendor package was imported
    from the bound checkout, and ``assets`` when it re-hashes the bound asset files.
    ``download`` is how it keeps the vendor from fetching files: ``"hook"`` replaces the
    vendor downloader, ``"env"`` sets the offline variables of the hub libraries,
    ``"precheck"`` requires every local file before the vendor import, ``"protocol"``
    records and checks a no-download receipt and ``"none"`` leaves it to the environment.
    ``network`` lists the intentional network modes of the tool (``"msa"`` for the search
    service client).
    """

    imports: bool = False
    assets: bool = False
    download: Literal["hook", "env", "precheck", "protocol", "none"] = "none"
    network: tuple[str, ...] = ()


@dataclass(frozen=True)
class Declaration:
    """What one adapter package reads, controls and produces.

    ``inputs`` lists the scientific file slots. ``model`` names the effective model and
    revision fields, ``settings`` the executable settings, ``observed`` the values a
    producer reports (at most one per setting) and ``capabilities`` the requests whose
    execution the adapter cannot apply or prove. ``outputs`` lists every artifact role the
    adapter emits; each entry takes this declaration's adapter as its producer.
    ``misplaced`` lists the fields that sibling adapters read and this one does not. The
    containers may be empty. ``guards`` states the guards the native modules enforce.
    ``ordered_units`` marks a tool that runs a frozen ordered group of members as one native
    request (a shard's ``unit_spec``). ``model_from_binding`` marks a tool whose binding's
    source revision and model name select the model, whose protocol pins the model assets by
    fingerprint (``model_assets``) and whose adapter exports ``feature_defaults(spec)`` and
    ``resolve_model(runtime)`` for alignment without preparation. ``direct_locators`` lists
    the top-level specification keys that a direct call may set to a local deployment path and
    that a shard takes from its binding instead. ``placeholder_format`` is the
    ``native_format`` of the placeholder receipt the adapter writes (empty when it writes none).
    """

    adapter: str
    inputs: tuple[FileSlot, ...] = ()
    model: tuple[ModelField, ...] = ()
    settings: tuple[SettingField, ...] = ()
    observed: tuple[ObservedField, ...] = ()
    outputs: tuple[OutputRole, ...] = ()
    capabilities: tuple[Capability, ...] = ()
    misplaced: tuple[Misplaced, ...] = ()
    guards: GuardFacts = GuardFacts()
    ordered_units: bool = False
    model_from_binding: bool = False
    direct_locators: frozenset[str] = frozenset()
    placeholder_format: str = ""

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
        observed = [field.setting for field in self.observed]
        if len(set(observed)) != len(observed):
            raise ValueError("Duplicate observed setting")
        for field in self.observed:
            if field.setting not in names:
                raise ValueError(f"Observed field for undeclared setting {field.setting!r}")
        for rule in self.capabilities:
            if rule.setting not in names or any(key not in names for key, _ in rule.given):
                raise ValueError(f"Capability for undeclared setting {rule.setting!r}")
        stated = [entry.field for entry in self.misplaced]
        if len(set(stated)) != len(stated):
            raise ValueError("Duplicate misplaced field")
        read = {path for field in (*self.settings, *self.model) for path in field.spec}
        misplaced = list(self.misplaced)
        for setting in self.settings:
            for path in (setting.name, f"settings.{setting.name}"):
                if setting.spec and path not in read and path not in stated:
                    misplaced.append(Misplaced(path, setting.spec[0]))
                    stated.append(path)
        object.__setattr__(self, "misplaced", tuple(misplaced))
        outputs = []
        for output in self.outputs:
            if output.producer not in ("", self.adapter):
                raise ValueError(f"Output {output.role!r} belongs to another producer")
            outputs.append(replace(output, producer=self.adapter))
        object.__setattr__(self, "outputs", tuple(outputs))
        roles = [o.role for o in self.outputs]
        if len(set(roles)) != len(roles):
            raise ValueError("Duplicate output role")
        aliases = [(a.name, a.format, a.direction) for o in self.outputs for a in o.aliases]
        if len(set(aliases)) != len(aliases):
            raise ValueError("An alias names two roles in one context")
        for alias, *_ in aliases:
            if any(o.match(alias) is not None for o in self.outputs):
                raise ValueError(f"Alias {alias!r} is also an emitted role name")

    def misplaced_values(self, spec: dict) -> Iterator[tuple[Misplaced, Any]]:
        """Yield fields whose values the native request would silently omit."""
        for entry in self.misplaced:
            if entry.requires_input and spec.get(entry.requires_input):
                continue
            leaves = []
            _find(spec, _segments(entry.field), (), leaves)
            for _, value in leaves:
                yield entry, value

    def validate_spec(self, spec: dict) -> None:
        """Reject misplaced scientific settings before creating native inputs."""
        problems = [entry.message(self.adapter) for entry, _ in self.misplaced_values(spec)]
        context = {}
        for field in self.settings:
            value = field.specified(spec, field.default)
            if value is not UNSET and value is not ABSENT:
                context[field.name] = value
        for field in self.settings:
            if field.name not in context:
                continue
            value = context[field.name]
            if not accepted(field, value):
                problems.append(refusal(field, field.name, value))
            else:
                state, reason = capability(self, field.name, value, context)
                if state == "unsupported":
                    problems.append(f"The adapter cannot apply {field.name}={value!r}: {reason}")
        if problems:
            raise ValueError("; ".join(problems))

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

    def output(self, name: str) -> tuple[OutputRole, dict[str, str]]:
        """The declared output that emits the role ``name`` and its dimension values.

        Raises ``KeyError`` for an undeclared name and ``ValueError`` when two declared
        outputs both claim it.
        """
        found = [(o, v) for o in self.outputs if (v := o.match(name)) is not None]
        if not found:
            raise KeyError(name)
        if len(found) > 1:
            raise ValueError(f"Role {name!r} is declared by more than one output")
        return found[0]

    def select(self, *, kind: str | None = None, mode: str | None = None) -> tuple[OutputRole, ...]:
        """The declared outputs with the given content kind and mode (None matches any)."""
        return tuple(
            o
            for o in self.outputs
            if (kind is None or o.kind == kind) and (mode is None or o.mode == mode)
        )

    def resolve_alias(self, name: str, *, format: str, direction: str = "to_emitted") -> OutputRole:
        """The declared output a historical ``name`` designates in one stated context.

        The name is only an alias of the output that lists it with this ``format`` and
        ``direction``; any other context raises ``KeyError``.
        """
        found = [
            o
            for o in self.outputs
            for a in o.aliases
            if (a.name, a.format, a.direction) == (name, format, direction)
        ]
        if not found:
            raise KeyError(name)
        if len(found) > 1:
            raise ValueError(f"Alias {name!r} is ambiguous")
        return found[0]

"""Versioned wire documents: tags, versions, required members and their types.

Every persisted or transported document has a kind. A document may carry its kind in a
top-level ``kind`` string beside an integer ``schema_version``. Documents written without a
tag (untagged version 1) are read by the context of the reader and by their
shape; a ``kind`` member that is not a string (null, a number, a collection) is no tag but a
member of an untagged document, as a historical writer's extension. The reader of a kind
accepts exactly:

- an untagged document whose ``schema_version`` is the integer 1 and whose members have the
  declared types, or
- a document tagged with this kind, an integer ``schema_version`` that the kind supports and
  members of the declared types.

An explicit tag of another kind or of no known kind, an unsupported version, a boolean,
string or float version, a member of the wrong type, a duplicate member, a tagged document
that carries a member of another kind and an untagged document that holds the required
members of two kinds are refused with an error that names the kind, the version and the
field. An untagged document keeps any other member it carries: a historical writer's
extension may share its name with a member of another kind. This module needs nothing
beyond the standard library.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

#: Member that names the kind of a tagged document.
TAG = "kind"
#: Member that carries the integer version.
VERSION = "schema_version"
#: The only version any kind has; an untagged document is this version.
CURRENT = 1


class WireError(ValueError):
    """A document violates the wire contract of a kind.

    ``kind`` is the kind the reader expected, ``version`` the version the document declares
    (``None`` when absent or unusable), ``field`` the member path and ``reason`` the rule.
    """

    def __init__(self, kind: str, version: Any, field: str, reason: str):
        self.kind = kind
        self.version = version
        self.field = field
        self.reason = reason
        stated = "" if version is None else f" (version {version!r})"
        super().__init__(f"{kind}{stated}: field {field}: {reason}")


@dataclass(frozen=True)
class Wire:
    """What a reader established about an accepted document."""

    kind: str
    version: int
    tagged: bool


@dataclass(frozen=True)
class Field:
    """One member: a primitive type, or a list, mapping or row of other kinds.

    ``type`` is one of ``str``, ``int``, ``number``, ``bool``, ``list``, ``dict``, ``any``.
    ``items`` names a primitive or a kind for each list element and ``values`` for each value
    of a mapping. ``unique`` names a member of the list rows that must not repeat.
    """

    type: str
    required: bool = True
    nullable: bool = False
    items: str | None = None
    values: str | None = None
    unique: str | None = None


@dataclass(frozen=True)
class Kind:
    """A document kind. A nested kind is a row inside another document and has no tag."""

    name: str
    fields: Mapping[str, Field]
    nested: bool = False
    closed: bool = False
    versions: frozenset[int] = frozenset({CURRENT})


def _kind(name, fields, **options):
    return Kind(name, fields, **options)


_STR = Field("str")
_ROLE = {"role": _STR, "path": _STR, "sha256": _STR}

_KINDS = [
    _kind("artifact", _ROLE, nested=True, closed=True),
    _kind(
        "tool_result",
        {
            "member_id": _STR,
            "tool": _STR,
            "state": _STR,
            "artifacts": Field("list", required=False, items="artifact"),
            "metadata": Field("dict", required=False),
        },
        nested=True,
        closed=True,
    ),
    _kind(
        "worker_result",
        {
            "shard_id": _STR,
            "attempt": _STR,
            "protocol_id": _STR,
            "task_id": _STR,
            "results": Field("list", items="tool_result", unique="member_id"),
        },
    ),
    _kind("shard_member", {"member_id": _STR}, nested=True),
    _kind("shard_input", {"role": _STR, "sha256": _STR, "path": Field("any")}, nested=True),
    _kind(
        "shard",
        {
            "shard_id": _STR,
            "tool": _STR,
            "protocol": Field("dict"),
            "members": Field("list", items="shard_member", unique="member_id"),
            "admit": Field("list", required=False, items="str", nullable=True),
            "attempt": Field("str", required=False, nullable=True),
            "binding": Field("dict", required=False, nullable=True),
            "inputs": Field("list", required=False, items="shard_input", nullable=True),
            "requirements": Field("dict", required=False, nullable=True),
            "unit_spec": Field("dict", required=False, nullable=True),
            "max_attempts": Field("any", required=False),
            "output_dir": Field("str", required=False, nullable=True),
            "timeout": Field("any", required=False),
            "local_lifecycle": Field("any", required=False),
            "return_checkpoint": Field("dict", required=False, nullable=True),
            "execution_mode": Field("str", required=False, nullable=True),
        },
    ),
    _kind(
        "score_outcome",
        {
            "score_id": _STR,
            "parent_id": _STR,
            "prediction_id": _STR,
            "disposition": _STR,
            "evaluator": _STR,
            "measurements": Field("dict"),
            # ParentOutcome does not check these two members, so a receipt can hold a null.
            "parameters": Field("dict", nullable=True),
            "inputs": Field("dict"),
            "evidence": Field("dict", required=False, nullable=True),
        },
        nested=True,
        closed=True,
    ),
    _kind("score_batch", {"outcomes": Field("list", items="score_outcome", unique="score_id")}),
    _kind("staged_member", _ROLE, nested=True, closed=True),
    _kind("staged_parents", {"members": Field("dict", values="staged_member")}),
    _kind(
        "observation",
        {
            "role": _STR,
            "instances": Field("list", items="str"),
            "value": Field("number", nullable=True),
        },
        nested=True,
        closed=True,
    ),
    _kind(
        "observation_summary",
        {
            "molecule": Field("dict"),
            "observations": Field("list", items="observation"),
            "total": Field("int"),
            "observed": Field("int"),
        },
    ),
    _kind(
        "measurement",
        {
            "name": _STR,
            "value": Field("number", nullable=True),
            "units": _STR,
            "evaluator": _STR,
            "parameters": Field("dict"),
            "inputs": Field("list", items="str"),
            "availability": _STR,
            "reason": _STR,
        },
        nested=True,
        closed=True,
    ),
    _kind(
        "measurement_set",
        {
            "measurements": Field("list", items="measurement"),
            "source": Field("dict", required=False),
        },
    ),
    _kind(
        "result_manifest",
        {
            "member_id": _STR,
            "tool": _STR,
            "protocol": Field("dict"),
            "sequence_id": Field("str", nullable=True),
            "prediction_id": Field("str", nullable=True),
            "state": _STR,
            "artifacts": Field("list", items="artifact"),
            "metadata": Field("dict"),
            "attempt_id": _STR,
            "parent_ids": Field("list", required=False, items="str"),
            "attempts": Field("list", required=False, items="result_manifest"),
        },
    ),
]

#: Every kind by name.
KINDS: Mapping[str, Kind] = {kind.name: kind for kind in _KINDS}

#: Names of the kinds that stand alone as documents and may carry a tag.
DOCUMENTS = tuple(kind.name for kind in _KINDS if not kind.nested)

_PRIMITIVES = {"str", "int", "number", "bool", "list", "dict", "any"}

# A top-level member that one document kind declares and another does not may mark a mix.
_OWNERS: dict[str, set[str]] = {}
for _doc in DOCUMENTS:
    for _name in KINDS[_doc].fields:
        _OWNERS.setdefault(_name, set()).add(_doc)


def is_number(value: Any) -> bool:
    """True for an int or float (not a bool) that is finite and within the float range."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _is(value: Any, type_: str) -> bool:
    if type_ == "any":
        return True
    if type_ == "str":
        return isinstance(value, str)
    if type_ == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    if type_ == "number":
        return is_number(value)
    if type_ == "bool":
        return isinstance(value, bool)
    if type_ == "list":
        # A document built in memory may hold tuples; parsed JSON holds lists.
        return isinstance(value, (list, tuple))
    if type_ == "dict":
        return isinstance(value, dict)
    raise ValueError(f"Unknown wire type {type_}")


def _check_value(value, spec: Field, ctx: _Context, path: str) -> None:
    if value is None and spec.nullable:
        return
    if not _is(value, spec.type):
        raise ctx.error(path, f"expected {spec.type}, found {_describe(value)}")
    if spec.type == "list" and spec.items is not None:
        seen = set()
        for index, item in enumerate(value):
            where = f"{path}[{index}]"
            _check_target(item, spec.items, ctx, where)
            if spec.unique is not None:
                key = item.get(spec.unique)
                if isinstance(key, (str, int)) and key in seen:
                    raise ctx.error(f"{where}.{spec.unique}", f"duplicate {key!r}")
                seen.add(key)
    elif spec.type == "dict" and spec.values is not None:
        for key, item in value.items():
            _check_target(item, spec.values, ctx, f"{path}.{key}")


def _check_target(value, target: str, ctx: _Context, path: str) -> None:
    if target in _PRIMITIVES:
        if not _is(value, target):
            raise ctx.error(path, f"expected {target}, found {_describe(value)}")
        return
    kind = KINDS[target]
    if not isinstance(value, dict):
        raise ctx.error(path, f"expected a {target} object, found {_describe(value)}")
    _check_members(value, kind, ctx, path)


def _check_members(document: Mapping, kind: Kind, ctx: _Context, path: str) -> None:
    prefix = f"{path}." if path else ""
    for name, spec in kind.fields.items():
        if name not in document:
            if spec.required:
                raise ctx.error(f"{prefix}{name}", "required member is missing")
            continue
        _check_value(document[name], spec, ctx, f"{prefix}{name}")
    if kind.closed:
        extra = sorted(set(document) - set(kind.fields))
        if extra:
            raise ctx.error(f"{prefix}{extra[0]}", f"unexpected member of {kind.name}")


def _describe(value: Any) -> str:
    return "null" if value is None else type(value).__name__


def _holds(document: Mapping, other: str, kind: str) -> bool:
    """True when ``document`` holds the complete required content of the document kind ``other``.

    Every member ``other`` declares must be valid, and every member it requires that ``kind``
    does not declare must be present and, if it is a collection, not empty: an empty list or
    mapping under the name of another kind's member says nothing about the document.
    """
    spec = KINDS[other]
    for name, field in spec.fields.items():
        if not field.required or name in KINDS[kind].fields:
            continue
        value = document.get(name)
        if name not in document or (isinstance(value, (list, tuple, dict)) and not value):
            return False
    try:
        _check_members(document, spec, _Context(other), "")
    except WireError:
        return False
    return True


class _Context:
    """The kind a reader expects and the version its document declares, for error text."""

    def __init__(self, kind: str, version: Any = None, refusal: str | None = None):
        self.kind = kind
        self.version = version
        self.refusal = refusal

    def error(self, field: str, reason: str) -> WireError:
        return WireError(self.kind, self.version, field, reason)

    def refuse(self, field: str, reason: str) -> WireError:
        """An error about the tag or version, phrased as the reader's own refusal if it has one."""
        return self.error(field, f"{self.refusal} ({reason})" if self.refusal else reason)


def check(document: Any, kind: str, *, refusal: str | None = None) -> Wire:
    """Validate ``document`` as the document kind ``kind`` and report what was accepted.

    Raises ``WireError`` (a ``ValueError``) when the tag, version, members, member types or
    uniqueness rules are violated. ``refusal`` is a reader's own sentence for a document whose
    tag or version it cannot read; it leads the reason of that error.
    """
    spec = KINDS[kind]
    ctx = _Context(kind, refusal=refusal)
    if not isinstance(document, Mapping) or not isinstance(document, dict):
        raise ctx.error("<document>", f"expected an object, found {_describe(document)}")
    if spec.nested:
        _check_members(document, spec, ctx, "")
        return Wire(kind, CURRENT, False)
    version = document.get(VERSION)
    ctx.version = version if isinstance(version, (int, str, float, bool)) else None
    if VERSION not in document:
        raise ctx.refuse(VERSION, "required member is missing")
    if not _is(version, "int"):
        raise ctx.refuse(VERSION, f"expected int, found {_describe(version)}")
    # Only a string names a kind. The 75cc0f72 and 20672cd readers ignored every member they
    # did not read, so a consumer's `kind` that is not a string is an extension member.
    tagged = is_tagged(document)
    if tagged:
        tag = document[TAG]
        if tag not in DOCUMENTS:
            raise ctx.refuse(
                TAG,
                f"unknown kind {tag!r}; a string kind names one of {', '.join(DOCUMENTS)}, "
                "a kind that is not a string is a member of an untagged document",
            )
        if tag != kind:
            raise ctx.refuse(TAG, f"document is tagged {tag!r}")
        if version not in spec.versions:
            raise ctx.refuse(VERSION, f"unsupported version {version}")
    elif version != CURRENT:
        raise ctx.refuse(VERSION, f"unsupported version {version}")
    for name in document:
        if name in spec.fields or name in (TAG, VERSION) or name not in _OWNERS:
            continue
        owners = sorted(_OWNERS[name])
        # The tag names the kind, so a member of another kind has no place in the document.
        # Without a tag the reader's kind decides, and a member of another kind is a legacy
        # extension unless the document also holds everything that other kind requires.
        if tagged:
            raise ctx.error(name, f"member of {', '.join(owners)}, not of {kind}")
        for other in owners:
            if other != kind and _holds(document, other, kind):
                raise ctx.error(
                    name,
                    f"member of {', '.join(owners)}, not of {kind}; the document also holds "
                    f"the required members of {other}",
                )
    _check_members(document, spec, ctx, "")
    return Wire(kind, version, tagged)


def _no_duplicates(pairs):
    seen = {}
    for key, value in pairs:
        if key in seen:
            raise _Duplicate(key)
        seen[key] = value
    return seen


class _Duplicate(Exception):
    pass


def parse(data: str | bytes, name: str = "document") -> Any:
    """Parse JSON text strictly, without checking a kind: a duplicate member is an error.

    Every reader of raw wire bytes goes through this parser, so a member written twice never
    resolves to its last value. Whatever the parser cannot read is a ``WireError`` named
    ``name`` at ``<document>``: bytes that are not Unicode text, nesting beyond the parser's
    recursion limit and an integer with more digits than Python converts. A ``NaN``,
    ``Infinity`` or ``-Infinity`` literal parses to the float, because archived writers
    emitted them. Use it for a document that has no kind (a launch receipt, a prepared
    invocation) and ``loads`` for one that has.
    """
    try:
        return json.loads(data, object_pairs_hook=_no_duplicates)
    except _Duplicate as exc:
        raise WireError(name, None, str(exc.args[0]), "duplicate member") from None
    except json.JSONDecodeError as exc:
        raise WireError(name, None, "<document>", f"not JSON: {exc.msg}") from None
    except UnicodeDecodeError as exc:
        raise WireError(
            name, None, "<document>", f"not JSON: undecodable bytes ({exc.reason})"
        ) from None
    except RecursionError:
        raise WireError(name, None, "<document>", "not JSON: nested too deeply") from None
    except ValueError as exc:  # an integer with more digits than int() converts
        raise WireError(name, None, "<document>", f"not JSON: {exc}") from None


def loads(data: str | bytes, kind: str, *, refusal: str | None = None) -> dict:
    """Parse JSON text strictly and validate it as ``kind``; a duplicate member is an error.

    ``parse`` reads the text, so what it cannot read is a ``WireError`` of ``kind`` at
    ``<document>``. Only the members declared ``number`` must be finite, so free-form members
    (metadata, parameters, protocol) stay readable.
    """
    document = parse(data, kind)
    check(document, kind, refusal=refusal)
    return document


def tag(document: Mapping, kind: str) -> dict:
    """The explicit form of ``document``: its members under ``kind`` and the current version.

    The tag owns ``kind``: a ``kind`` extension member of an untagged document is replaced.
    """
    if kind not in DOCUMENTS:
        raise ValueError(f"No document kind {kind!r}")
    body = {k: v for k, v in document.items() if k not in (TAG, VERSION)}
    return {TAG: kind, VERSION: CURRENT, **body}


def is_tagged(document: Mapping) -> bool:
    """True when the document carries an explicit ``kind`` string.

    A ``kind`` member of another type belongs to an untagged document and is not a tag.
    """
    return isinstance(document.get(TAG), str)


def follow(source: Mapping, document: Mapping, kind: str) -> dict:
    """Write ``document`` in the form of ``source``: tagged as ``kind`` if the source is tagged.

    A worker uses this so that a request in the explicit form returns an explicit envelope and
    an untagged request returns untagged version 1 bytes.
    """
    return tag(document, kind) if is_tagged(source) else dict(document)

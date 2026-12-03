"""Schemas and strict JSON readers for current ProtRelay wire documents."""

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
#: Version of the public document envelope.
CURRENT = 2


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
            "artifacts": Field("list", items="artifact"),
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
    _kind("shard_protocol", {"settings": Field("dict", required=False)}, nested=True),
    _kind("member_spec", {"runtime": Field("dict", required=False)}, nested=True),
    _kind("unit_native_member", {"member_id": _STR}, nested=True),
    _kind(
        "unit_spec",
        {
            "members": Field("list", items="unit_native_member", unique="member_id"),
            "batch_size": Field("int"),
            "seed": Field("int"),
            "runtime": Field("dict", required=False),
        },
        nested=True,
    ),
    _kind(
        "shard_requirements",
        {
            "size": Field("int"),
            "stageable_sites": Field("list", items="str"),
        },
        nested=True,
    ),
    _kind(
        "shard_member",
        {"member_id": _STR, "spec": Field("member_spec"), "lineage": Field("dict", required=False)},
        nested=True,
        closed=True,
    ),
    _kind(
        "unit_member",
        {"member_id": _STR, "lineage": Field("dict", required=False)},
        nested=True,
        closed=True,
    ),
    _kind("shard_input", _ROLE, nested=True, closed=True),
    _kind(
        "shard",
        {
            "shard_id": _STR,
            "tool": _STR,
            "protocol": Field("shard_protocol"),
            "members": Field("list", items="shard_member", unique="member_id"),
            "admit": Field("list", required=False, items="str"),
            "attempt": Field("str", required=False),
            "binding": Field("dict", required=False),
            "inputs": Field("list", required=False, items="shard_input"),
            "requirements": Field("shard_requirements", required=False),
            "unit_spec": Field("unit_spec", required=False),
            "slurm_array_count": Field("int", required=False),
            "max_attempts": Field("int", required=False),
            "output_dir": Field("str", required=False),
            "timeout": Field("number", required=False),
            "local_lifecycle": Field("bool", required=False),
            "return_checkpoint": Field("dict", required=False),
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
            "parameters": Field("dict"),
            "inputs": Field("dict"),
            "evidence": Field("dict", required=False),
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
    if spec.type in KINDS:
        _check_target(value, spec.type, ctx, path)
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
    if not kind.nested:
        for name, expected in ((TAG, kind.name), (VERSION, CURRENT)):
            if type(value.get(name)) is not type(expected) or value[name] != expected:
                raise ctx.error(f"{path}.{name}", f"expected {expected!r}")
    _check_members(value, kind, ctx, path)


def _check_members(document: Mapping, kind: Kind, ctx: _Context, path: str) -> None:
    prefix = f"{path}." if path else ""
    for name, spec in kind.fields.items():
        if name not in document:
            if spec.required:
                raise ctx.error(f"{prefix}{name}", "required member is missing")
            continue
        if kind.name == "shard" and name == "members" and "unit_spec" in document:
            if document.get("tool") != "rfd4":
                raise ctx.error("unit_spec", "ordered units require rfd4")
            spec = Field("list", items="unit_member", unique="member_id")
        _check_value(document[name], spec, ctx, f"{prefix}{name}")
    if kind.name in {"tool_result", "result_manifest"} and document["state"] not in {
        "complete",
        "rejected",
        "missing",
        "failed",
    }:
        raise ctx.error(f"{prefix}state", "unknown native disposition")
    if kind.closed or not kind.nested:
        allowed = set(kind.fields) if kind.nested else {*kind.fields, TAG, VERSION}
        extra = sorted(set(document) - allowed)
        if extra:
            raise ctx.error(f"{prefix}{extra[0]}", f"unexpected member of {kind.name}")


def _json_values(value, ctx, path=""):
    """Locate non-JSON values even inside open scientific settings or metadata."""
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ctx.error(path or "<document>", "object keys must be strings")
            _json_values(item, ctx, f"{path}.{key}" if path else key)
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _json_values(item, ctx, f"{path}[{index}]")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ctx.error(path, "non-finite number")
    elif value is not None and not isinstance(value, (bool, str, int, float)):
        raise ctx.error(path, f"not a JSON value: {type(value).__name__}")


def _describe(value: Any) -> str:
    return "null" if value is None else type(value).__name__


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
    if not isinstance(document, dict):
        raise ctx.error("<document>", f"expected an object, found {_describe(document)}")
    if not spec.nested:
        ctx.version = document.get(VERSION)
    try:
        _json_values(document, ctx)
    except RecursionError:
        raise ctx.error("<document>", "recursive or too deeply nested") from None
    if spec.nested:
        _check_members(document, spec, ctx, "")
        return Wire(kind, CURRENT)
    version = document.get(VERSION)
    ctx.version = version if isinstance(version, (int, str, float, bool)) else None
    if VERSION not in document:
        raise ctx.refuse(VERSION, "required member is missing")
    if not _is(version, "int"):
        raise ctx.refuse(VERSION, f"expected int, found {_describe(version)}")
    if version != CURRENT:
        raise ctx.refuse(VERSION, f"unsupported version {version}")
    if document.get(TAG) != kind:
        raise ctx.refuse(TAG, f"expected {kind!r}, found {document.get(TAG)!r}")
    _check_members(document, spec, ctx, "")
    return Wire(kind, version)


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
    ``Infinity`` or ``-Infinity`` literal parses to the float, for opaque native documents. Use it for a document that has no kind (a launch receipt, a prepared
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
    """Parse and validate one current document, including finite values in open fields."""
    document = parse(data, kind)
    check(document, kind, refusal=refusal)
    return document


def tag(document: Mapping, kind: str) -> dict:
    """Construct the current envelope for a document body."""
    if kind not in DOCUMENTS:
        raise ValueError(f"No document kind {kind!r}")
    body = {k: v for k, v in document.items() if k not in (TAG, VERSION)}
    document = {TAG: kind, VERSION: CURRENT, **body}
    check(document, kind)
    return document

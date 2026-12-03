"""Align a frozen protocol, a host binding and a prepared request through a declaration.

An adapter declaration (``protrelay.tools.declaration``) names where the effective model
and each executable setting enter ``prepare`` and where the prepared request and the native
receipt carry them. This module compares those places. It never starts a native process and
never changes what ``prepare`` or ``collect`` do.

* ``align`` returns diagnostics. Without a prepared request it predicts from the
  specification and the adapter defaults; with one it compares the values ``prepare``
  produced.
* ``check_aligned`` raises on the first error of ``align``.
* ``check_observation`` compares what a producer reported with the protocol.
* ``settings_report`` is a read-time view of requested, applied and observed values. Nothing
  here is stored inside a terminal result or a content digest.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from protrelay.contracts.roles import (
    ABSENT,
    UNSET,
    Declaration,
    Misplaced,
    ModelField,
    SettingField,
    carrier_parts,
)

from .protocol import _dtype, canonical_model, recorded_policy

ERROR, WARNING, INFO = "error", "warning", "info"
_MISSING = object()
_UNKNOWN = object()


@dataclass(frozen=True)
class Diagnostic:
    """One finding about a shard, a binding or a prepared request."""

    code: str
    severity: Literal["error", "warning", "info"]
    subject: str
    message: str


def _walk(tree: Any, path: str) -> Any:
    node = tree
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            return _MISSING
        node = node[part]
    return node


def read_carrier(inv, locator: str) -> Any:
    """Return the value a prepared invocation carries at ``locator``, or ``_MISSING``."""
    index, path, selector = carrier_parts(locator)
    if index is None:
        root = inv.settings
    else:
        try:
            root = json.loads(Path(inv.argv[index]).read_text())
        except (IndexError, OSError, ValueError):
            return _MISSING
    value = _walk(root, path)
    if selector is None or value is _MISSING:
        return value
    if not isinstance(value, list):
        return _MISSING
    if selector.startswith("--"):
        for position, item in enumerate(value[:-1]):
            if item == selector:
                return value[position + 1]
        return _MISSING
    for item in value:
        if isinstance(item, str) and item.startswith(selector):
            return item.removeprefix(selector)
    return _MISSING


def _canon(value, normalize):
    if normalize == "dtype" and value is not None:
        return _dtype(value)
    return value


def _same(left, right, normalize="", *, textual=False) -> bool:
    left, right = _canon(left, normalize), _canon(right, normalize)
    if textual:
        return str(left) == str(right)
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    return left == right


def _carried(inv, locators):
    """Read every locator; return the first present value and the disagreements."""
    present = []
    for locator in locators:
        value = read_carrier(inv, locator)
        if value is not _MISSING:
            present.append((locator, value, carrier_parts(locator)[2] is not None))
    return present


def _disagreement(present, normalize):
    if not present:
        return None
    anchor = present[0]
    for other in present[1:]:
        if not _same(anchor[1], other[1], normalize, textual=anchor[2] or other[2]):
            return anchor, other
    return None


def _spec_value(spec, paths):
    for path in paths:
        value = _walk(spec, path)
        if value is not _MISSING:
            return value
    return _MISSING


def _predicted(setting: SettingField, spec) -> Any:
    value = _spec_value(spec, setting.spec)
    if value is not _MISSING:
        return value
    return _UNKNOWN if setting.default is UNSET else setting.default


def _equivalent(field: ModelField, left, right) -> bool:
    return canonical_model(left, field.equivalents) == canonical_model(right, field.equivalents)


def requested_settings(protocol: dict, declaration: Declaration):
    """Return ``({name: (value, origin)}, diagnostics)`` for the settings a protocol states.

    A protocol states a setting under ``settings`` or, for ``dtype``, ``seed`` and every
    setting the adapter declares, at its top level. The origin is ``"settings"`` or
    ``"protocol"``. Two different values for one name are an error.
    """
    nested = protocol.get("settings", {})
    nested = nested if isinstance(nested, dict) else {}
    declared = {s.name: s for s in declaration.settings}
    found = {name: (value, "settings") for name, value in nested.items()}
    problems = []
    for name in ("dtype", "seed", *declared):
        if name not in protocol:
            continue
        normalize = declared[name].normalize if name in declared else ""
        if name in nested and not _same(nested[name], protocol[name], normalize):
            problems.append(
                Diagnostic(
                    "protocol_conflict",
                    ERROR,
                    name,
                    f"Protocol states {name} as {protocol[name]!r} and as {nested[name]!r} "
                    "under settings",
                )
            )
        found.setdefault(name, (protocol[name], "protocol"))
    return found, problems


def accepted(setting: SettingField, value) -> bool:
    """Whether the adapter takes ``value`` as a specification value: it is a listed value.

    The adapters check literal membership, so ``bf16-mixed`` is no ``bf16`` here. Any value is
    accepted when the setting lists none. The dtype normalizer is for comparing two values
    that mean one precision (a protocol value with a carried or observed one), never for
    deciding whether a specification value reaches ``prepare``.
    """
    return not setting.values or any(_same(value, v) for v in setting.values)


def _spelled(setting: SettingField, value):
    """The listed values that ``value`` equals up to the setting's normalizer."""
    if not setting.normalize:
        return []
    return [v for v in setting.values if _same(value, v, setting.normalize)]


def accepted_request(setting: SettingField, value) -> bool:
    """Whether a protocol or caller may request ``value`` for the setting.

    A listed value, or the canonical spelling (``bf16``, ``fp32``) of a listed one: an
    adapter that spells a precision otherwise (the BioEmu2 trainer precision ``32-true``)
    is asked for it as ``fp32``. Any other spelling of a listed value is no request the
    adapter takes.
    """
    if accepted(setting, value):
        return True
    return (
        bool(setting.normalize)
        and _canon(value, setting.normalize) == value
        and bool(_spelled(setting, value))
    )


def _refusal(setting: SettingField, name: str, value) -> str:
    text = f"The adapter accepts {name} in {list(setting.values)!r}, not {value!r}"
    spelled = _spelled(setting, value)
    return f"{text}; it spells {value!r} as {spelled[0]!r}" if spelled else text


def capability(declaration: Declaration, name: str, value, context: dict):
    """Return ``(result, reason)`` for a requested value of a declared setting.

    A value outside the declared ``values`` is ``unsupported``. ``context`` maps setting names
    to the values the request takes. The most specific rule whose conditions hold applies. A
    rule that depends on a setting the context does not know makes the result ``unverifiable``.
    This is the one answer that ``precision_facts``, preflight, the worker and
    ``settings_report`` give for a requested value.
    """
    setting = declaration.setting(name)
    if not accepted_request(setting, value):
        return "unsupported", _refusal(setting, name, value)
    best, unresolved = None, None
    for rule in declaration.capabilities:
        if rule.setting != name or not _same(rule.value, value, setting.normalize):
            continue
        holds = True
        for key, expected in rule.given:
            known = context.get(key, _UNKNOWN)
            if known is _UNKNOWN:
                unresolved = unresolved or key
                holds = False
            elif not _same(expected, known, declaration.setting(key).normalize):
                holds = False
        if holds and (best is None or len(rule.given) > len(best.given)):
            best = rule
    if best is not None:
        return best.result, best.reason
    if unresolved is not None:
        return "unverifiable", f"The result depends on {unresolved}, which the request leaves open"
    return "supported", ""


def misplaced_fields(declaration: Declaration) -> tuple[Misplaced, ...]:
    """The specification paths whose value the adapter ignores, with where it reads it.

    These are the declaration's own ``misplaced`` entries and, for each setting that names a
    ``spec`` path, the other usual spellings of that setting: the bare name at the top level
    and the name under ``settings``. A path that the adapter reads for another setting or for
    its model is never listed.
    """
    read = {path for field in (*declaration.settings, *declaration.model) for path in field.spec}
    declared = {entry.field for entry in declaration.misplaced}
    derived = []
    for setting in declaration.settings:
        for stated in (setting.name, f"settings.{setting.name}"):
            if setting.spec and stated not in read and stated not in declared:
                derived.append(Misplaced(stated, setting.spec[0]))
                declared.add(stated)
    return (*declaration.misplaced, *derived)


def _check_placement(declaration: Declaration, spec, requests):
    """One ``field_misplaced`` error for each known field the specification states in vain."""
    out = []
    names = {s.name: s for s in declaration.settings}
    for entry in misplaced_fields(declaration):
        stated = _walk(spec, entry.field)
        if stated is _MISSING:
            continue
        where = (
            f"; state it at {entry.expected!r}"
            if entry.expected
            else f"; no field of {declaration.adapter} takes it"
        )
        message = (
            f"Specification field {entry.field!r} is not read by {declaration.adapter} "
            f"where it stands{where}"
        )
        setting = names.get(entry.field.rsplit(".", 1)[-1])
        if setting is not None and setting.name in requests:
            wanted = requests[setting.name][0]
            if not _same(stated, wanted, setting.normalize):
                message += f" (it states {stated!r} and the protocol states {wanted!r})"
        if entry.reason:
            message += f": {entry.reason}"
        out.append(Diagnostic("field_misplaced", ERROR, entry.field, message))
    return out


def _label_name(field: ModelField, label: str):
    return field.fixed.format(label=label) if field.fixed is not None else None


def _check_protocol_model(protocol):
    """One ``protocol_model`` error when the protocol's ``model`` is no name or revision."""
    model = protocol.get("model")
    problems = []
    if model is not None and not isinstance(model, (str, dict)):
        problems.append(f"it is {type(model).__name__} {model!r}")
    elif isinstance(model, dict):
        problems += [
            f"model.{key} is {type(model[key]).__name__} {model[key]!r}"
            for key in ("name", "source_sha")
            if key in model and not isinstance(model[key], str)
        ]
    if not problems:
        return []
    return [
        Diagnostic(
            "protocol_model",
            ERROR,
            "model",
            "The protocol model must be a model name or a mapping with a string name and "
            f"source_sha: {'; '.join(problems)}",
        )
    ]


def _model_candidates(field: ModelField, protocol, binding):
    source = binding.get("source", {}) if binding else {}
    native = binding.get("native", {}) if binding else {}
    model = protocol.get("model")
    if field.kind == "name":
        stated = model if isinstance(model, str) else None
        if isinstance(model, dict) and isinstance(model.get("name"), str):
            stated = model["name"]
        return [
            ("protocol model", stated),
            ("binding source.model_name", source.get("model_name")),
            ("binding native.model_name", native.get("model_name")),
        ]
    stated = model.get("source_sha") if isinstance(model, dict) else None
    stated = stated if isinstance(stated, str) else None
    return [
        ("protocol source_revision", protocol.get("source_revision")),
        ("protocol model.source_sha", stated),
        ("binding source.revision", source.get("revision")),
        ("binding native.source_sha", native.get("source_sha")),
    ]


def _check_model(field: ModelField, label, spec, protocol, binding, inv):
    out = []
    kind = f"model {field.kind}"
    selected = _spec_value(spec, field.spec)
    if inv is not None:
        present = _carried(inv, field.applied)
        split = _disagreement(present, "")
        if split:
            (a, x, _), (b, y, _) = split
            out.append(
                Diagnostic(
                    "carrier_conflict",
                    ERROR,
                    kind,
                    f"The prepared request carries {kind} {x!r} at {a} and {y!r} at {b}",
                )
            )
        prepared = present[0][1] if present else None
    elif selected is not _MISSING:
        prepared = selected
    else:
        prepared = field.default if field.default is not None else _label_name(field, label)
    if (
        inv is not None
        and prepared is not None
        and selected is not _MISSING
        and not _equivalent(field, prepared, selected)
    ):
        out.append(
            Diagnostic(
                "model_rewritten",
                ERROR,
                kind,
                f"The specification selects {kind} {selected!r} but the prepared request "
                f"carries {prepared!r}",
            )
        )
    for origin, stated in _model_candidates(field, protocol, binding):
        if stated is None:
            continue
        if prepared is None:
            if inv is not None:
                out.append(
                    Diagnostic(
                        "model_not_applied",
                        ERROR if field.kind == "name" else WARNING,
                        kind,
                        f"{origin} names {stated!r} but the prepared request carries no {kind}",
                    )
                )
            continue
        if not _equivalent(field, prepared, stated):
            out.append(
                Diagnostic(
                    "model_conflict",
                    ERROR,
                    kind,
                    f"{origin} names {stated!r} but {'the prepared request carries' if inv is not None else 'the specification selects'} "
                    f"{prepared!r}",
                )
            )
    return out


def _check_setting(setting, declaration, requested, spec, inv, context):
    name = setting.name
    out = []
    present = _carried(inv, setting.applied) if inv is not None else []
    split = _disagreement(present, setting.normalize)
    if split:
        (a, x, _), (b, y, _) = split
        out.append(
            Diagnostic(
                "carrier_conflict",
                ERROR,
                name,
                f"The prepared request carries {name} {x!r} at {a} and {y!r} at {b}",
            )
        )
    selected = _spec_value(spec, setting.spec)
    if inv is not None and present and selected is not _MISSING:
        anchor = present[0]
        if not _same(selected, anchor[1], setting.normalize, textual=anchor[2]):
            out.append(
                Diagnostic(
                    "setting_rewritten",
                    ERROR,
                    name,
                    f"The specification selects {name} {selected!r} but the prepared request "
                    f"carries {anchor[1]!r} at {anchor[0]}",
                )
            )
    value = requested[0] if requested is not None else None
    protocol_bad = requested is not None and not accepted_request(setting, value)
    spelled = protocol_bad and bool(_spelled(setting, value))
    # A refused value that the protocol states the same way is reported once, as the
    # protocol's; a spelling the adapter maps stays an error of the specification.
    if (
        selected is not _MISSING
        and not accepted(setting, selected)
        and not (protocol_bad and not spelled and _same(selected, value))
    ):
        out.append(
            Diagnostic(
                "value_unsupported",
                ERROR,
                name,
                f"The specification selects {name} {selected!r} at {setting.spec[0]!r}; "
                f"the adapter accepts {name} in {list(setting.values)!r}",
            )
        )
    if requested is None:
        return out
    if protocol_bad:
        out.append(
            Diagnostic(
                "protocol_spelling" if spelled else "value_unsupported",
                ERROR,
                name,
                _refusal(setting, name, value),
            )
        )
    else:
        result, reason = capability(declaration, name, value, context)
        if result != "supported":
            out.append(
                Diagnostic(
                    f"capability_{result}",
                    ERROR if result == "unsupported" else WARNING,
                    name,
                    f"The adapter cannot {'apply' if result == 'unsupported' else 'prove'} "
                    f"{name}={value!r}: {reason}",
                )
            )
    if inv is not None:
        if not setting.applied:
            return out
        if not present:
            out.append(
                Diagnostic(
                    "setting_dropped",
                    ERROR,
                    name,
                    f"The protocol states {name}={value!r} but the prepared request carries "
                    f"none at {list(setting.applied)!r}",
                )
            )
        else:
            anchor = present[0]
            if not _same(value, anchor[1], setting.normalize, textual=anchor[2]):
                out.append(
                    Diagnostic(
                        "setting_conflict",
                        ERROR,
                        name,
                        f"The protocol states {name}={value!r} but the prepared request "
                        f"carries {anchor[1]!r} at {anchor[0]}",
                    )
                )
    else:
        predicted = _predicted(setting, spec)
        if predicted is _UNKNOWN:
            out.append(
                Diagnostic(
                    "setting_not_predictable",
                    INFO,
                    name,
                    f"The adapter default of {name} depends on other fields; the prepared "
                    "request decides",
                )
            )
        elif predicted is ABSENT:
            out.append(
                Diagnostic(
                    "setting_dropped",
                    ERROR,
                    name,
                    f"The protocol states {name}={value!r} but the specification leaves it "
                    "unset and prepare then applies nothing",
                )
            )
        elif not _same(value, predicted, setting.normalize):
            stated = _spec_value(spec, setting.spec) is not _MISSING
            how = f"selects {predicted!r} at {setting.spec[0]!r}" if stated else "defaults to"
            out.append(
                Diagnostic(
                    "setting_conflict",
                    ERROR,
                    name,
                    f"The protocol states {name}={value!r} but the specification {how}"
                    + ("" if stated else f" {predicted!r}"),
                )
            )
    return out


def _context(declaration, requests, spec, inv):
    context = {}
    for setting in declaration.settings:
        if setting.name in requests:
            context[setting.name] = requests[setting.name][0]
            continue
        present = _carried(inv, setting.applied) if inv is not None else []
        if present:
            context[setting.name] = present[0][1]
            continue
        predicted = _predicted(setting, spec)
        if predicted is not _UNKNOWN:
            context[setting.name] = predicted
    return context


def align(tool: str, spec: dict, protocol: dict, binding: dict | None = None, inv=None):
    """Compare a protocol and a binding with a specification or its prepared invocation.

    ``tool`` is the execution label. Without ``inv`` the comparison predicts the values
    ``prepare`` would apply from the specification and the adapter defaults. Returns a list of
    ``Diagnostic``.
    """
    from protrelay.tools import declaration as declared

    declaration = declared(tool)
    requests, out = requested_settings(protocol, declaration)
    out = list(out)
    out += _check_placement(declaration, spec, requests)
    out += _check_protocol_model(protocol)
    for field in declaration.model:
        out += _check_model(field, tool, spec, protocol, binding, inv)
    names = {s.name: s for s in declaration.settings}
    context = _context(declaration, requests, spec, inv)
    for name, (value, origin) in sorted(requests.items()):
        if name not in names:
            out.append(
                Diagnostic(
                    "setting_unsupported",
                    ERROR if origin == "settings" else WARNING,
                    name,
                    f"The adapter declares no setting {name}; the protocol value {value!r} is "
                    "not applied",
                )
            )
    for setting in declaration.settings:
        out += _check_setting(setting, declaration, requests.get(setting.name), spec, inv, context)
    return out


def check_aligned(tool, spec, protocol, binding, inv):
    """Raise ``ValueError`` when the prepared request contradicts the protocol or binding."""
    errors = [d for d in align(tool, spec, protocol, binding, inv) if d.severity == ERROR]
    if errors:
        more = f" (and {len(errors) - 1} more)" if len(errors) > 1 else ""
        raise ValueError(f"Prepared {tool} request is not aligned: {errors[0].message}{more}")


def _observe(field, result, run):
    """Return ``(state, value, reason)`` for one observed field."""
    if field.source == "resident":
        if run is None:
            return "unavailable", None, "not_run"
        provenance = run.provenance
        if provenance.get("recovered_after_interruption"):
            return "unavailable", None, "recovered_after_interruption"
        record = provenance.get("resident")
        if not isinstance(record, dict):
            return "unavailable", None, "no_native_record"
        value = _walk(record, field.path)
    else:
        if result is None:
            return "unavailable", None, "not_run"
        value = _walk(result.metadata, field.path)
    if value is _MISSING or value is None:
        return "unavailable", None, "not_reported"
    return "reported", value, ""


def _compare(setting, requested, observed):
    if _canon(observed, setting.normalize) == "mixed":
        return "indeterminate"
    return "consistent" if _same(requested, observed, setting.normalize) else "conflict"


def check_observation(tool: str, result, run, protocol: dict) -> None:
    """Raise ``ValueError`` when a producer reports a value that contradicts the protocol."""
    from protrelay.tools import declaration as declared

    declaration = declared(tool)
    requests, _ = requested_settings(protocol, declaration)
    for field in declaration.observed:
        if field.setting not in requests:
            continue
        state, value, _ = _observe(field, result, run)
        if state != "reported":
            continue
        wanted = requests[field.setting][0]
        if _compare(declaration.setting(field.setting), wanted, value) == "conflict":
            raise ValueError(
                f"Observed {field.setting} {value!r} at {field.source}:{field.path} differs "
                f"from protocol {wanted!r}"
            )


def _model_row(declaration: Declaration, protocol: dict, inv):
    """The ``model`` section of a settings report, or None when the protocol names no model."""
    field = next((f for f in declaration.model if f.kind == "name"), None)
    stated = protocol.get("model")
    name = stated.get("name") if isinstance(stated, dict) else stated
    if field is None or not isinstance(name, str):
        return None
    row = {"requested": name, "canonical": canonical_model(name, field.equivalents)}
    present = _carried(inv, field.applied) if inv is not None else []
    if inv is None:
        row["applied"] = {"state": "unavailable"}
    elif not present:
        row["applied"] = {"state": "dropped"}
    else:
        locator, carried, _ = present[0]
        row["applied"] = {
            "state": "applied" if _equivalent(field, name, carried) else "conflict",
            "value": carried,
            "carrier": locator,
        }
    return row


def settings_report(tool: str, protocol: dict, inv=None, result=None, run=None) -> dict:
    """Describe each protocol setting as requested, applied and observed.

    This is a read-time view of data that already exists; nothing in it is stored. For every
    requested setting:

    * ``applied.state`` is ``applied``, ``conflict``, ``dropped``, ``unsupported`` or
      ``unavailable`` (no prepared request was supplied).
    * ``observed.state`` is ``consistent``, ``conflict``, ``indeterminate`` (a value the
      protocol cannot be compared with, such as ``mixed``) or ``unavailable`` with a
      ``reason``: ``unsupported_setting``, ``producer_cannot_observe``, ``no_native_record``
      (a run without a resident record), ``recovered_after_interruption`` (a partial return),
      ``not_reported`` or ``not_run``.
    * ``capability`` is the adapter's ``supported``, ``unsupported`` or ``unverifiable``
      result for the requested value.

    When the protocol names a model, ``model`` gives the requested name, its ``canonical``
    spelling and whether the prepared request carries that model (``applied``,
    ``conflict``, ``dropped`` or ``unavailable``).

    ``policy`` is the source policy a validated worker recorded in the result's execution
    provenance (``recorded_policy``).
    """
    from protrelay.tools import declaration as declared

    declaration = declared(tool)
    requests, _ = requested_settings(protocol, declaration)
    names = {s.name: s for s in declaration.settings}
    context = _context(declaration, requests, {}, inv)
    rows = {}
    for name, (value, origin) in sorted(requests.items()):
        row = {"requested": value, "requested_by": origin}
        setting = names.get(name)
        if setting is None:
            row["capability"] = {
                "result": "unsupported",
                "reason": "The adapter declares no such setting",
            }
            row["applied"] = {"state": "unsupported"}
            row["observed"] = {"state": "unavailable", "reason": "unsupported_setting"}
            rows[name] = row
            continue
        verdict, reason = capability(declaration, name, value, context)
        row["capability"] = {"result": verdict, "reason": reason}
        if inv is None:
            row["applied"] = {"state": "unavailable"}
        else:
            present = _carried(inv, setting.applied)
            if not present:
                row["applied"] = {"state": "dropped"}
            else:
                locator, carried, textual = present[0]
                same = _same(value, carried, setting.normalize, textual=textual)
                row["applied"] = {
                    "state": "applied" if same else "conflict",
                    "value": carried,
                    "carrier": locator,
                }
        fields = [f for f in declaration.observed if f.setting == name]
        if not fields:
            row["observed"] = {"state": "unavailable", "reason": "producer_cannot_observe"}
        else:
            first = None
            for field in fields:
                state, observed, why = _observe(field, result, run)
                found = {"state": state, "reason": why, "field": f"{field.source}:{field.path}"}
                if state == "reported":
                    found = {
                        "state": _compare(setting, value, observed),
                        "value": observed,
                        "field": found["field"],
                    }
                    first = found
                    break
                first = first or {k: v for k, v in found.items() if v != ""}
            row["observed"] = first
        rows[name] = row
    report = {"tool": tool, "settings": rows, "policy": recorded_policy(result)}
    model = _model_row(declaration, protocol, inv)
    if model is not None:
        report["model"] = model
    return report

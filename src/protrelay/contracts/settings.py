"""Compare declared settings and evaluate adapter capabilities across runtime and execution."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .roles import Declaration, SettingField


def normalize_dtype(v):
    """Return the canonical protocol spelling of a precision."""
    text = str(v).lower().removeprefix("torch.")
    return {
        "float32": "fp32",
        "32": "fp32",
        "32-true": "fp32",
        "bfloat16": "bf16",
        "bf16-mixed": "bf16",
        "bf16-true": "bf16",
    }.get(text, text)


def normalized_value(value, normalize):
    if normalize == "dtype" and value is not None:
        return normalize_dtype(value)
    return value


def same_value(left, right, normalize="", *, textual=False) -> bool:
    left, right = normalized_value(left, normalize), normalized_value(right, normalize)
    if textual:
        return str(left) == str(right)
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    return left == right


def accepted(setting: SettingField, value) -> bool:
    """Whether the adapter takes ``value`` as a specification value: it is a listed value.

    The adapters check literal membership, so ``bf16-mixed`` is no ``bf16`` here. Any value is
    accepted when the setting lists none. The dtype normalizer is for comparing two values
    that mean one precision (a protocol value with a carried or observed one), never for
    deciding whether a specification value reaches ``prepare``.
    """
    return not setting.values or any(same_value(value, v) for v in setting.values)


def equivalent_spellings(setting: SettingField, value):
    """The listed values that ``value`` equals up to the setting's normalizer."""
    if not setting.normalize:
        return []
    return [v for v in setting.values if same_value(value, v, setting.normalize)]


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
        and normalized_value(value, setting.normalize) == value
        and bool(equivalent_spellings(setting, value))
    )


def refusal(setting: SettingField, name: str, value) -> str:
    text = f"The adapter accepts {name} in {list(setting.values)!r}, not {value!r}"
    spelled = equivalent_spellings(setting, value)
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
        return "unsupported", refusal(setting, name, value)
    best, unresolved = None, None
    for rule in declaration.capabilities:
        if rule.setting != name or not same_value(rule.value, value, setting.normalize):
            continue
        holds = True
        for key, expected in rule.given:
            known = context.get(key)
            if key not in context:
                unresolved = unresolved or key
                holds = False
            elif not same_value(expected, known, declaration.setting(key).normalize):
                holds = False
        if holds and (best is None or len(rule.given) > len(best.given)):
            best = rule
    if best is not None:
        return best.result, best.reason
    if unresolved is not None:
        return "unverifiable", f"The result depends on {unresolved}, which the request leaves open"
    return "supported", ""

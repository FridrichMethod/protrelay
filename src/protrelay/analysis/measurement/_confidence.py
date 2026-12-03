"""Measurement records of the scalars of a confidence result."""

from __future__ import annotations

import copy
from collections.abc import Mapping

from protrelay.contracts import Measurement, identity

from ._common import make

_REQUIRED = (
    "evaluator",
    "confidence_source",
    "binder_role",
    "target_role",
    "raw_plddt_units",
    "plddt_units",
    "pae_units",
    "ipsae_formula",
    "ipsae_pae_cutoff_A",
    "ipsae_comparison",
    "ipsae_frame_policy",
    "binder_low_confidence_threshold",
    "binder_interface_residue_count",
    "binder_token_indices",
    "target_token_indices",
    "availability",
)
_DIGEST = "confidence_group_digest="
_ADDRESSING = ("role", "instance")
_SOURCE = (
    "producer",
    "variant",
    "model",
    "model_basis",
    "revision",
    "revision_basis",
    "draw",
    "native_rank",
)


def _slots() -> list[tuple[str, str, str]]:
    """Name, unit and kind of every scalar of the result, in report order."""
    rows = [
        ("ipsae_forward", "dimensionless", "ipsae"),
        ("ipsae_reverse", "dimensionless", "ipsae"),
    ]
    rows += [("ipsae_min", "dimensionless", "min")]
    rows += [(f"ipsae_n0_{d}", "count", "n0") for d in ("forward", "reverse")]
    for direction in ("forward", "reverse"):
        rows += [
            (f"pair_pae_{direction}_A", "angstrom", "pae"),
            (f"pair_pae_{direction}_p50_A", "angstrom", "pae"),
            (f"pair_pae_{direction}_p95_A", "angstrom", "pae"),
            (f"pair_pae_{direction}_coverage", "fraction", "coverage"),
        ]
    rows += [
        ("binder_plddt", "plddt_0_100", "plddt"),
        ("target_plddt", "plddt_0_100", "plddt"),
        ("binder_interface_plddt", "plddt_0_100", "interface"),
        ("binder_interface_residue_count", "count", "count"),
        ("binder_low_confidence_fraction", "fraction", "low"),
    ]
    return rows


SLOTS = _slots()


def _direction(name: str) -> str:
    return "reverse" if "reverse" in name else "forward"


def _check(result: Mapping) -> Mapping:
    if not isinstance(result, Mapping) or "confidence_source" not in result:
        raise ValueError(
            "Only the result of confidence_metrics_from_reading is projected: a bare array "
            "entry does not carry the pLDDT scale of its reading, so 0.9 could pass for 90"
        )
    missing = [key for key in _REQUIRED + tuple(n for n, _, _ in SLOTS) if key not in result]
    if missing:
        raise ValueError(f"Confidence result lacks {missing}")
    source = result["confidence_source"]
    scale = source["plddt_scale"]
    if result["raw_plddt_units"] != scale:
        raise ValueError(
            f"pLDDT scale {result['raw_plddt_units']!r} of the result differs from the "
            f"scale {scale!r} of its reading"
        )
    if result["plddt_units"] != (None if scale == "unknown" else "0-100"):
        raise ValueError("A pLDDT measurement is reported on the 0-100 scale or not at all")
    return source


def _gap(kind: str, result: Mapping) -> tuple[str, str]:
    """State and reason of a scalar that has no value."""
    state = result["availability"]
    if kind in ("ipsae", "n0", "pae", "coverage", "min"):
        if state["pae"] == "unavailable":
            return "unavailable", "pae_unavailable"
        source = result["confidence_source"]
        if result["ipsae_frame_policy"] == "valid_rows" and source.get("frame_availability") in (
            "absent",
            "unavailable",
        ):
            return "unavailable", "frame_mask_unavailable"
        if (
            kind == "min"
            and None in (result["ipsae_forward"], result["ipsae_reverse"])
            and (result["ipsae_forward"] is not None or result["ipsae_reverse"] is not None)
        ):
            return "unavailable", "one_direction_unavailable"
        return "unavailable", "no_eligible_frame_rows"
    if kind == "count":
        return "not_applicable", "no_interface_selection"
    if state["plddt"] == "unknown_scale":
        return "unavailable", "plddt_unknown_scale"
    if state["plddt"] != "available":
        return "unavailable", "plddt_unavailable"
    if kind == "interface" and result["binder_interface_residue_count"] is None:
        return "not_applicable", "no_interface_selection"
    if kind == "interface":
        return "not_applicable", "empty_interface_selection"
    return "unavailable", "plddt_unavailable"


def _label_instances(label: str, instances: Mapping, addressing: str) -> list[str]:
    """Instance IDs behind a token label: its holders by role, or itself by instance."""
    if addressing == "instance":
        found = [label] if label in instances else []
    else:
        found = sorted(i for i, role in instances.items() if role == label)
    if not found:
        raise ValueError(f"Label {label!r} names no instance of the instance map of the reading")
    return found


def _side(label: str, instances: Mapping, addressing: str, indices) -> dict:
    return {
        "label": label,
        "instances": _label_instances(label, instances, addressing),
        "token_count": len(indices),
        "token_indices_sha256": identity([int(i) for i in indices]),
    }


def _selection(result: Mapping, source: Mapping) -> dict:
    """The instance map and the token axes of the binder and the target side of a result."""
    instances, addressing = source.get("instances"), source.get("addressing")
    if not isinstance(instances, Mapping) or not instances or addressing not in _ADDRESSING:
        raise ValueError(
            "The confidence result carries no instance map and addressing of its reading; "
            "project the result of confidence_metrics_from_reading"
        )
    if (addressing == "role") != (len(set(instances.values())) == len(instances)):
        raise ValueError("The addressing of the confidence result contradicts its instance map")
    instances = {str(key): instances[key] for key in sorted(instances)}
    return {
        "addressing": addressing,
        "instances": instances,
        "binder": _side(
            result["binder_role"], instances, addressing, result["binder_token_indices"]
        ),
        "target": _side(
            result["target_role"], instances, addressing, result["target_token_indices"]
        ),
    }


def project_confidence(result: Mapping) -> tuple[Measurement, ...]:
    """Measurement records of the scalars of ``confidence_metrics_from_reading``.

    There is one record for each of the 18 scalar keys of the result, whatever its state, so
    nothing leaves the denominator: an absent value is an ``unavailable`` or
    ``not_applicable`` record with a reason. The names are the keys of the result and every
    value is the value of the result. Arrays (token indices) and the pair scope stay in the
    result. The pLDDT scale comes from the reading that the result echoes under
    ``confidence_source``; a result without it, and a result whose scale or unit disagrees with
    its reading, is refused. Every record names the selection it was computed on under
    ``parameters["selection"]``: the instance map of the reading with its addressing, and for
    the binder and the target side the label, the instance IDs behind it and the count and
    digest of its token axis. A directed record adds ``row_instances`` and ``column_instances``
    and a record of the interface adds ``interface_instance``, so records of the same native
    files with a different binder instance differ. A result whose reading lost its instance
    map is refused. ``result`` is not changed.
    """
    source = _check(result)
    digest = source.get("group_digest")
    inputs = () if digest is None else (f"{_DIGEST}{digest}",)
    roles = (result["binder_role"], result["target_role"])
    selection = _selection(result, source)
    base = {
        "binder_role": roles[0],
        "target_role": roles[1],
        **{key: source.get(key) for key in _SOURCE},
        "content_verification": source.get("content_verification"),
        "selection": selection,
    }
    pae = {**base, "pae_unit": result["pae_units"], "frame_policy": result["ipsae_frame_policy"]}
    cutoff = {
        "pae_cutoff_A": result["ipsae_pae_cutoff_A"],
        "comparison": result["ipsae_comparison"],
    }
    plddt = {
        **base,
        "plddt_definition": source.get("plddt_definition"),
        "plddt_scale_declared": source["plddt_scale"],
        "plddt_scale_reported": result["plddt_units"],
    }
    formula = {"formula": result["ipsae_formula"]}
    interface = (result.get("parameters") or {}).get("interface_residues")
    scoped = _interface_scope(selection, interface)
    parameters = {
        "ipsae": lambda n: {**pae, **_scope(n, roles, selection), **cutoff, **formula},
        "n0": lambda n: {**pae, **_scope(n, roles, selection), **cutoff, **formula},
        "min": lambda n: {**pae, "direction": "min", **cutoff, **formula},
        "pae": lambda n: {**pae, **_scope(n, roles, selection)},
        "coverage": lambda n: {**pae, **_scope(n, roles, selection), **cutoff},
        "plddt": lambda n: plddt,
        "interface": lambda n: {**plddt, "interface_residues": interface, **scoped},
        "count": lambda n: {**base, "interface_residues": interface, **scoped},
        "low": lambda n: {
            **plddt,
            "low_confidence_threshold": result["binder_low_confidence_threshold"],
        },
    }
    rows = []
    for name, units, kind in SLOTS:
        value = result[name]
        state, reason = (None, "") if value is not None else _gap(kind, result)
        rows.append(
            make(
                name,
                value,
                units,
                result["evaluator"],
                copy.deepcopy(parameters[kind](name)),
                inputs,
                state=state,
                reason=reason,
            )
        )
    return tuple(rows)


def _scope(name: str, roles: tuple[str, str], selection: Mapping) -> dict:
    direction = _direction(name)
    first, second = roles if direction == "forward" else roles[::-1]
    sides = ("binder", "target") if direction == "forward" else ("target", "binder")
    return {
        "direction": direction,
        "row_role": first,
        "column_role": second,
        "row_instances": list(selection[sides[0]]["instances"]),
        "column_instances": list(selection[sides[1]]["instances"]),
    }


def _interface_scope(selection: Mapping, interface) -> dict:
    """The one instance that a residue selection of the interface refers to."""
    if interface is None:
        return {}
    holders = selection["binder"]["instances"]
    if len(holders) != 1:
        raise ValueError("An interface residue selection requires a single binder instance")
    return {"interface_instance": holders[0]}


def _malformed(record: Measurement, reason: str):
    raise ValueError(f"Measurement {record.name!r} has a malformed instance selection: {reason}")


def _is_text_list(value) -> bool:
    return isinstance(value, (list, tuple)) and all(isinstance(item, str) for item in value)


def _recorded_selection(record: Measurement) -> Mapping:
    """The persisted ``selection`` of a record, checked for the shape ``project_confidence`` writes."""
    parameters = record.parameters
    selection = parameters.get("selection")
    if selection is None:
        raise ValueError(f"Measurement {record.name!r} has no instance selection")
    if not isinstance(selection, Mapping):
        _malformed(record, "the selection is not a mapping")
    instances = selection.get("instances")
    if (
        not isinstance(instances, Mapping)
        or not instances
        or not all(isinstance(k, str) and isinstance(v, str) for k, v in instances.items())
    ):
        _malformed(record, "instances is not a nonempty mapping of instance ID to role")
    for side in ("binder", "target"):
        entry = selection.get(side)
        if not isinstance(entry, Mapping):
            _malformed(record, f"{side} is not a mapping")
        if not _is_text_list(entry.get("instances")):
            _malformed(record, f"{side}.instances is not a list of instance IDs")
        count = entry.get("token_count")
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            _malformed(record, f"{side}.token_count is not a nonnegative integer")
        if not isinstance(entry.get("token_indices_sha256"), str):
            _malformed(record, f"{side}.token_indices_sha256 is not a digest string")
    if "row_instances" in parameters or "column_instances" in parameters:
        if not all(_is_text_list(parameters.get(k)) for k in ("row_instances", "column_instances")):
            _malformed(record, "row_instances and column_instances are not both lists")
        if parameters.get("direction") not in ("forward", "reverse"):
            _malformed(record, "a directed record has no direction forward or reverse")
    return selection


def _recorded_digest(record: Measurement) -> str:
    digests = {i[len(_DIGEST) :] for i in record.inputs if i.startswith(_DIGEST)} - {""}
    if len(digests) != 1:
        raise ValueError(
            f"Measurement {record.name!r} carries "
            + ("no" if not digests else "several")
            + f" {_DIGEST.rstrip('=')} input, so the reading it was computed on cannot be verified"
        )
    return digests.pop()


def restore_selection(record: Measurement, reading) -> dict[str, list[int]]:
    """Token axes that a confidence ``record`` was computed on, rebuilt from its ``reading``.

    ``reading`` is the ``ConfidenceReading`` of the native group the record names. The result
    holds the token indices of the ``binder`` and the ``target`` side in native token order and,
    for a directed record, the ``rows`` that supply the frames and the ``columns`` that supply
    the partners. A record without a selection (one written before the selection was
    recorded), a selection that is not in the shape ``project_confidence`` writes, a record
    without a ``confidence_group_digest`` input (the group of the reading cannot be verified),
    a reading whose group digest or instance map differs from the record, an instance without
    tokens and a token axis whose count or digest differs from the record are refused with
    ``ValueError``.
    """
    parameters = record.parameters
    selection = _recorded_selection(record)
    if reading.group_digest != _recorded_digest(record):
        raise ValueError("The group digest of the reading differs from the digest of the record")
    declared = dict(reading.instances)
    if declared and declared != dict(selection["instances"]):
        raise ValueError(
            "The instance map of the reading differs from the instance map of the record"
        )
    tokens = list(reading.native.tokens)
    present = {t.get("chain") for t in tokens}

    def axis(instances) -> list[int]:
        absent = sorted(set(instances) - present)
        if absent:
            raise ValueError(f"Instance {absent[0]!r} of the record has no tokens in the reading")
        return [
            i
            for i, t in enumerate(tokens)
            if t.get("polymer") == "protein" and t.get("chain") in set(instances)
        ]

    restored = {}
    for side in ("binder", "target"):
        recorded_side = selection[side]
        indices = axis(recorded_side["instances"])
        if (
            len(indices) != recorded_side["token_count"]
            or identity(indices) != recorded_side["token_indices_sha256"]
        ):
            raise ValueError(f"The token axis of the {side} differs from the record")
        restored[side] = indices
    if "row_instances" in parameters or "column_instances" in parameters:
        first, second = (
            ("binder", "target") if parameters["direction"] == "forward" else ("target", "binder")
        )
        if (list(parameters["row_instances"]), list(parameters["column_instances"])) != (
            list(selection[first]["instances"]),
            list(selection[second]["instances"]),
        ):
            raise ValueError("The rows and columns of the record differ from its selection")
        restored["rows"] = restored[first]
        restored["columns"] = restored[second]
    return restored

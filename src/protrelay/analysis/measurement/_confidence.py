"""Measurement records of the scalars of a confidence result."""

from __future__ import annotations

from collections.abc import Mapping

from protrelay.contracts import Measurement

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
    "availability",
)
_SOURCE = ("producer", "variant", "model", "revision", "draw", "native_rank")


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


def project_confidence(result: Mapping) -> tuple[Measurement, ...]:
    """Measurement records of the scalars of ``confidence_metrics_from_reading``.

    There is one record for each of the 18 scalar keys of the result, whatever its state, so
    nothing leaves the denominator: an absent value is an ``unavailable`` or
    ``not_applicable`` record with a reason. The names are the keys of the result and every
    value is the value of the result. Arrays (token indices), the pair scope and the instance
    map stay in the result. The pLDDT scale comes from the reading that the result echoes under
    ``confidence_source``; a result without it, and a result whose scale or unit disagrees with
    its reading, is refused. ``result`` is not changed.
    """
    source = _check(result)
    digest = source.get("group_digest")
    inputs = () if digest is None else (f"confidence_group_digest={digest}",)
    roles = (result["binder_role"], result["target_role"])
    base = {
        "binder_role": roles[0],
        "target_role": roles[1],
        **{key: source.get(key) for key in _SOURCE},
        "content_verification": source.get("content_verification"),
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
    parameters = {
        "ipsae": lambda n: {**pae, **_scope(n, roles), **cutoff, **formula},
        "n0": lambda n: {**pae, **_scope(n, roles), **cutoff, **formula},
        "min": lambda n: {**pae, "direction": "min", **cutoff, **formula},
        "pae": lambda n: {**pae, **_scope(n, roles)},
        "coverage": lambda n: {**pae, **_scope(n, roles), **cutoff},
        "plddt": lambda n: plddt,
        "interface": lambda n: {**plddt, "interface_residues": interface},
        "count": lambda n: {**base, "interface_residues": interface},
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
                parameters[kind](name),
                inputs,
                state=state,
                reason=reason,
            )
        )
    return tuple(rows)


def _scope(name: str, roles: tuple[str, str]) -> dict:
    direction = _direction(name)
    first, second = roles if direction == "forward" else roles[::-1]
    return {"direction": direction, "row_role": first, "column_role": second}

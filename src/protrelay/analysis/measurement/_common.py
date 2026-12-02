"""Shared construction of Measurement records."""

from __future__ import annotations

from collections.abc import Mapping

from protrelay.contracts import Measurement

#: Closed ranges of the units that have one.
RANGES = {
    "dimensionless": None,
    "fraction": (0.0, 1.0),
    "plddt_0_100": (0.0, 100.0),
    "angstrom": (0.0, None),
    "count": (0, None),
}


def make(
    name: str,
    value,
    units: str,
    evaluator: str,
    parameters: Mapping,
    inputs: tuple[str, ...],
    *,
    state: str | None = None,
    reason: str = "",
    bounds: tuple | None = None,
) -> Measurement:
    """One record. A value outside the closed range of its unit is an error, not a record."""
    bounds = bounds or RANGES.get(units)
    if isinstance(value, (int, float)) and not isinstance(value, bool) and bounds is not None:
        low, high = bounds
        if (low is not None and value < low) or (high is not None and value > high):
            raise ValueError(f"{name} = {value!r} is outside the range of {units}")
    if state is None:
        state = "measured" if value is not None else "unavailable"
    return Measurement(
        name,
        value,
        units,
        evaluator,
        dict(parameters),
        tuple(inputs),
        availability=state,
        reason=reason if state != "measured" else "",
    )


def input_identities(identities: Mapping[str, str]) -> tuple[str, ...]:
    """Name=digest strings in name order; every identity must be a nonempty string."""
    if not isinstance(identities, Mapping):
        raise TypeError("Input identities are a mapping of input name to digest")
    rows = []
    for name, digest in sorted(identities.items()):
        if not isinstance(name, str) or not name or not isinstance(digest, str) or not digest:
            raise ValueError("Every measurement input needs a name and a digest")
        rows.append(f"{name}={digest}")
    return tuple(rows)

"""The sidecar document of Measurement records."""

from __future__ import annotations

import copy
from collections.abc import Iterable, Mapping
from pathlib import Path

from protrelay.contracts import Measurement, wire

KIND = "measurement_set"


def measurement_document(
    measurements: Iterable[Measurement], *, source: Mapping | None = None
) -> dict:
    """The explicit ``measurement_set`` document of ``measurements``, for a sidecar file.

    The document is new, so it is always written with its ``kind``. ``source`` is an optional
    JSON mapping that says where the records come from. Serialize it with
    ``json.dumps(document, sort_keys=True, allow_nan=False)``; the records are not written into
    any document that already exists.
    """
    rows = []
    for row in measurements:
        if not isinstance(row, Measurement):
            raise TypeError("A measurement document holds Measurement records")
        rows.append(
            {
                "name": row.name,
                "value": row.value,
                "units": row.units,
                "evaluator": row.evaluator,
                "parameters": copy.deepcopy(row.parameters),
                "inputs": list(row.inputs),
                "availability": row.availability,
                "reason": row.reason,
            }
        )
    document = {"measurements": rows}
    if source is not None:
        document["source"] = copy.deepcopy(dict(source))
    return wire.tag(document, KIND)


def read_measurement_document(source: Path | Mapping | str | bytes) -> list[Measurement]:
    """Read a ``measurement_set`` from a file, JSON text or a parsed document.

    The document must carry its ``kind``; a record whose state contradicts its value is
    refused. A kind, version, member or type mismatch is a ``WireError``.
    """
    if isinstance(source, Mapping):
        document = dict(source)
        info = wire.check(document, KIND)
    else:
        data = Path(source).read_bytes() if isinstance(source, Path) else source
        document = wire.loads(data, KIND)
        info = wire.check(document, KIND)
    if not info.tagged:
        raise wire.WireError(KIND, info.version, "kind", "a measurement set is explicit")
    return [
        Measurement(
            row["name"],
            row["value"],
            row["units"],
            row["evaluator"],
            copy.deepcopy(row["parameters"]),
            tuple(row["inputs"]),
            availability=row["availability"],
            reason=row["reason"],
        )
        for row in document["measurements"]
    ]

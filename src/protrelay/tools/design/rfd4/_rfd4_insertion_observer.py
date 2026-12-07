"""Observe the native insertion matcher during one ordinary RFD4 generation.

The shard observer loads this file in the pinned RFD4 model environment and calls
``install`` with the event list of its receipt.
"""

from __future__ import annotations

import math
from typing import Any


def _capture(array: Any, mapping: dict[int, int]) -> list[dict]:
    from atomworks.ml.conditions import C_IDX
    from atomworks.ml.utils.token import get_token_starts
    from rfproteina.utils.standard_annotations import SA_SRC

    starts = list(map(int, get_token_starts(array)))
    sources = SA_SRC.annotation(array)
    indexed = C_IDX.mask(array, default="generate")
    rows = []
    for start, stop in zip(starts, [*starts[1:], len(array)], strict=True):
        token_id = int(array.token_id[start])
        row = {
            "id": token_id,
            "indexed": bool(indexed[start]),
            "source": str(sources[start]),
            "chain": str(array.chain_id[start]),
            "residue": str(array.res_id[start]),
            "insertion_code": str(array.ins_code[start]).strip(),
            "residue_name": str(array.res_name[start]),
        }
        atoms = {}
        for i in range(start, stop):
            name = str(array.atom_name[i])
            if token_id in mapping.values() or name == "CA":
                if name in atoms:
                    raise ValueError(f"Duplicate matcher atom {token_id}/{name}")
                xyz = [float(v) for v in array.coord[i]]
                atoms[name] = xyz if all(math.isfinite(v) for v in xyz) else None
        rows.append({**row, "coordinates": atoms})
    return rows


def install(events: list[dict]) -> None:
    """Wrap the exact callable imported by the pinned native structure exporter."""
    from rfproteina.utils import structure_export

    original = structure_export.build_predicted_insertion_mapping

    def observed(logits: Any, array: Any) -> dict[int, int]:
        mapping: dict[int, int] = {}
        event: dict[str, Any] = {
            "logits_shape": list(logits.shape) if logits is not None else None
        }
        try:
            mapping = original(logits, array)
            event["matcher"] = "returned" if mapping else "empty"
            return mapping
        except Exception as exc:
            event.update(matcher="raised", diagnostic=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            try:
                event["assignments"] = [[int(k), int(v)] for k, v in mapping.items()]
                event["tokens"] = _capture(array, mapping)
                if event.get("matcher") == "empty":
                    event["diagnostic"] = (
                        f"Native matcher returned zero pairs for {len(event['tokens'])} "
                        f"tokens and logits shape {event['logits_shape']}"
                    )
            except Exception as exc:
                event["observer_error"] = f"{type(exc).__name__}: {exc}"
            events.append(event)

    structure_export.build_predicted_insertion_mapping = observed

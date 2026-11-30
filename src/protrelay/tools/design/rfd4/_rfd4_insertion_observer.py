"""Observe the native insertion matcher during one ordinary RFD4 generation.

Run this file in the pinned RFD4 model environment. Its first argument is the
observation JSON path. Remaining arguments go directly to rfd4-generate.
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import time
from functools import wraps
from pathlib import Path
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


def _measure_native_batch(clocks: list[dict], process_start: float) -> None:
    """Time the compute and output of each native validation batch after model setup."""
    import torch
    from rfproteina.proteina import Proteina

    original = Proteina.validation_step

    @wraps(original)
    def measured(model: Any, *args: Any, **kwargs: Any) -> Any:
        torch.cuda.synchronize()
        start = time.monotonic()
        event = {
            "process_start_to_batch_seconds": start - process_start,
            "precision": str(model.trainer.precision),
            "start_unix": time.time(),
        }
        clocks.append(event)
        try:
            return original(model, *args, **kwargs)
        finally:
            torch.cuda.synchronize()
            event.update(
                elapsed_seconds=time.monotonic() - start,
                end_unix=time.time(),
                max_cuda_memory_allocated_bytes=torch.cuda.max_memory_allocated(),
                max_cuda_memory_reserved_bytes=torch.cuda.max_memory_reserved(),
            )

    Proteina.validation_step = measured


def main() -> None:
    """Call the original RFD4 CLI and persist every traversed matcher invocation."""
    process_start = time.monotonic()
    from script_utils.entrypoints import generate

    sidecar = Path(sys.argv.pop(1)).resolve()
    if sidecar.exists():
        raise FileExistsError(sidecar)
    events: list[dict] = []
    clocks: list[dict] = []
    if sys.argv[1:2] == ["--plain"]:
        sys.argv.pop(1)
    else:
        install(events)
    _measure_native_batch(clocks, process_start)
    try:
        # The Sherlock console shim runs in private job scratch. Keep the
        # instrumented native CLI isolated from the read-only vendor checkout.
        previous = Path.cwd()
        with tempfile.TemporaryDirectory(prefix="rfd4-observed-") as workspace:
            os.chdir(workspace)
            try:
                generate()
            finally:
                os.chdir(previous)
    finally:
        value = {
            "schema": "rfd4-insertion-head-v1",
            "events": events,
            "native_batches": clocks,
            "process_elapsed_seconds": time.monotonic() - process_start,
        }
        temporary = sidecar.with_suffix(".partial")
        with temporary.open("x", encoding="ascii") as handle:
            json.dump(value, handle, allow_nan=False, separators=(",", ":"))
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(sidecar)


if __name__ == "__main__":
    main()

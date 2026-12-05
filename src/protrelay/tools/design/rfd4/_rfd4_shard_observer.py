"""Observe native RFD4 checkpoint loads, batch padding and per-example insertions."""

from __future__ import annotations

import hashlib
import json
import random
import os
import runpy
import sys
import tempfile
import time
from functools import wraps
from importlib import import_module
from pathlib import Path


def checkpoint(output, receipt):
    """Durably replace the last complete receipt, including during native execution."""
    temporary = output.with_suffix(".partial")
    with temporary.open("w", encoding="ascii") as stream:
        json.dump(receipt, stream, allow_nan=False, separators=(",", ":"))
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(output)
    directory = os.open(output.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def complete_example(config, receipt, output, inspect, example_id, path):
    """Admit only a finished native writer and its bound model-side inspection."""
    example = example_id.removesuffix("_job0")
    member = next((m for m in config["members"] if m["example"] == example), None)
    if member is None or example in receipt["completed"]:
        raise ValueError(f"Unexpected completed native example: {example_id}")
    path = Path(path)
    if (
        path.name != example_id + "_generated.cif"
        or path.parent.name != example_id
        or path.is_symlink()
        or not path.resolve().is_relative_to(Path(config["directory"]) / "native")
    ):
        raise ValueError("Native writer returned a different member path")
    encode = runpy.run_path(str(Path(__file__).with_name("_rfd4_missing_values.py")))
    if record := encode["encode_missing_values"](path):
        receipt.setdefault("missing_values", {})[example] = record
    if "contract" in member:
        stage = Path(member["spec"]).parent
        temporary = stage / "chemistry.partial"
        inspect(path.parent, stage / "materialization.json", temporary)
        temporary.replace(stage / "chemistry.json")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    receipt["completed"][example] = digest
    checkpoint(output, receipt)


def observe(observer, receipt, after_write):
    """Scope each insertion event to the actual model-side input AtomArray."""
    import torch
    import numpy as np
    from rfproteina.metrics.utils.metrics_utils import MetricsPool

    native = import_module("rfproteina.generate")
    model_type = native.Proteina
    events = receipt["events"]
    observer["install"](events)
    loads = native.load_ckpt_n_configure_inference
    step = model_type.validation_step
    export = model_type._process_single_sample_to_atom_array
    owners = {}

    @wraps(loads)
    def load(*args, **kwargs):
        model = loads(*args, **kwargs)
        receipt["checkpoint_loads"] += 1
        return model

    @wraps(step)
    def measured(model, batch, batch_idx, *args, **kwargs):
        ids = list(batch["example_id_batch"])
        masks = batch["padding_mask"]
        arrays = batch["atom_array_batch"]
        if (
            len(set(ids)) != len(ids)
            or len(ids) != len(arrays)
            or len(ids) != masks.shape[0]
        ):
            raise ValueError("Ambiguous native RFD4 batch ownership")
        owners.update(
            (id(array), name) for array, name in zip(arrays, ids, strict=True)
        )
        torch.cuda.synchronize()
        started = time.monotonic()
        row = {
            "batch_index": int(batch_idx),
            "example_ids": ids,
            "padded_tokens": int(masks.shape[1]),
            "tokens_per_member": masks.sum(dim=1).cpu().tolist(),
            "precision": str(model.trainer.precision),
            "start_unix": time.time(),
        }
        receipt["native_batches"].append(row)
        try:
            return step(model, batch, batch_idx, *args, **kwargs)
        finally:
            owners.clear()
            torch.cuda.synchronize()
            row.update(
                end_unix=time.time(),
                elapsed_seconds=time.monotonic() - started,
                max_cuda_memory_allocated_bytes=torch.cuda.max_memory_allocated(),
                max_cuda_memory_reserved_bytes=torch.cuda.max_memory_reserved(),
            )

    @wraps(export)
    def exporting(model, *args, **kwargs):
        owner = owners[id(kwargs["input_atom_array"])]
        first = len(events)
        try:
            return export(model, *args, **kwargs)
        finally:
            for event in events[first:]:
                event["example_id"] = owner

    submit = MetricsPool.submit_generated_structure

    @wraps(submit)
    def submitted(pool, key, payload, manager):
        result = submit(pool, key, payload, manager)
        # The vendor writes asynchronously on some configurations. A path can
        # exist before the last atom is durable. Wait for this writer's own future.
        observed_key, future = pool._futures[-1]
        if observed_key != key:
            raise ValueError("Native write future belongs to another example")
        future.result()
        # CPU readback must preserve the RNG state of the next native sample.
        numpy_state, python_state = np.random.get_state(), random.getstate()
        try:
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                after_write(payload["example_id"], payload["generated_output_path"])
        finally:
            np.random.set_state(numpy_state)
            random.setstate(python_state)
        return result

    MetricsPool.submit_generated_structure = submitted
    native.load_ckpt_n_configure_inference = load
    model_type.validation_step = measured
    model_type._process_single_sample_to_atom_array = exporting


def main():
    """Delegate to the registered native entry and retain observation even on failure."""
    if sys.argv[1] == "materialize":
        driver = runpy.run_path(sys.argv[2])
        listing = Path(sys.argv[3])
        for ordinal, row in enumerate(json.loads(listing.read_text(encoding="utf-8"))):
            try:
                driver["materialize"](
                    **{key: Path(value) for key, value in row.items()}
                )
            except (ValueError, FileNotFoundError, KeyError) as error:
                failure = {
                    "ordinal": ordinal,
                    "error": f"{type(error).__name__}: {error}",
                }
                listing.with_name("materialization-failure.json").write_text(
                    json.dumps(failure), encoding="utf-8"
                )
                raise
        return

    output, observer, config_path, *args = sys.argv[1:]
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    config = json.loads(Path(config_path).read_text())
    receipt = {
        "schema_version": 2,
        "checkpoint_loads": 0,
        "events": [],
        "native_batches": [],
        "completed": {},
    }
    inspect = runpy.run_path(str(Path(__file__).with_name("_rfd4_driver.py")))[
        "inspect"
    ]

    def after_write(example_id, path):
        complete_example(config, receipt, output, inspect, example_id, path)

    observe(runpy.run_path(observer), receipt, after_write)
    previous = Path.cwd()
    try:
        with tempfile.TemporaryDirectory(prefix="rfd4-shard-") as directory:
            os.chdir(directory)
            try:
                if args[:1] == ["--kernel-selection"]:
                    sys.argv = ["_portable_fold_entry", "rfd4", *args[1:]]
                    runpy.run_path(
                        str(
                            Path(__file__).resolve().parents[3]
                            / "runtime/native/_portable_fold_entry.py"
                        ),
                        run_name="__main__",
                    )
                else:
                    sys.argv = ["rfd4-generate", *args]
                    import_module("script_utils.entrypoints").generate()
            finally:
                os.chdir(previous)
    finally:
        checkpoint(output, receipt)


if __name__ == "__main__":
    main()

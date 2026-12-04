"""Isolated model process. This file only imports vendor packages in the selected prefix."""

from __future__ import annotations

import gc
import importlib.util
import json
import os
import random
import sys
import time
import traceback
from contextlib import ExitStack
from pathlib import Path


def _loader():
    """Load the shared loader by path, so no helper name enters the vendor namespace."""
    spec = importlib.util.spec_from_file_location(
        "_protrelay_loader", Path(__file__).resolve().with_name("_loader.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_result(path, payload):
    temp = path.with_suffix(".pending")
    with temp.open("w") as stream:
        json.dump(payload, stream, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def native_engine(engine):
    if engine == "cpu":
        return None, {"device": "cpu"}
    if engine == "jax":
        import jax

        devices = jax.devices("gpu")
        if len(devices) != 1:
            raise RuntimeError("Expected one visible JAX GPU")
        return jax, {"device": devices[0].device_kind, "jax_version": jax.__version__}
    if engine == "torch":
        import torch

        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Expected one visible CUDA GPU")
        props = torch.cuda.get_device_properties(0)
        return torch, {
            "device": props.name,
            "device_uuid": str(getattr(props, "uuid", "")),
            "torch_version": str(torch.__version__),
            "cuda_version": torch.version.cuda,
        }
    raise ValueError(f"Unknown model engine {engine}")


def seed_model(engine, lib, seed):
    if type(seed) is not int or seed < 0:
        raise ValueError("A member requires a nonnegative seed")
    random.seed(seed)
    if engine != "cpu":
        import numpy

        numpy.random.seed(seed % 2**32)
    if engine == "torch":
        lib.manual_seed(seed)
        lib.cuda.manual_seed_all(seed)
        lib.cuda.synchronize()
        lib.cuda.reset_peak_memory_stats()


def main(batch):
    rows = json.loads(batch.read_text())
    # Keep tool helper basenames out of the upstream module namespace.
    path = Path(rows[0]["module"]).resolve(strict=True)
    loader = _loader()
    package = loader.install(path)
    adapter = None
    engine = rows[0]["engine"]
    for index, row in enumerate(rows):
        request = row["request"]
        os.chdir(row["cwd"])
        started = time.monotonic()
        report = {
            "index": index,
            "pid": os.getpid(),
            "ok": False,
            "seed": request["seed"],
            "executable": sys.executable,
            "python": sys.version.split()[0],
            "model_initialized": adapter is None,
        }
        with ExitStack() as logs:
            out = logs.enter_context(Path(row["stdout"]).open("x"))
            err = (
                out
                if row["stdout"] == row["stderr"]
                else logs.enter_context(Path(row["stderr"]).open("x"))
            )
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(out.fileno(), 1)
            os.dup2(err.fileno(), 2)
            try:
                if adapter is None:
                    module = importlib.import_module(f"{package.__name__}.{path.stem}")
                    prepare = getattr(module, "prepare_kernels", None)
                    selection = prepare(request) if prepare is not None else None
                    # The model process may now claim an exclusive GPU for its lifetime.
                    lib, device = native_engine(engine)
                    if selection is not None and engine == "torch":
                        policy = importlib.import_module(f"{package.__name__}._kernel_policy")
                        policy.verify_device(selection)
                    seed_model(engine, lib, request["seed"])
                    if selection is None:
                        adapter = module.Adapter(request)
                    else:
                        adapter = module.Adapter(request, selection=selection)
                seed_model(engine, lib, request["seed"])
                metrics = adapter.predict(request)
                if engine == "torch":
                    lib.cuda.synchronize()
                    report.update(
                        peak_allocated_bytes=lib.cuda.max_memory_allocated(),
                        peak_reserved_bytes=lib.cuda.max_memory_reserved(),
                    )
                elif engine == "jax":
                    lib.effects_barrier()
                report.update(**device, ok=True, metrics=metrics)
                gc.collect()
            except Exception as error:  # noqa: BLE001 - record vendor exceptions per member
                traceback.print_exc()
                report.update(error=f"{type(error).__name__}: {error}")
            sys.stdout.flush()
            sys.stderr.flush()
        report["elapsed_seconds"] = time.monotonic() - started
        write_result(Path(row["result"]), report)
        if not report["ok"]:
            return


if __name__ == "__main__":
    main(Path(sys.argv[1]).absolute())

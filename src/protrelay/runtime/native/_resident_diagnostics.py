"""Opt-in native fingerprints, imported only inside isolated backend processes.

These observers keep native outputs and RNG unchanged. Synchronous copies make
instrumented timing unsuitable for throughput comparisons.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import fields, is_dataclass
from importlib import import_module
from pathlib import Path
from typing import Any


@contextmanager
def diffusion_widths(module):
    """Observe the native denoiser coordinate sample axis without copying tensors."""
    counts = Counter()

    def record(_module, args, kwargs):
        coords = kwargs["x_noisy"] if "x_noisy" in kwargs else args[0]
        counts[int(coords.shape[-3])] += 1

    handle = module.register_forward_pre_hook(record, with_kwargs=True)
    try:
        yield counts
        if not counts:
            raise RuntimeError("No native diffusion denoiser forward was observed")
    finally:
        handle.remove()


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def _fingerprint(value: Any, torch: Any) -> Any:
    """Hash exact tensor bytes without consuming RNG or retaining tensor references."""
    if isinstance(value, torch.Tensor):
        result = {"shape": list(value.shape), "dtype": str(value.dtype)}
        if value.is_meta:
            return {**result, "meta": True}
        raw = (
            value.detach()
            .reshape(-1)
            .contiguous()
            .view(torch.uint8)
            .cpu()
            .numpy()
            .tobytes()
        )
        return {**result, "sha256": hashlib.sha256(raw).hexdigest()}
    if isinstance(value, Mapping):
        return {str(key): _fingerprint(item, torch) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_fingerprint(item, torch) for item in value]
    if is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _fingerprint(getattr(value, field.name), torch)
            for field in fields(value)
        }
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    numpy = import_module("numpy")
    if isinstance(value, numpy.ndarray):
        if value.dtype.hasobject:
            raise TypeError("Object arrays are not a byte-stable diagnostic input")
        return {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "sha256": hashlib.sha256(value.tobytes(order="C")).hexdigest(),
        }
    if isinstance(value, numpy.generic):
        return _fingerprint(value.item(), torch)
    raise TypeError(f"Unsupported native diagnostic value: {type(value).__name__}")


def _rng_fingerprint(torch: Any) -> dict[str, Any]:
    # Match the legacy NumPy global generator actually used by native preparation.
    numpy = import_module("numpy")
    state = numpy.random.get_state()
    return {
        "python": hashlib.sha256(repr(random.getstate()).encode()).hexdigest(),
        "numpy": _digest(
            [state[0], hashlib.sha256(state[1].tobytes()).hexdigest(), *state[2:]]
        ),
        "torch_cpu": _fingerprint(torch.random.get_rng_state(), torch),
        "torch_cuda": [
            _fingerprint(item, torch) for item in torch.cuda.get_rng_state_all()
        ],
    }


def _model_state(model: Any, torch: Any) -> dict[str, Any]:
    """Inspect mutation counters and buffers; do not copy the multi-GB parameters.

    Parameter version counters detect normal in-place writes, not modifications
    bypassing autograd through ``.data``. Buffers and known native rotary caches
    receive full byte hashes, including the expected cold-to-warm cache change.
    """
    versions = {}
    for name, parameter in model.named_parameters():
        try:
            version = parameter._version
        except RuntimeError:
            version = "inference_tensor_without_version"
        versions[name] = {
            "version": version,
            "shape": list(parameter.shape),
            "dtype": str(parameter.dtype),
        }
    buffers = {
        name: _fingerprint(value, torch) for name, value in model.named_buffers()
    }
    modules, caches = {}, {}
    for name, module in model.named_modules():
        modules[name] = module.training
        cache = {
            key: _fingerprint(getattr(module, key), torch)
            for key in (
                "_seq_len_cached",
                "_cos_cached",
                "_sin_cached",
                "_cos_k_cached",
                "_sin_k_cached",
            )
            if hasattr(module, key)
        }
        if cache:
            caches[name] = cache
    config = getattr(model, "config", None)
    if config is None:
        config = model.configs
    config = config.to_dict()
    return {
        "parameter_versions": versions,
        "parameter_version_sha256": _digest(versions),
        "parameter_check_limit": "version counters only; .data writes are not detected",
        "buffers": buffers,
        "buffer_sha256": _digest(buffers),
        "training_modes": modules,
        "config": config,
        "cached_model_settings": {
            key: getattr(model, key)
            for key in (
                "N_cycle",
                "N_model_seed",
                "enable_diffusion_shared_vars_cache",
                "enable_efficient_fusion",
            )
            if hasattr(model, key)
        },
        "rotary_caches": caches,
    }


class _Diagnostics:
    """Opt-in native-stage fingerprints; diagnostic wall time is not a benchmark."""

    def __init__(
        self,
        model: Any,
        torch: Any,
        initial_state: dict[str, Any],
        *,
        protocol: str = "esmfold2-native-stage-fingerprints-v1",
    ) -> None:
        self.torch = torch
        self.record: dict[str, Any] = {
            "schema_version": 1,
            "protocol": protocol,
            "timing_warning": "synchronous CPU copies/hashing included; exclude from throughput comparisons",
            "initial_model_state": initial_state,
            "before_model_state": _model_state(model, torch),
            "stages": [],
        }
        self.handles: list[Any] = []

    def observe_atom_reductions(self, module: Any) -> None:
        """Observe native ATen reductions in the first encoder call, without replay.

        Each original operation is forwarded exactly once, preserving arguments,
        output aliases, kernels and deterministic settings. Only hashes/layouts
        survive the call. Always-called cleanup handles native forward failures.
        """
        from torch.utils._python_dispatch import TorchDispatchMode

        torch = self.torch
        operations: list[dict[str, Any]] = []
        self.record["atom_reductions"] = operations
        active: list[Any] = []
        entered = False

        class Observer(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                kwargs = kwargs or {}
                if str(func) not in {
                    "aten.scatter_reduce_.two",
                    "aten.scatter_add_.default",
                }:
                    return func(*args, **kwargs)
                torch.cuda.synchronize()
                entry = {
                    "operator": str(func),
                    "inputs": _fingerprint({"args": args, "kwargs": kwargs}, torch),
                    "tensor_layouts": [
                        {
                            "argument": i,
                            "stride": list(value.stride()),
                            "storage_offset": value.storage_offset(),
                            "device": str(value.device),
                        }
                        for i, value in enumerate(args)
                        if isinstance(value, torch.Tensor)
                    ],
                }
                operations.append(entry)
                output = func(*args, **kwargs)
                torch.cuda.synchronize()
                # Snapshot now: native scatter_mean later divides this storage.
                entry["outputs"] = _fingerprint(output, torch)
                return output

        def before(_module, _args):
            nonlocal entered
            if not entered:
                entered = True
                mode = Observer()
                mode.__enter__()
                active.append(mode)

        def after(_module, _args, _output):
            if active:
                active.pop().__exit__(None, None, None)

        self.handles.append(module.register_forward_pre_hook(before))
        self.handles.append(module.register_forward_hook(after, always_call=True))

    def observe(self, name: str, module: Any) -> None:
        count = 0
        pending: list[dict[str, Any]] = []

        def before(_module, args, kwargs):
            nonlocal count
            self.torch.cuda.synchronize()
            count += 1
            entry: dict[str, Any] = {
                "stage": name,
                "call": count,
                "rng_before": _rng_fingerprint(self.torch),
            }
            # All call RNG states locate changed draw counts; first-call full
            # tensors bound copy overhead even across 100 diffusion steps.
            if count == 1:
                entry["inputs"] = _fingerprint(
                    {"args": args, "kwargs": kwargs}, self.torch
                )
            pending.append(entry)
            self.record["stages"].append(entry)

        def after(_module, _args, _kwargs, output):
            self.torch.cuda.synchronize()
            entry = pending.pop()
            entry["rng_after"] = _rng_fingerprint(self.torch)
            if entry["call"] == 1:
                entry["outputs"] = _fingerprint(output, self.torch)

        self.handles.append(module.register_forward_pre_hook(before, with_kwargs=True))
        self.handles.append(module.register_forward_hook(after, with_kwargs=True))

    def observe_model(self, model: Any, names: tuple[str, ...] | None = None) -> None:
        for name in names or (
            "model",
            "esmc",
            "inputs_embedder",
            "inputs_embedder.atom_attention_encoder",
            "inputs_embedder.atom_attention_encoder.atom_linear",
            "inputs_embedder.atom_attention_encoder.atom_norm",
            "inputs_embedder.atom_attention_encoder.atom_transformer",
            "inputs_embedder.atom_attention_encoder.atom_to_token_linear",
            "language_model",
            "msa_encoder",
            "folding_trunk",
            "structure_head.diffusion_module",
            "confidence_head",
        ):
            module = model
            if name != "model":
                for part in name.split("."):
                    module = getattr(module, part, None)
                    if module is None:
                        break
            if module is not None:
                self.observe(name, module)

    def finish(self, model: Any, destination: Path) -> dict[str, Any]:
        self.close()
        try:
            self.record["after_model_state"] = _model_state(model, self.torch)
        except Exception as error:  # noqa: BLE001 - report post-failure CUDA state
            # Preserve the native failure if CUDA is poisoned after an error.
            self.record["after_model_state_error"] = f"{type(error).__name__}: {error}"
        destination.parent.mkdir(parents=True, exist_ok=True)
        data = json.dumps(self.record, sort_keys=True, allow_nan=False).encode() + b"\n"
        destination.write_bytes(data)
        return {
            "path": str(destination),
            "sha256": hashlib.sha256(data).hexdigest(),
            "timing_is_instrumented": True,
        }

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

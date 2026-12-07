"""Compact operator and tensor observations from an actual CUDA forward."""

from __future__ import annotations

import json
import sys
from collections import Counter
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from typing import Any

import torch
from torch.utils._python_dispatch import TorchDispatchMode

_MATH_OPS = {
    "mm",
    "addmm",
    "bmm",
    "matmul",
    "einsum",
    "multinomial",
    "native_layer_norm",
}


class _ObserveOps(TorchDispatchMode):
    def __init__(self, counts: Counter):
        super().__init__()
        self.counts = counts

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # ruff: ignore[bad-dunder-method-name]
        output = func(*args, **(kwargs or {}))
        schema = func._schema.name
        operation = schema.removeprefix("aten::")
        if (
            operation in _MATH_OPS
            or "scaled_dot_product" in operation
            or "cuequivariance::" in schema
        ):
            self.counts.update(
                (schema, str(tensor.dtype).removeprefix("torch."))
                for tensor in (output if isinstance(output, tuple) else (output,))
                if isinstance(tensor, torch.Tensor) and tensor.is_cuda
            )
        return output


class NativeCompute:
    """Record successful primitive calls and floating-point GPU operator results."""

    def __init__(self, path: Path):
        self.path = path
        self.counts: Counter[tuple[str, str]] = Counter()
        self.components: Counter[str] = Counter()
        self.component_dtypes: dict[str, set[str]] = {}
        self.completed_forwards = 0
        self.restores: list[tuple[Any, str, Any]] = []
        self.reports: dict[str, Any] = {}
        self.reported_fused = False

    def watch(self, owner: Any, name: str, component: str) -> None:
        """Observe an already loaded native callable after its successful return."""
        original = getattr(owner, name, None)
        if not callable(original):
            return

        @wraps(original)
        def observed(*args, **kwargs):
            output = original(*args, **kwargs)
            self.components[component] += 1
            if isinstance(output, torch.Tensor) and output.is_cuda:
                self.component_dtypes.setdefault(component, set()).add(
                    str(output.dtype).removeprefix("torch.")
                )
            return output

        self.restores.append((owner, name, original))
        setattr(owner, name, observed)

    def report(self, name: str, observation: Any, *, fused: bool) -> None:
        """Attach a library's own dispatch report, and whether it shows an optional kernel ran."""
        self.reports[name] = observation
        self.reported_fused = self.reported_fused or fused

    def watch_cueq(self) -> None:
        """Distinguish inside-library fallback from eager CUDA dispatch."""
        for module, names in {
            "cuequivariance_ops_torch.triangle_attention": {
                "_triangle_attention_torch": "triangle_attention:reference",
            },
            "cuequivariance_ops_torch.triangle_multiplicative_update": {
                "_tri_mul_torch": "triangle_multiplication:reference",
                "fused_sigmoid_gated_dual_gemm": "triangle_multiplication:fused",
            },
        }.items():
            if module in sys.modules:
                for name, component in names.items():
                    self.watch(sys.modules[module], name, component)

    def watch_forward(
        self, owner: Any, name: str, *, check_boltz: bool = False
    ) -> None:
        """Bind observations to a native invocation after its runtime overrides."""
        original = getattr(owner, name)

        @wraps(original)
        def observed(*args, **kwargs):
            with _ObserveOps(self.counts):
                result = original(*args, **kwargs)
            if not check_boltz or not result.get("exception"):
                self._complete_forward()
            return result

        self.restores.append((owner, name, original))
        setattr(owner, name, observed)

    @contextmanager
    def forward(self):
        """Observe operators and synchronize before marking completion."""
        with _ObserveOps(self.counts):
            yield
        self._complete_forward()

    def _complete_forward(self):
        torch.cuda.synchronize()
        self.completed_forwards += 1

    def write(self) -> None:
        floating = sorted({dtype for _, dtype in self.counts if "float" in dtype})
        fused = (
            any("cuequivariance::" in name for name, _ in self.counts)
            or any(key.endswith(":fused") for key in self.components)
            or self.reported_fused
        )
        result = {
            "model_import_ok": True,
            "completed_forwards": self.completed_forwards,
            "effective_dtype": (
                floating[0] if len(floating) == 1 else "mixed" if floating else None
            ),
            "compute_dtypes": floating,
            "effective_kernel_backend": (
                "mixed" if fused else "reference" if self.counts else None
            ),
            "operator_observations": [
                {"operation": name, "output_dtype": dtype, "calls": count}
                for (name, dtype), count in sorted(self.counts.items())
            ],
            "component_calls": dict(self.components),
            "component_dtypes": {
                name: sorted(dtypes) for name, dtypes in self.component_dtypes.items()
            },
            "allocator_peak_bytes": torch.cuda.max_memory_allocated(),
            "allocator_reserved_peak_bytes": torch.cuda.max_memory_reserved(),
        }
        if self.reports:
            result["native_reports"] = self.reports
        with self.path.open("x", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, sort_keys=True)
            handle.write("\n")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        for owner, name, original in reversed(self.restores):
            setattr(owner, name, original)
        self.write()


@contextmanager
def require_diffusion_forward(module):
    """Refuse a prediction during which the native diffusion denoiser never ran."""
    calls = 0

    def record(_module, _args):
        nonlocal calls
        calls += 1

    handle = module.register_forward_pre_hook(record)
    try:
        yield
        if not calls:
            raise RuntimeError("No native diffusion denoiser forward was observed")
    finally:
        handle.remove()

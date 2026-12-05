"""The optional-route smokes of the shared kernel policy.

Fixture evidence only: the smokes run against a NumPy stand-in for ``torch`` and
stand-in vendor modules whose kernels compute the true result or one of the failures
under test. No vendor package, extension build or GPU is involved.
"""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from protrelay.runtime.native import _kernel_policy


def narrow(array, dtype):
    """Hold values at a dtype's precision. bf16 is truncated, its coarsest conversion."""
    if dtype == "bfloat16":
        bits = array.astype(np.float32).view(np.uint32) & np.uint32(0xFFFF0000)
        return bits.view(np.float32)
    if dtype == "float32":
        return array.astype(np.float32)
    return array.copy()


class Tensor:
    is_cuda = True

    def __init__(self, array, dtype="float32"):
        self.array = narrow(np.asarray(array), dtype)
        self.dtype = dtype

    shape = property(lambda self: self.array.shape)

    def __getitem__(self, key):
        return Tensor(self.array[key], self.dtype)

    def float(self):
        return Tensor(self.array)

    def to(self, target):
        return self if target == "cuda" else Tensor(self.array, target)

    def copy_(self, other):
        self.array[...] = narrow(other.array, self.dtype)
        return self

    def abs(self):
        return Tensor(np.abs(self.array))

    def max(self):
        return Tensor(self.array.max())

    def all(self):
        return Tensor(self.array.all(), "bool")

    def item(self):
        return self.array.item()

    def _apply(self, operation, other, dtype="float32"):
        value = other.array if isinstance(other, Tensor) else other
        return Tensor(operation(self.array, value), dtype)

    def __add__(self, other):
        return self._apply(np.add, other)

    def __sub__(self, other):
        return self._apply(np.subtract, other)

    def __mul__(self, other):
        return self._apply(np.multiply, other)

    def __truediv__(self, other):
        return self._apply(np.divide, other)


def layer_norm(values, weight, bias, eps):
    centered = values - values.mean(axis=-1, keepdims=True)
    return centered / np.sqrt(values.var(axis=-1, keepdims=True) + eps) * weight + bias


def install_torch(monkeypatch):
    rng = np.random.default_rng(0)

    def draw(method):
        def make(*size, device=None, dtype="float32"):
            shape = size[0] if len(size) == 1 and isinstance(size[0], tuple) else size
            return Tensor(method(shape), dtype)

        return make

    functional = SimpleNamespace(
        layer_norm=lambda x, shape, weight, bias, eps: Tensor(
            layer_norm(x.array, weight.array, bias.array, eps)
        ),
    )
    torch = SimpleNamespace(
        float32="float32",
        bfloat16="bfloat16",
        randn=draw(lambda shape: rng.standard_normal(shape)),
        rand=draw(lambda shape: rng.random(shape)),
        isfinite=lambda x: Tensor(np.isfinite(x.array), "bool"),
        nn=SimpleNamespace(functional=functional),
        cuda=SimpleNamespace(synchronize=lambda: None),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    # The smoke sets this in its own probe process; here it is restored.
    monkeypatch.setenv("LAYERNORM_TYPE", "unset")
    monkeypatch.delenv("LAYERNORM_TYPE")
    return torch


# PXDesign fused LayerNorm


def install_protenix(monkeypatch, fault=None):
    class FusedLayerNorm:
        eps = 1e-5

        def __init__(self, width):
            self.weight = Tensor(np.ones(width))
            self.bias = Tensor(np.zeros(width))

        def to(self, device):
            return self

        def __call__(self, x):
            if fault == "writes nothing":
                return Tensor(np.zeros(x.shape), x.dtype)
            weight = 1 if fault == "ignores the weight" else self.weight.to(x.dtype).array
            bias = 0 if fault == "ignores the bias" else self.bias.to(x.dtype).array
            return Tensor(layer_norm(x.array, weight, bias, self.eps), x.dtype)

    names = "protenix.openfold_local.model.primitives"
    parts = names.split(".")
    for stop in range(1, len(parts)):
        monkeypatch.setitem(sys.modules, ".".join(parts[:stop]), SimpleNamespace())
    monkeypatch.setitem(sys.modules, names, SimpleNamespace(LayerNorm=FusedLayerNorm))


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_pxdesign_smoke_accepts_a_correct_layernorm(dtype, monkeypatch):
    torch = install_torch(monkeypatch)
    install_protenix(monkeypatch)
    _kernel_policy._pxdesign(torch, dtype)


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize(
    "fault", ["writes nothing", "ignores the weight", "ignores the bias"]
)
def test_pxdesign_smoke_rejects_a_wrong_layernorm(fault, dtype, monkeypatch):
    torch = install_torch(monkeypatch)
    install_protenix(monkeypatch, fault)
    with pytest.raises(RuntimeError, match="differs from the PyTorch reference"):
        _kernel_policy._pxdesign(torch, dtype)

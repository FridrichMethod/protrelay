"""The optional-route smokes of the shared kernel policy, and its probe failure messages.

Fixture evidence only: the smokes run against a NumPy stand-in for ``torch`` and
stand-in vendor modules whose kernels compute the true result or one of the failures
under test. No vendor package, extension build or GPU is involved.
"""

import json
import os
import sys
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from protrelay.runtime.native import _kernel_policy

CORE_OPS = (
    "channel_major_layer_norm_forward",
    "pair_transition_packed_swiglu",
    "softmax_backward_fused",
)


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

    def transpose(self, first, second):
        return Tensor(np.swapaxes(self.array, first, second), self.dtype)

    def masked_fill(self, mask, value):
        return Tensor(np.where(mask.array, value, self.array))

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

    def __matmul__(self, other):
        return self._apply(np.matmul, other)

    def __lt__(self, other):
        return self._apply(np.less, other, "bool")

    def __invert__(self):
        return Tensor(~self.array, "bool")


def softmax(values, axis=-1):
    shifted = np.exp(values - values.max(axis=axis, keepdims=True))
    return shifted / shifted.sum(axis=axis, keepdims=True)


def silu(values):
    return values / (1 + np.exp(-values))


def layer_norm(values, weight, bias, eps):
    centered = values - values.mean(axis=-1, keepdims=True)
    return centered / np.sqrt(values.var(axis=-1, keepdims=True) + eps) * weight + bias


def install_torch(monkeypatch, cc=(8, 0)):
    rng = np.random.default_rng(0)

    def draw(method):
        def make(*size, device=None, dtype="float32"):
            shape = size[0] if len(size) == 1 and isinstance(size[0], tuple) else size
            return Tensor(method(shape), dtype)

        return make

    # As in torch, ``load`` runs the module's ninja step, for a cached extension too.
    builds = []
    extensions = SimpleNamespace(
        _run_ninja_build=lambda directory, verbose, error_prefix: builds.append(directory)
    )
    extensions.load = lambda build_directory: extensions._run_ninja_build(
        build_directory, False, error_prefix="Error building extension"
    )
    functional = SimpleNamespace(
        silu=lambda x: Tensor(silu(x.array)),
        layer_norm=lambda x, shape, weight, bias, eps: Tensor(
            layer_norm(x.array, weight.array, bias.array, eps)
        ),
    )
    torch = SimpleNamespace(
        float32="float32",
        bfloat16="bfloat16",
        randn=draw(lambda shape: rng.standard_normal(shape)),
        rand=draw(lambda shape: rng.random(shape)),
        arange=lambda *bounds, device=None: Tensor(np.arange(*bounds), "int64"),
        softmax=lambda x, dim: Tensor(softmax(x.array, dim)),
        isfinite=lambda x: Tensor(np.isfinite(x.array), "bool"),
        nn=SimpleNamespace(functional=functional),
        ops=SimpleNamespace(lifernel=SimpleNamespace()),
        cuda=SimpleNamespace(
            synchronize=lambda: None, get_device_capability=lambda _: cc
        ),
        builds=builds,
        extensions=extensions,
        version=SimpleNamespace(cuda="12.6"),
        __version__="2.12.1+cu126",
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.utils.cpp_extension", extensions)
    # The smokes set these in their own probe process; here they are restored.
    for name in (
        "LAYERNORM_TYPE",
        "LIFERNEL_FLASHPAIRFORMER_MEMBER",
        "OPENDDE_KERNEL_AUTO_BUILD",
    ):
        monkeypatch.setenv(name, "unset")
        monkeypatch.delenv(name)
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


# OpenDDE-Kernel


def install_opendde_kernel(
    monkeypatch,
    torch,
    root,
    *,
    core=None,
    ops=CORE_OPS,
    member=None,
    attention=None,
    build=None,
    import_errors=None,
    built_for="12.6",
    resolved=None,
):
    """Stand-in OpenDDE-Kernel under ``root``. ``core`` and ``attention`` name a failure.

    ``build`` is the build directory of a member that loads through torch's JIT path.
    ``built_for`` is the CUDA runtime that the packaged ``native_abi.json`` records, and
    ``resolved`` a core other than the packaged one that the loader would load.
    """
    calls = []
    package = root / "opendde_kernel"
    packaged = package / "lib" / "lifernel_cuda.so"
    packaged.parent.mkdir(parents=True)
    packaged.write_bytes(b"core")
    (package / "native_abi.json").write_text(json.dumps({"cuda_runtime": built_for}))

    def swiglu(packed):
        calls.append("core operator")
        hidden = packed.shape[-1] // 2
        gate, value = packed.array[..., :hidden], packed.array[..., hidden:]
        if core == "writes nothing":
            return Tensor(np.zeros(gate.shape), "bfloat16")
        return Tensor(narrow(silu(value), "bfloat16") * gate, "bfloat16")

    def load_cuda_library():
        if core == "unloadable":
            raise RuntimeError("failed to load OpenDDE-Kernel CUDA core")
        calls.append("core")
        for name in ops:
            setattr(torch.ops.lifernel, name, swiglu)
        return packaged

    def forced():
        return os.environ["LIFERNEL_FLASHPAIRFORMER_MEMBER"]

    def preload(device):
        calls.append(f"preload {forced()}")
        if build is not None:
            import_module("torch.utils.cpp_extension").load(build_directory=str(build))

    def projected(query, key, value, mask, pair_bias):
        calls.append("attention")
        assert query.dtype == key.dtype == value.dtype == "bfloat16"
        rows, heads, length, width = query.shape
        assert width == 32 and key.shape == value.shape == query.shape
        assert mask.shape == (rows, length) and mask.dtype == "bool"
        assert pair_bias.shape == (1, heads, length, length)
        logits = query.array @ np.swapaxes(key.array, -1, -2) / width**0.5
        if attention != "ignores the pair bias":
            logits = logits + pair_bias.array
        if attention != "ignores the mask":
            logits = np.where(mask.array[:, None, None, :], logits, -np.inf)
        output = softmax(logits) @ value.array
        if attention == "writes nothing":
            output = np.zeros_like(output)
        if attention == "returns nonfinite values":
            output = np.full_like(output, np.nan)
        return Tensor(output, "bfloat16")

    flash = SimpleNamespace(
        preload_flashpairformer_attention=preload,
        flashpairformer_member_name=lambda device: member or forced(),
        flashpairformer_attention_projected=projected,
    )
    arch = SimpleNamespace(
        report=lambda device: {
            "families": {"flashpairformer": {"member": member or forced()}},
            "import_errors": import_errors or {},
        }
    )
    cuda_library = SimpleNamespace(
        __file__=str(package / "ops" / "cuda_library.py"),
        cuda_library_path=lambda: (resolved or packaged).resolve(),
        load_cuda_library=load_cuda_library,
    )
    ops_package = SimpleNamespace(cuda_library=cuda_library, flashpairformer_attention=flash)
    for name, module in (
        ("opendde_kernel", SimpleNamespace(arch=arch, ops=ops_package)),
        ("opendde_kernel.arch", arch),
        ("opendde_kernel.ops", ops_package),
        ("opendde_kernel.ops.cuda_library", cuda_library),
        ("opendde_kernel.ops.flashpairformer_attention", flash),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    return calls


@pytest.mark.parametrize(("cc", "member"), [((8, 0), "sm80"), ((9, 0), "sm90")])
def test_opendde_kernel_smoke_runs_the_core_and_the_member(cc, member, tmp_path, monkeypatch):
    torch = install_torch(monkeypatch, cc)
    calls = install_opendde_kernel(monkeypatch, torch, tmp_path)
    _kernel_policy._opendde_kernel(torch)
    assert calls == ["core", "core operator", f"preload {member}", "attention"]
    assert os.environ["OPENDDE_KERNEL_AUTO_BUILD"] == "0"
    assert torch.builds == []


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ({"core": "unloadable"}, "failed to load OpenDDE-Kernel CUDA core"),
        ({"ops": CORE_OPS[:2]}, "lacks softmax_backward_fused"),
        ({"core": "writes nothing"}, "differs from the PyTorch reference"),
        ({"attention": "writes nothing"}, "differs from the PyTorch reference"),
        ({"attention": "ignores the mask"}, "differs from the PyTorch reference"),
        ({"attention": "ignores the pair bias"}, "differs from the PyTorch reference"),
        ({"attention": "returns nonfinite values"}, "nonfinite output"),
        ({"member": "triton"}, "did not resolve FlashPairformer member sm80"),
        ({"import_errors": {"trimul": "OSError"}}, "families failed to import"),
    ],
)
def test_opendde_kernel_smoke_fails_when_the_route_cannot_work(
    failure, message, tmp_path, monkeypatch
):
    torch = install_torch(monkeypatch)
    install_opendde_kernel(monkeypatch, torch, tmp_path, **failure)
    with pytest.raises(RuntimeError, match=message):
        _kernel_policy._opendde_kernel(torch)


@pytest.mark.parametrize(
    ("environment", "message"),
    [
        # The published CUDA 13 core beside PyTorch built for CUDA 12.6.
        ({"built_for": "13.0"}, r"built for CUDA 13\.0.*CUDA 12\.6"),
        ({"resolved": Path("/cache/lifernel_cuda.so")}, "would load the core /cache"),
    ],
)
def test_opendde_kernel_smoke_refuses_the_core_that_the_resident_would_refuse(
    environment, message, tmp_path, monkeypatch
):
    # The resident makes the same check, so auto has to fall back here instead.
    torch = install_torch(monkeypatch)
    calls = install_opendde_kernel(monkeypatch, torch, tmp_path, **environment)
    with pytest.raises(RuntimeError, match=message):
        _kernel_policy._opendde_kernel(torch)
    assert calls == []


def install_ninja(monkeypatch, tmp_path, answer, code):
    """A build directory, and a ninja on PATH whose dry run there answers ``answer``.

    Any other ninja call leaves ``compiled`` in the build directory.
    """
    tools, build = tmp_path / "tools", tmp_path / "triattn_sm80_ext_32"
    tools.mkdir()
    build.mkdir()
    (build / "build.ninja").touch()
    ninja = tools / "ninja"
    ninja.write_text(
        "#!/bin/sh\n"
        'if [ "$*" = -n ] && [ -e build.ninja ]; then\n'
        f"    echo '{answer}'\n"
        f"    exit {code}\n"
        "fi\n"
        "touch compiled\n"
    )
    ninja.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tools}{os.pathsep}{os.environ['PATH']}")
    return build


def test_opendde_kernel_smoke_accepts_an_extension_that_is_already_built(
    tmp_path, monkeypatch
):
    torch = install_torch(monkeypatch)
    ninja_step = torch.extensions._run_ninja_build
    build = install_ninja(monkeypatch, tmp_path, "ninja: no work to do.", 0)
    calls = install_opendde_kernel(monkeypatch, torch, tmp_path, build=build)
    _kernel_policy._opendde_kernel(torch)
    assert "attention" in calls
    assert torch.builds == [] and not (build / "compiled").exists()
    assert torch.extensions._run_ninja_build is ninja_step


@pytest.mark.parametrize(
    ("answer", "code"),
    [
        ("[1/3] nvcc -c inst_d32.cu -o inst_d32.cuda.o", 0),
        ("ninja: error: inst_d32.cu is missing", 1),
    ],
)
def test_opendde_kernel_smoke_refuses_a_build_at_run_time(
    answer, code, tmp_path, monkeypatch
):
    torch = install_torch(monkeypatch)
    ninja_step = torch.extensions._run_ninja_build
    build = install_ninja(monkeypatch, tmp_path, answer, code)
    calls = install_opendde_kernel(monkeypatch, torch, tmp_path, build=build)
    with pytest.raises(RuntimeError, match="would compile a CUDA extension at run time") as caught:
        _kernel_policy._opendde_kernel(torch)
    assert str(build) in str(caught.value)
    assert torch.builds == [] and "attention" not in calls
    assert not (build / "compiled").exists()
    assert torch.extensions._run_ninja_build is ninja_step


# A probe that fails after this process claimed the GPU

DEVICE = {"cc": [9, 0], "uuid": "GPU-u", "name": "stand-in"}


def initialized_torch(monkeypatch, initialized):
    """``None`` stands for a process that never imported torch."""
    if initialized is None:
        monkeypatch.delitem(sys.modules, "torch", raising=False)
        return
    cuda = SimpleNamespace(is_initialized=lambda: initialized)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))


@pytest.mark.parametrize("initialized", [None, False, True])
def test_a_failed_reference_smoke_names_a_context_this_process_holds(
    initialized, tmp_path, monkeypatch
):
    initialized_torch(monkeypatch, initialized)
    monkeypatch.setattr(_kernel_policy, "_isolated_device", lambda: DEVICE)
    monkeypatch.setattr(_kernel_policy, "_isolated_probe", lambda *a, **k: "device busy")
    receipt = tmp_path / "kernel-selection.json"
    with pytest.raises(RuntimeError, match="CUDA reference smoke failed") as caught:
        _kernel_policy.decision("boltz", "bf16", receipt)
    message = str(caught.value)
    assert str(receipt) in message and receipt.is_file()
    assert ("already initialized CUDA" in message) is bool(initialized)
    assert ("prepare_kernels" in message) is bool(initialized)


@pytest.mark.parametrize("initialized", [None, False, True])
def test_a_failed_device_inspection_names_a_context_this_process_holds(
    initialized, monkeypatch
):
    initialized_torch(monkeypatch, initialized)
    failed = SimpleNamespace(returncode=1, stdout="", stderr="CUDA unknown error\n")
    monkeypatch.setattr(_kernel_policy.subprocess, "run", lambda *a, **k: failed)
    with pytest.raises(RuntimeError, match="CUDA unknown error") as caught:
        _kernel_policy._isolated_device()
    assert ("already initialized CUDA" in str(caught.value)) is bool(initialized)


def test_a_failed_optional_smoke_still_falls_back_in_a_process_that_holds_cuda(
    tmp_path, monkeypatch
):
    initialized_torch(monkeypatch, True)
    monkeypatch.setattr(_kernel_policy, "_isolated_device", lambda: DEVICE)
    monkeypatch.setattr(
        _kernel_policy,
        "_isolated_probe",
        lambda backend, *a, **k: None if backend == "reference" else "device busy",
    )
    result = _kernel_policy.decision("boltz", "bf16", tmp_path / "kernel-selection.json")
    assert result["selected_route"] == "reference"
    assert result["probe_errors"] == {"cuequivariance": "device busy"}


# A smoke that exits 0 although a CUDA kernel launch failed

# An asynchronous launch error can leave cudaDeviceSynchronize successful, so only the text
# that a library printed names it.
LAUNCH_ERRORS = [
    "UserWarning: CUDA error: the provided PTX was compiled with an unsupported toolchain.",
    "ptxas fatal   : Unsupported PTX version 9.0",
    "launch failed with cudaErrorUnsupportedPtxVersion",
    "CUDA warning: no kernel image is available for execution on the device",
    "E0000 CUDA_ERROR_NO_BINARY_FOR_GPU",
    "[sm80] cudaLaunchKernel: invalid device function",
    "cudaErrorInvalidDeviceFunction",
    "CUDA error: a PTX JIT compilation failed",
    "CUDA error: PTX JIT compiler library not found",
    "CUDA error: PTX JIT compilation was disabled",
    "CUDA_ERROR_JIT_COMPILER_NOT_FOUND",
]
ORDINARY_OUTPUT = [
    "FutureWarning: `torch.cuda.amp.autocast(args...)` is deprecated.",
    "UserWarning: GPU with CUDA capability sm_70 is not compatible with this installation",
    "UserWarning: TORCH_JIT is set; JIT compilation of this module was skipped",
    "ptxas info    : 'kernel' : 0 registers, PTX version 8.4",
    "UserWarning: invalid device ordinal in CUDA_VISIBLE_DEVICES, using the visible one",
    "Warning: no kernel cache is available; compiling Triton kernels",
    "Error while loading libcue_ops.so: libcuda.so.1: cannot open shared object file",
    '{"flashpairformer": "sm80"}',
]


def install_smoke_process(monkeypatch, tmp_path, printed, *, code=0):
    """Replace the probe subprocess: it prints ``printed`` to stderr for an optional route."""
    script = tmp_path / "smoke.py"
    script.write_text(
        "import sys\n"
        'if sys.argv[2] != "reference":\n'
        f"    print({printed!r}, file=sys.stderr)\n"
        f"    sys.exit({code})\n"
    )
    monkeypatch.setattr(_kernel_policy, "HERE", script)


@pytest.mark.parametrize("line", LAUNCH_ERRORS)
def test_a_smoke_that_names_a_launch_error_fails_although_it_exits_zero(
    line, tmp_path, monkeypatch
):
    install_smoke_process(monkeypatch, tmp_path, f"loading kernels\n{line}\ndone")
    error = _kernel_policy._isolated_probe("boltz", "bf16", "GPU-u", None, "cuequivariance")
    assert error is not None
    assert "exited 0" in error and line in error
    assert "loading kernels" not in error


@pytest.mark.parametrize("line", ORDINARY_OUTPUT)
def test_a_smoke_with_ordinary_warnings_passes(line, tmp_path, monkeypatch):
    install_smoke_process(monkeypatch, tmp_path, line)
    assert _kernel_policy._isolated_probe("boltz", "bf16", "GPU-u", None, "cuequivariance") is None


def test_a_failed_smoke_still_records_its_whole_output(tmp_path, monkeypatch):
    install_smoke_process(monkeypatch, tmp_path, "loading kernels\nRuntimeError: boom", code=1)
    error = _kernel_policy._isolated_probe("boltz", "bf16", "GPU-u", None, "cuequivariance")
    assert error == "loading kernels\nRuntimeError: boom\n"


def test_auto_leaves_a_route_whose_smoke_names_a_launch_error(tmp_path, monkeypatch):
    initialized_torch(monkeypatch, False)
    monkeypatch.setattr(_kernel_policy, "_isolated_device", lambda: DEVICE)
    line = "CUDA error: the provided PTX was compiled with an unsupported toolchain."
    install_smoke_process(monkeypatch, tmp_path, line)
    result = _kernel_policy.decision("boltz", "bf16", tmp_path / "kernel-selection.json")
    assert result["selected_route"] == "reference"
    assert result["route_attempts"][0]["smoke"] == "failed"
    assert line in result["probe_errors"]["cuequivariance"]

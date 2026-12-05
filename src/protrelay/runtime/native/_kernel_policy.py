"""Select optional model operators in the allocated vendor environment.

Each tool lists its optional routes in order of preference. Under ``auto`` the first
route that the allocated device's compute capability and the requested dtype admit,
and whose isolated subprocess smoke passes, serves the run; the reference path
serves when none does. The subprocess smoke can fail without contaminating the
native model's CUDA context. Selection receipts describe every route considered,
while native forward observations are produced separately.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import runpy
import shlex
import subprocess
import sys
from collections.abc import Callable
from contextlib import ExitStack
from importlib import import_module
from pathlib import Path
from typing import Any, Literal
from unittest.mock import patch

Policy = Literal["auto", "true", "false"]
HERE = Path(__file__).resolve()


def normalize_policy(value: object) -> Policy:
    """Translate historical boolean settings without string truthiness."""
    if value is None or value is False or value == "false":
        return "false"
    if value is True or value == "true":
        return "true"
    if value == "auto":
        return "auto"
    raise ValueError(f"use_kernels must be auto, true or false, got {value!r}")


# OpenDDE-Kernel has native FlashPairformer members only for these devices; its own
# runner policy sends every other device to PyTorch triangle kernels, so cuEquivariance
# serves them better.
OPENDDE_KERNEL_MEMBERS = {(8, 0): "sm80", (9, 0): "sm90", (12, 0): "sm120"}
# The operators OpenDDE-Kernel's inference preflight requires of its CUDA core.
OPENDDE_KERNEL_CORE_OPS = (
    "channel_major_layer_norm_forward",
    "pair_transition_packed_swiglu",
    "softmax_backward_fused",
)

Eligibility = Callable[[tuple[int, int], str, dict], "str | None"]


def _opendde_kernel_route(cc: tuple[int, int], dtype: str, context: dict) -> str | None:
    if tuple(cc) not in OPENDDE_KERNEL_MEMBERS:
        return "OpenDDE-Kernel has native members only for compute capability 8.0, 9.0 and 12.0"
    if dtype != "bf16":
        return "OpenDDE-Kernel inference requires bf16"
    if context.get("model_name") == "opendde_v1":
        return "OpenDDE-Kernel serves opendde_v2 weights only"
    return None


def _pxdesign_layernorm_route(cc: tuple[int, int], dtype: str, context: dict) -> str | None:
    if not context.get("pxdesign_layernorm_bound"):
        return "no frozen PXDesign fast LayerNorm extension is bound"
    return None


# Optional routes per backend, fastest first: (route, eligibility or None).
ROUTES: dict[str, tuple[tuple[str, Eligibility | None], ...]] = {
    "opendde": (("opendde_kernel", _opendde_kernel_route), ("cuequivariance", None)),
    "boltz": (("cuequivariance", None),),
    "boltzgen": (("cuequivariance", None),),
    "protenix": (("cuequivariance", None),),
    # "fast" is the bit-exact fused Triton set plus approximate inference kernels that
    # keep their own shape and device gates; the fused smoke qualifies its shared base.
    "esmfold2": (("fast", None),),
    "pxdesign": (("layernorm", _pxdesign_layernorm_route),),
}


def routes(backend: str) -> tuple[tuple[str, Eligibility | None], ...]:
    """A backend's optional routes in order of preference; empty without an optional path."""
    return ROUTES.get("esmfold2" if backend.startswith("esmfold2") else backend, ())


def select_route(
    policy: Policy,
    cc: tuple[int, int],
    dtype: str,
    candidates: tuple[tuple[str, Eligibility | None], ...],
    smoke: Callable[[str], str | None],
    context: dict | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Resolve the route that serves the device, and record every route considered.

    ``false`` keeps the reference path. ``true`` takes the first eligible route without a
    smoke. ``auto`` takes the first eligible route whose smoke passes. Devices of compute
    capability 7 have no bf16 tensor cores and keep the reference path under ``auto``.
    """
    attempts: list[dict[str, Any]] = []
    if policy == "false":
        return "reference", attempts
    if policy == "auto" and cc[0] == 7:
        reason = "compute capability 7 keeps the reference path"
        attempts.extend(
            {"route": name, "eligible": False, "reason": reason} for name, _ in candidates
        )
        return "reference", attempts
    for name, eligible in candidates:
        reason = eligible(cc, dtype, context or {}) if eligible else None
        if reason is not None:
            attempts.append({"route": name, "eligible": False, "reason": reason})
            continue
        if policy == "true":
            attempts.append({"route": name, "eligible": True, "smoke": "not run"})
            return name, attempts
        error = smoke(name)
        outcome = "passed" if error is None else "failed"
        attempt = {"route": name, "eligible": True, "smoke": outcome}
        if error is None:
            attempts.append(attempt)
            return name, attempts
        attempts.append({**attempt, "error": error})
    return "reference", attempts


def allocated_device(torch: Any) -> dict[str, Any]:
    """Use CUDA's visible-device namespace in the current interpreter."""
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Kernel auto requires exactly one visible CUDA GPU")
    props = torch.cuda.get_device_properties(0)
    device_uuid = str(props.uuid).removeprefix("GPU-")
    return {
        "name": props.name,
        "cc": list(torch.cuda.get_device_capability(0)),
        "uuid": "GPU-" + device_uuid,
        "total_mib": props.total_memory // (1024 * 1024),
        "cuda": torch.version.cuda,
        "torch": torch.__version__,
        "python": sys.executable,
    }


def _validate(torch: Any, value: Any, shape: Any) -> None:
    torch.cuda.synchronize()
    if (
        value.shape != shape
        or not value.is_cuda
        or not torch.isfinite(value).all().item()
    ):
        raise RuntimeError(
            "CUDA smoke returned the wrong shape, device or nonfinite output"
        )


def _compare(torch: Any, value: Any, reference: Any, tolerance: float) -> None:
    """Require agreement with PyTorch to ``tolerance`` times its largest reference entry."""
    _validate(torch, value, reference.shape)
    error = (value.float() - reference).abs().max().item()
    largest = reference.abs().max().item()
    if not error <= tolerance * largest:
        raise RuntimeError(
            f"CUDA smoke output differs from the PyTorch reference by {error:.3g}; "
            f"the largest reference entry is {largest:.3g}"
        )


def _observe(owner, name, dispatch, label):
    operation = getattr(owner, name)
    if callable(getattr(operation, "forward", None)):
        owner, name, operation = operation, "forward", operation.forward

    def observed(*args, **kwargs):
        value = operation(*args, **kwargs)
        dispatch.add(label)
        return value

    return patch.object(owner, name, observed)


def _cueq(torch: Any, dtype: Any, backend: str) -> None:
    from cuequivariance_torch.primitives.triangle import (
        triangle_attention,
        triangle_multiplicative_update,
    )

    width = 128
    channels = {"protenix": 256, "opendde": 384}.get(backend, 128)
    heads = 8 if backend == "protenix" else 4
    pair = torch.randn((1, width, width, channels), device="cuda", dtype=dtype)
    ones = torch.ones(channels, device="cuda", dtype=dtype)
    zeros = torch.zeros_like(ones)
    weights = torch.eye(channels, device="cuda", dtype=dtype)
    mask = torch.ones(pair.shape[:-1], device="cuda", dtype=dtype)
    q = torch.rand((1, width, heads, width, 32), device="cuda", dtype=dtype)
    bias = torch.zeros((1, 1, heads, width, width), device="cuda", dtype=dtype)
    dispatch: set[str] = set()
    tmu = import_module("cuequivariance_ops_torch.triangle_multiplicative_update")
    with (
        _observe(tmu, "fused_sigmoid_gated_dual_gemm", dispatch, "multiplication"),
        _observe(torch.ops.cuequivariance, "triangle_attention", dispatch, "attention"),
    ):
        result = triangle_multiplicative_update(
            pair,
            direction="outgoing",
            mask=mask,
            norm_in_weight=ones,
            norm_in_bias=zeros,
            p_in_weight=weights.repeat(2, 1),
            g_in_weight=weights.repeat(2, 1),
            norm_out_weight=ones,
            norm_out_bias=zeros,
            p_out_weight=weights,
            g_out_weight=weights,
            eps=1e-5,
        )
        _validate(torch, result, pair.shape)
        result = triangle_attention(
            q, q, q, bias, mask=mask[:, :, None, None, :].bool(), scale=32**-0.5
        )
        _validate(torch, result, q.shape)
    if dispatch != {"attention", "multiplication"}:
        raise RuntimeError(
            f"cuEquivariance fused smoke reached only {sorted(dispatch)}"
        )


def _esm(torch: Any, dtype: Any) -> None:
    from esm.models.esmfold2 import layers

    pair = torch.randn((1, 32, 32, 256), device="cuda", dtype=dtype)
    token = torch.randn((1, 32, 768), device="cuda", dtype=dtype)
    mask = torch.ones((1, 32), device="cuda", dtype=torch.bool)
    pair_mask = torch.ones(pair.shape[:-1], device="cuda", dtype=torch.float32)
    block = layers.PairUpdateBlock(256).to(device="cuda").eval()
    attention = (
        layers.AttentionPairBias(768, 256, 16, use_conditioning=False).cuda().eval()
    )
    block.set_kernel_backend("fused")
    attention.set_kernel_backend("fused")
    dispatch: set[str] = set()
    with ExitStack() as stack, torch.autocast("cuda", dtype=dtype):
        for symbol, name in (
            ("_fused_trimul_with_residual", "triangle"),
            ("_fused_pair_bias", "pair_bias"),
        ):
            stack.enter_context(_observe(layers, symbol, dispatch, name))
        stack.enter_context(_observe(block.pair_transition, "_fused_pre_w3", dispatch, "swiglu"))
        _validate(torch, block(pair, pair_mask), pair.shape)
        _validate(torch, attention(token, None, pair, attention_mask=mask), token.shape)
    if dispatch != {"triangle", "pair_bias", "swiglu"}:
        raise RuntimeError(f"ESMFold2 fused smoke reached only {sorted(dispatch)}")


def _pxdesign(torch: Any, dtype: Any) -> None:
    os.environ["LAYERNORM_TYPE"] = "fast_layernorm"
    from protenix.openfold_local.model.primitives import LayerNorm

    layer = LayerNorm(128).to("cuda")
    if type(layer).__name__ != "FusedLayerNorm":
        raise RuntimeError(
            "PXDesign did not load its GPU layer normalization extension"
        )
    # Random operands: a constant input normalizes to zeros, which unwritten memory can hold.
    layer.weight.copy_(torch.rand(128, device="cuda") + 0.5)
    layer.bias.copy_(torch.randn(128, device="cuda"))
    sample = torch.randn((3, 17, 128), device="cuda", dtype=dtype)
    # The extension does not check its launches, so only the values show that it ran. The
    # reference is computed afterwards, so no freed buffer holds the right values before.
    result = layer(sample)
    reference = torch.nn.functional.layer_norm(
        sample.float(),
        (128,),
        layer.weight.to(dtype).float(),
        layer.bias.to(dtype).float(),
        layer.eps,
    )
    _compare(torch, result, reference, 1e-4 if dtype == torch.float32 else 2e-2)


def _refuse_compilation(build_directory: str, verbose: bool, error_prefix: str) -> None:
    """Replace torch's ninja step: pass an up-to-date extension and compile nothing.

    ``torch.utils.cpp_extension.load`` runs that step in every new process, also for an
    extension built earlier, so only ninja's dry run tells whether it would compile.
    """
    plan = subprocess.run(
        ["ninja", "-n"],
        cwd=build_directory,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    if plan.returncode or "ninja: no work to do." not in plan.stdout:
        raise RuntimeError(
            "OpenDDE-Kernel would compile a CUDA extension at run time in "
            f"{build_directory}; the environment must already hold its device code"
        )


def _opendde_kernel_core(torch: Any) -> None:
    """Load the CUDA core, require its inference operators and run one of them."""
    from opendde_kernel.ops import cuda_library

    library = cuda_library.load_cuda_library()
    missing = [
        name for name in OPENDDE_KERNEL_CORE_OPS if not hasattr(torch.ops.lifernel, name)
    ]
    if missing:
        raise RuntimeError(f"OpenDDE-Kernel CUDA core {library} lacks {', '.join(missing)}")
    packed = torch.randn((16, 256), device="cuda", dtype=torch.bfloat16)
    result = torch.ops.lifernel.pair_transition_packed_swiglu(packed)
    gate, value = packed[:, :128].float(), packed[:, 128:].float()
    _compare(torch, result, torch.nn.functional.silu(value) * gate, 2e-2)


def _opendde_kernel_attention(torch: Any, attention: Any) -> None:
    """Run the member through the Pairformer's inference entry, with a mask and a pair bias."""
    rows, heads, length, width = 4, 4, 64, 32
    q, k, v = (
        torch.randn((rows, heads, length, width), device="cuda", dtype=torch.bfloat16)
        for _ in range(3)
    )
    bias = torch.randn((1, heads, length, length), device="cuda", dtype=torch.float32) * 3
    # Each row attends a left-aligned run of keys, as padded Pairformer rows do.
    ends = torch.arange(1, rows + 1, device="cuda") * (length // rows)
    mask = torch.arange(length, device="cuda")[None, :] < ends[:, None]
    result = attention.flashpairformer_attention_projected(q, k, v, mask, bias)
    logits = q.float() @ k.float().transpose(-1, -2) * width**-0.5 + bias
    logits = logits.masked_fill(~mask[:, None, None, :], float("-inf"))
    reference = torch.softmax(logits, dim=-1) @ v.float()
    _compare(torch, result, reference, 5e-2)


def _opendde_kernel(torch: Any) -> None:
    """Run the route's CUDA core and the device's native FlashPairformer member.

    The native runner loads the core only after the route is chosen. A build at run time
    fails the smoke, because the environment must already hold the CUDA device code: the
    core in the kernel's ``lib`` directory, and a native member there or as a PyTorch
    extension build that is up to date. The sm90 member is a Gluon kernel that Triton
    compiles in each process. The core must be the one the resident accepts, the packaged
    core built for this PyTorch, so that ``auto`` falls back here and not in the model
    process.
    """
    cc = tuple(torch.cuda.get_device_capability(0))
    member = OPENDDE_KERNEL_MEMBERS[cc]
    # A forced member raises when it cannot load instead of falling back to Triton.
    os.environ["LIFERNEL_FLASHPAIRFORMER_MEMBER"] = member
    # This keeps the CUDA core from compiling; the native members compile through torch.
    os.environ["OPENDDE_KERNEL_AUTO_BUILD"] = "0"
    extensions = import_module("torch.utils.cpp_extension")
    with patch.object(extensions, "_run_ninja_build", _refuse_compilation):
        from opendde_kernel import arch
        from opendde_kernel.ops import flashpairformer_attention as attention

        # This runs in the vendor interpreter, which cannot import ProtRelay.
        native_core = runpy.run_path(str(HERE.parents[2] / "tools/fold/opendde/_native_core.py"))
        native_core["require_packaged_core"]()
        _opendde_kernel_core(torch)
        attention.preload_flashpairformer_attention(0)
        if attention.flashpairformer_member_name(0) != member:
            raise RuntimeError(
                f"OpenDDE-Kernel did not resolve FlashPairformer member {member}"
            )
        _opendde_kernel_attention(torch, attention)
        report = arch.report(0)
    if report["import_errors"]:
        raise RuntimeError(f"OpenDDE-Kernel families failed to import: {report['import_errors']}")
    print(json.dumps({name: item["member"] for name, item in report["families"].items()}))


def probe(
    backend: str, requested_dtype: str, binding: Path | None = None, route: str | None = None
) -> None:
    """Run both device visibility and applicable optional primitives."""
    import torch

    dtype = torch.bfloat16 if requested_dtype == "bf16" else torch.float32
    with torch.inference_mode():
        if route == "opendde_kernel":
            if backend != "opendde":
                raise ValueError(f"No OpenDDE-Kernel route for {backend}")
            _opendde_kernel(torch)
        elif backend == "reference":
            eye = torch.eye(16, device="cuda", dtype=torch.float32)
            result = eye @ eye
            _validate(torch, result, eye.shape)
            if not torch.equal(result, eye):
                raise RuntimeError(
                    "CUDA identity product differs from the expected matrix"
                )
        elif backend in {"boltz", "boltzgen", "protenix", "opendde"}:
            _cueq(torch, dtype, backend)
        elif backend == "pxdesign":
            if binding is None:
                raise ValueError("PXDesign fused probe requires a frozen extension")
            extension = runpy.run_path(
                str(HERE.parents[2] / "tools/design/pxdesign/_pxdesign_layernorm.py")
            )
            extension["load"](json.loads(binding.read_text(encoding="utf-8")))
            if dtype != torch.float32:
                _pxdesign(torch, torch.float32)
            _pxdesign(torch, dtype)
        elif backend.startswith("esmfold2"):
            _esm(torch, dtype)
        else:
            raise ValueError(f"No optional primitive smoke for {backend}")


# The OpenDDE-Kernel smoke compiles Triton kernels and times members, slowly on a cold cache.
PROBE_TIMEOUT_SECONDS = {"opendde_kernel": 1800}

# How a library names a CUDA kernel launch that cannot run: PTX that the driver does not
# support or cannot compile, no device code for the GPU, or no device function. A launch is
# asynchronous and some drivers report success from the following synchronize, so a smoke
# can exit 0 after one of these.
LAUNCH_ERRORS = re.compile(
    r"unsupported PTX version"
    r"|PTX was compiled with an unsupported toolchain"
    r"|no kernel image is available"
    r"|invalid device function"
    r"|PTX JIT (?:compilation failed|compilation was disabled|compiler library not found)"
    r"|cudaError(?:UnsupportedPtxVersion|NoKernelImageForDevice|InvalidDeviceFunction"
    r"|InvalidPtx|JitCompilerNotFound|JitCompilationDisabled)"
    r"|CUDA_ERROR_(?:UNSUPPORTED_PTX_VERSION|NO_BINARY_FOR_GPU|INVALID_PTX"
    r"|JIT_COMPILER_NOT_FOUND|JIT_COMPILATION_DISABLED)",
    re.IGNORECASE,
)


def _claimed_device_note() -> str:
    """Name the likely cause of a probe failure when this process already holds the GPU."""
    # Only a framework that is already imported is asked, so nothing here claims a device.
    cuda = getattr(sys.modules.get("torch"), "cuda", None)
    if not getattr(cuda, "is_initialized", lambda: False)():
        return ""
    return (
        " (this process had already initialized CUDA, so on an exclusive-process GPU no"
        " probe can open the device; a resident wrapper must export prepare_kernels so"
        " that the probes run before the model claims it)"
    )


def _isolated_device() -> dict[str, Any]:
    """Let the inspecting interpreter release its CUDA context before any probe."""
    result = subprocess.run(
        [sys.executable, "-P", "-B", str(HERE), "device"],
        capture_output=True, text=True, timeout=60,
    )
    if result.returncode:
        error = result.stderr.strip() or "CUDA device inspection failed"
        raise RuntimeError(error + _claimed_device_note())
    return json.loads(result.stdout)


def _isolated_probe(
    backend: str, dtype: str, uuid: str, binding: Path | None = None, route: str | None = None
) -> str | None:
    """Run one smoke in its own process; return None when it passed, otherwise its error."""
    command = [sys.executable, "-P", "-B", str(HERE), "probe", backend, dtype, "--device-uuid", uuid]
    if binding is not None:
        command.extend(["--pxdesign-layernorm", str(binding)])
    if route is not None:
        command.extend(["--route", route])
    try:
        result = subprocess.run(
            command,
            timeout=PROBE_TIMEOUT_SECONDS.get(route or "", 300),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        return str(error)
    if result.returncode != 0:
        return result.stdout or f"Exit {result.returncode}"
    named = [line for line in result.stdout.splitlines() if LAUNCH_ERRORS.search(line)]
    if named:
        return "\n".join(["The smoke exited 0, but its output names a CUDA launch error:", *named])
    return None


def decision(
    backend: str, dtype: str, receipt: Path, context: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Record isolated reference and optional execution on the allocated GPU.

    ``context`` carries request facts a route depends on, such as the model name.
    """
    if dtype not in {"bf16", "fp32"}:
        raise ValueError(f"Unsupported native precision: {dtype!r}")
    device = _isolated_device()
    cc = tuple(device["cc"])
    binding_path = receipt.with_name("pxdesign-layernorm-binding.json")
    binding = (
        json.loads(binding_path.read_text(encoding="utf-8"))
        if backend == "pxdesign" and binding_path.is_file()
        else None
    )
    context = {**(context or {}), "pxdesign_layernorm_bound": binding is not None}
    errors = {}
    reference_error = _isolated_probe("reference", "fp32", device["uuid"])
    if reference_error is not None:
        errors["reference"] = reference_error
    route = None
    attempts: list[dict[str, Any]] = []
    if reference_error is None:
        route, attempts = select_route(
            "auto",
            cc,
            dtype,
            routes(backend),
            lambda name: _isolated_probe(
                backend, dtype, device["uuid"], binding_path if binding is not None else None, name
            ),
            context,
        )
        errors.update(
            (item["route"], item["error"]) for item in attempts if "error" in item
        )
    selected = None if route is None else "reference" if route == "reference" else "fused"
    result = {
        "requested_kernel_policy": "auto",
        "selected_kernel_backend": selected,
        "selected_route": route,
        "route_attempts": attempts,
        "requested_dtype": dtype,
        "device": device,
        "probe_errors": errors,
        "reference_smoke_ok": reference_error is None,
        "optional_path_applicable": bool(routes(backend)),
        "selected_dtype": "fp32"
        if cc[0] == 7
        and (
            backend in {"boltz", "boltzgen", "pxdesign", "protenix", "opendde", "rfd4"}
            or backend.startswith("esmfold2")
        )
        else dtype,
    }
    if binding is not None:
        result["pxdesign_fast_layernorm"] = binding
    with receipt.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")
    if selected is None:
        raise RuntimeError(
            f"CUDA reference smoke failed. See {receipt}{_claimed_device_note()}"
        )
    return result


def shell_selection(
    backend: str, dtype: str, out: Path, *, standalone: bool = False
) -> str:
    """Read the decision from the vendor interpreter, after setting its environment."""
    setup = []
    if standalone:
        template = shlex.quote(str(out.resolve() / f".protrelay-{backend}.XXXXXXXX"))
        setup = [
            f'RR_EVIDENCE="$(mktemp -d {template})" || exit $?',
            'RR_SELECTION="$RR_EVIDENCE/kernel-selection.json"',
        ]
        receipt = '"$RR_SELECTION"'
    else:
        receipt = shlex.quote(str(out.resolve() / "kernel-selection.json"))
    command = shlex.join(["python", "-P", "-B", str(HERE), "decide", backend, dtype])
    query = shlex.quote(
        'import json,sys; print(json.load(open(sys.argv[1]))["selected_dtype"])'
    )
    return "\n".join(
        [
            *setup,
            f'RR_KERNEL="$({command} {receipt})" || exit $?',
            f'RR_DTYPE="$(python -c {query} {receipt})" || exit $?',
        ]
    )


def prepare_resident_kernels(request: dict[str, Any]) -> dict[str, Any] | None:
    if request.get("use_kernels") == "auto":
        return resident_decision(request)
    return None


def resident_decision(request: dict[str, Any]) -> dict[str, Any]:
    """Resolve once per new resident CUDA process."""
    dtype = request["settings"].get("dtype", "bf16")
    model = request.get("model")
    context = {"model_name": model.get("name")} if isinstance(model, dict) else {}
    return decision(
        request["backend"],
        dtype,
        Path(request["out"]).parent / "kernel-selection.json",
        context,
    )


def require_selected_dtype(selection: dict[str, Any], requested: str) -> None:
    """Refuse a request whose dtype the allocated device does not run, and name the one it does."""
    selected = selection["selected_dtype"]
    if selected != requested:
        cc = ".".join(map(str, selection["device"]["cc"]))
        raise ValueError(
            f"The allocated device (compute capability {cc}) runs this model in {selected}, "
            f"but the request asks for {requested}; request dtype {selected} for this device"
        )


def forced_route(request: dict[str, Any]) -> str:
    """The route ``use_kernels=True`` takes on the visible device: the first eligible one."""
    import torch

    cc = tuple(torch.cuda.get_device_capability(0))
    model = request.get("model")
    context = {"model_name": model.get("name")} if isinstance(model, dict) else {}
    route, _ = select_route(
        "true",
        cc,
        request["settings"].get("dtype", "bf16"),
        routes(request["backend"]),
        lambda name: None,
        context,
    )
    return route


def verify_device(selection: dict[str, Any]) -> None:
    """Recheck the selected GPU in the native process before consuming a decision."""
    import torch

    if selection["device"] != allocated_device(torch):
        raise RuntimeError("Native CUDA device differs from its kernel selection")


def bind_resident_selection(selection: dict[str, Any], output: Path) -> None:
    """Keep one decision receipt per task and refuse a changed CUDA device."""
    verify_device(selection)
    receipt = output.parent / "kernel-selection.json"
    if receipt.exists():
        if json.loads(receipt.read_text(encoding="utf-8")) != selection:
            raise ValueError("Resident task already has a different kernel selection")
        return
    with receipt.open("x", encoding="utf-8") as handle:
        json.dump(selection, handle, indent=2, sort_keys=True)
        handle.write("\n")


def main() -> None:
    if sys.argv[1:] == ["device"]:
        import torch

        print(json.dumps(allocated_device(torch)))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("decide", "probe"))
    parser.add_argument("backend")
    parser.add_argument("dtype", choices=("bf16", "fp32"))
    parser.add_argument("receipt", nargs="?", type=Path)
    parser.add_argument("--pxdesign-layernorm", type=Path)
    parser.add_argument("--route")
    parser.add_argument("--device-uuid")
    args = parser.parse_args()
    if args.pxdesign_layernorm is not None and (args.action, args.backend) != (
        "probe",
        "pxdesign",
    ):
        parser.error("A PXDesign extension requires the PXDesign probe")
    if args.route is not None and args.action != "probe":
        parser.error("A route is probed, not decided")
    if args.action == "probe":
        if args.device_uuid:
            import torch

            if allocated_device(torch)["uuid"] != args.device_uuid:
                raise RuntimeError("Probe CUDA device differs from its kernel selection")
        probe(args.backend, args.dtype, args.pxdesign_layernorm, args.route)
    else:
        if args.receipt is None:
            parser.error("A decision receipt path is required")
        result = decision(args.backend, args.dtype, args.receipt)
        print(result["selected_kernel_backend"])


if __name__ == "__main__":
    main()

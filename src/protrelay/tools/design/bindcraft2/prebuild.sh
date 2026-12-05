# shellcheck shell=bash
#
# BindCraft2 image check, the --prebuild file of its tool image build. It needs no GPU.
#
# cuEquivariance triangle updates are Triton kernels that are compiled at run time, and
# cuequivariance-jax imports Triton without declaring it. An image that lacks Triton, or
# whose compiler cannot emit device code for a served architecture, still imports, and a
# run then leaves that route without failing. This check fails the build instead: it traces
# one triangle update and its gradient, compiles each Triton kernel that they call for every
# served architecture and assembles the PTX to device code with each ptxas of the image.
set -euo pipefail

CUDA_VISIBLE_DEVICES='' python -I -B - <<'PY'
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from functools import partial
from pathlib import Path

# The compute capabilities of at least 8.0 that jobs are submitted to.
TARGETS = (80, 86, 89, 90)


def refuse(reason):
    sys.exit(f"bindcraft2 image check: {reason}")


import triton  # noqa: F401 - the undeclared dependency, named by its own import error

import cuequivariance_jax
import jax
import jax.numpy as jnp
from cuequivariance_jax.triangle import _layer_norm_transpose as norm
from cuequivariance_jax.triangle import _sigmoid_gated_dual_gemm as gemm
from cuequivariance_jax.triangle import triton_utils
from jax._src.lib import gpu_triton

if not (norm.HAS_TRITON and gemm.HAS_TRITON):
    refuse("cuEquivariance cannot import its Triton kernels")
if not hasattr(gpu_triton, "TritonKernel"):
    refuse("the JAX CUDA plugin provides no Triton kernel calls")

# XLA assembles the kernels at run time with the first ptxas on PATH, then with one of the
# CUDA toolkit or of the nvidia-cuda-nvcc wheel (cuda12 and cuda13 layouts).
wheels = Path(sysconfig.get_path("purelib"), "nvidia")
found = (
    shutil.which("ptxas"),
    "/usr/local/cuda/bin/ptxas",
    wheels / "cuda_nvcc/bin/ptxas",
    wheels / "cu13/bin/ptxas",
)
assemblers = list(dict.fromkeys(str(Path(p).resolve()) for p in found if p and Path(p).is_file()))
if not assemblers:
    refuse("the image has no ptxas")

# The Triton kernel behind each primitive of the update.
KERNELS = {
    norm.layer_norm_fwd_p: norm._layer_norm_forward_impl,
    norm.layer_norm_bwd_p: norm._layer_norm_backward_impl,
    gemm.sigmoid_gated_dual_gemm_fwd_p: gemm.fused_sigmoid_gated_dual_gemm_forward_kernel_wrapper,
    gemm.sigmoid_gated_dual_gemm_bwd_p: (
        gemm.fused_sigmoid_gated_dual_gemm_backward_pregemm_kernel_wrapper
    ),
}

# One update with the arguments that BindCraft2 passes: bfloat16 activations and weights, a
# float32 pair mask and every bias. cuEquivariance computes sequences of up to 100 residues
# in plain JAX.
LENGTH, CHANNELS = 128, 128


def array(*shape):
    return jax.ShapeDtypeStruct(shape, jnp.bfloat16)


vector, doubled = array(CHANNELS), array(2 * CHANNELS)
square, wide = array(CHANNELS, CHANNELS), array(2 * CHANNELS, CHANNELS)
weights = dict(
    norm_in_weight=vector,
    norm_in_bias=vector,
    p_in_weight=wide,
    p_in_bias=doubled,
    g_in_weight=wide,
    g_in_bias=doubled,
    norm_out_weight=vector,
    norm_out_bias=vector,
    p_out_weight=square,
    p_out_bias=vector,
    g_out_weight=square,
    g_out_bias=vector,
)


def gradient(pair, mask, weights):
    def update(pair, weights):
        return cuequivariance_jax.triangle_multiplicative_update(
            pair, direction="outgoing", mask=mask, **weights
        )

    out, pull = jax.vjp(update, pair, weights)
    return pull(out)


# Tracing is independent of the platform, so it reaches every kernel call on the CPU.
pair = array(LENGTH, LENGTH, CHANNELS)
mask = jax.ShapeDtypeStruct((LENGTH, LENGTH), jnp.float32)
traced = jax.make_jaxpr(gradient)(pair, mask, weights).jaxpr
steps = [e for e in traced.eqns if e.primitive in KERNELS]
# Two normalizations and two gated projections, each forward and backward.
if len(steps) != 8 or any(step.params["fallback"] for step in steps):
    refuse(f"expected 8 Triton kernels in one triangle update, traced {len(steps)}")

# Keep the compiler's own result, which carries the PTX and the device code.
results = []
compile_kernel = triton_utils.tc.compile


def record(*args, **kwargs):
    results.append(compile_kernel(*args, **kwargs))
    return results[-1]


triton_utils.tc.compile = record

with tempfile.TemporaryDirectory(prefix="bindcraft2-image-check-") as scratch:
    ptx, cubin = Path(scratch, "kernel.ptx"), Path(scratch, "kernel.cubin")
    for step in steps:
        options = {key: value for key, value in step.params.items() if key != "fallback"}
        shapes = [jax.ShapeDtypeStruct(v.aval.shape, v.aval.dtype) for v in step.invars]
        inner = jax.make_jaxpr(partial(KERNELS[step.primitive], **options))(*shapes).jaxpr
        calls = [e for e in inner.eqns if e.primitive.name == "triton_kernel_call"]
        if len(calls) != 1:
            refuse(f"{step.primitive.name} holds {len(calls)} Triton kernel calls, not one")
        (call,) = calls
        kernel, constants = call.params["kernel"], dict(call.params["constexprs"])
        names = [name for name in kernel.arg_names if name not in constants]
        operands = [value.aval for value in (*call.invars, *call.outvars)]
        signature = {
            name: triton_utils._get_triton_dtype(operand)
            for name, operand in zip(names, operands, strict=True)
        }
        for target in TARGETS:
            results.clear()
            triton_utils._compile_triton(
                kernel,
                signature,
                constants,
                call.params["num_warps"],
                call.params["num_stages"],
                target,
                call.params["enable_fp_fusion"],
            )
            # jaxlib assembles for the accelerated variant of the architecture from 9.0 on.
            arch = f"sm_{target}a" if target >= 90 else f"sm_{target}"
            if not results or not results[-1].asm.get("cubin", b"").startswith(b"\x7fELF"):
                refuse(f"{kernel.__name__} produced no device code for {arch}")
            ptx.write_text(results[-1].asm["ptx"])
            for assembler in assemblers:
                done = subprocess.run(
                    [assembler, "--machine", "64", "--gpu-name", arch,
                     "--output-file", str(cubin), str(ptx)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if done.returncode:
                    refuse(
                        f"{assembler} cannot assemble {kernel.__name__} for {arch}: "
                        f"{done.stderr.strip()}"
                    )

print(
    f"bindcraft2 image check: {len(steps)} cuEquivariance Triton kernels have device code "
    f"for {', '.join(f'sm_{t}' for t in TARGETS)} ({', '.join(assemblers)})"
)
PY

#!/bin/bash
# Gate of a PyTorch tool image built from a cuda12 resolution, BoltzGen's or ESMFold2's, run in
# the image build as its --prebuild script. A cuda12.8 image does not pass it: PyTorch built for
# CUDA 12.8 carries no sm_70.
#
# It fails the build unless PyTorch and the CUDA libraries it calls for matrix products,
# convolutions, attention and decompositions carry device code (cubins, not PTX) for every GPU
# class the image is submitted to, and unless the NVRTC library that PyTorch loads compiles
# device code for each of them, which the kernels PyTorch compiles at run time need.
# It reads the installation of the `python` on PATH with the cuobjdump that its Triton ships,
# writes nothing and needs no GPU.
set -euo pipefail

python -I -B - <<'PYTHON'
import ctypes
import re
import subprocess
import sys
from pathlib import Path

# Compute capabilities of the GPUs the image is submitted to, and the device each stands for.
CLASSES = {"7.0": "sm_70", "8.0": "sm_80", "8.6": "sm_86", "8.9": "sm_89", "9.0": "sm_90"}
# Libraries, relative to site-packages, whose precompiled kernels PyTorch launches.
LIBRARIES = (
    "torch/lib/libtorch_cuda.so",
    "torch/lib/libtorch_cuda_linalg.so",
    "nvidia/cublas/lib/libcublas.so.12",
    "nvidia/cublas/lib/libcublasLt.so.12",
    "nvidia/cudnn/lib/libcudnn_ops.so.9",
    "nvidia/cusolver/lib/libcusolver.so.11",
)
# PyTorch requires Triton, so the lock pins this disassembler with everything it reads.
CUOBJDUMP = "triton/backends/nvidia/bin/cuobjdump"


def refuse(reason):
    sys.exit(f"protrelay image gate: {reason}")


def unserved(arches):
    """The classes that arches leaves out: sm_XZ serves X.Y for Z <= Y, sm_XZa serves X.Z."""
    found = [match for match in (re.fullmatch(r"sm_(\d+)(\d)([af]?)", a) for a in arches) if match]
    missing = []
    for capability in CLASSES:
        major, minor = map(int, capability.split("."))
        if not any(
            int(arch[1]) == major
            and (int(arch[2]) == minor or (arch[3] != "a" and int(arch[2]) < minor))
            for arch in found
        ):
            missing.append(capability)
    return missing


def require(name, arches):
    missing = unserved(arches)
    if missing:
        carried = " ".join(sorted(set(arches))) or "none"
        refuse(
            f"{name} has no device code for compute capability {', '.join(missing)} "
            f"(it carries {carried})"
        )


def cubins(cuobjdump, library):
    """The architectures of the device code (not PTX) embedded in one library."""
    try:
        listed = subprocess.run(
            [cuobjdump, "--list-elf", str(library)], capture_output=True, text=True, check=False
        )
    except OSError as error:
        refuse(f"cannot run {cuobjdump}: {error}")
    if listed.returncode:
        refuse(f"{cuobjdump} failed on {library}: {listed.stderr.strip()}")
    return re.findall(r"\.(sm_\d+[af]?)\.cubin", listed.stdout)


def compile_with_nvrtc(arch):
    """Compile a kernel to device code with the NVRTC that PyTorch loaded."""
    try:
        nvrtc = ctypes.CDLL("libnvrtc.so.12")
    except OSError as error:
        refuse(f"cannot load libnvrtc.so.12: {error}")
    nvrtc.nvrtcGetErrorString.restype = ctypes.c_char_p
    program = ctypes.c_void_p()
    source = b'extern "C" __global__ void gate(float *x) { x[0] *= 2.0f; }'
    options = (ctypes.c_char_p * 1)(f"--gpu-architecture={arch}".encode())
    size = ctypes.c_size_t()
    status = nvrtc.nvrtcCreateProgram(ctypes.byref(program), source, b"gate.cu", 0, None, None)
    status = status or nvrtc.nvrtcCompileProgram(program, 1, options)
    status = status or nvrtc.nvrtcGetCUBINSize(program, ctypes.byref(size))
    if status or not size.value:
        reason = nvrtc.nvrtcGetErrorString(status).decode()
        log_size = ctypes.c_size_t()
        nvrtc.nvrtcGetProgramLogSize(program, ctypes.byref(log_size))
        log = ctypes.create_string_buffer(log_size.value or 1)
        nvrtc.nvrtcGetProgramLog(program, log)
        refuse(f"NVRTC cannot compile for {arch}: {reason} {log.value.decode().strip()}")


def main():
    import torch

    require(f"torch {torch.__version__}", (torch._C._cuda_getArchFlags() or "").split())
    site = Path(torch.__file__).resolve().parents[1]
    cuobjdump = site / CUOBJDUMP
    for relative in LIBRARIES:
        if not (site / relative).is_file():
            refuse(f"{relative} is not installed under {site}")
        require(relative, cubins(cuobjdump, site / relative))
    for arch in CLASSES.values():
        compile_with_nvrtc(arch)
    print(
        f"protrelay image gate: torch {torch.__version__} serves compute capability "
        f"{', '.join(CLASSES)}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
PYTHON

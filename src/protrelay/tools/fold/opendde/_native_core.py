"""Require OpenDDE-Kernel's CUDA core to be the one built for this PyTorch.

The published wheel holds a core for one CUDA runtime. The kernel's loader returns that core
even when it was built for another runtime, and returns a cached build when it finds one. A
run takes the core that its installation holds: the published one, or in a CUDA 12
environment the one that the packaged ``prebuild.sh`` built.

The check resolves paths and reads files; it loads no library. It runs in the vendor
interpreter, which cannot import ProtRelay, so it imports torch and opendde_kernel only.
The attention members are not checked here: the kernel smoke runs them and refuses to
compile one.
"""

from __future__ import annotations

import json
from pathlib import Path

CORE_LIBRARY = "lifernel_cuda.so"


def _refuse(reason: str) -> None:
    raise RuntimeError(
        f"OpenDDE-Kernel cannot serve this environment: {reason}. A CUDA 12 environment "
        "gets its core from protrelay/tools/fold/opendde/prebuild.sh"
    )


def require_packaged_core() -> Path:
    """Return the core that a run loads, or raise ``RuntimeError``.

    The loader must resolve the packaged core, and the packaged ``native_abi.json`` must
    record the CUDA runtime of this PyTorch.
    """
    import torch
    from opendde_kernel.ops import cuda_library

    package = Path(cuda_library.__file__).resolve().parents[1]
    core = (package / "lib" / CORE_LIBRARY).resolve()
    resolved = cuda_library.cuda_library_path()
    if resolved != core:
        _refuse(f"it would load the core {resolved}, not the packaged {core}")
    if not core.is_file():
        _refuse(f"the packaged core {core} is missing")
    abi = package / "native_abi.json"
    built_for = json.loads(abi.read_text()).get("cuda_runtime") if abi.is_file() else None
    runtime = torch.version.cuda
    if built_for != runtime:
        _refuse(
            f"the packaged core is built for CUDA {built_for}, and PyTorch "
            f"{torch.__version__} for CUDA {runtime}"
        )
    return core

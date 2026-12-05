"""Require OpenDDE-Kernel's CUDA objects to be the ones built for this PyTorch.

The published wheel holds a core for one CUDA runtime. The kernel's loader returns that core
even when it was built for another runtime, returns a cached build when it finds one, and
compiles the sm80 member when the packaged object is missing. A CUDA 12 environment holds
the objects that the packaged ``prebuild.sh`` built, and no other object may serve it.

The check resolves paths and reads files; it loads no library. It runs in the vendor
interpreter, which cannot import ProtRelay, so it imports torch and opendde_kernel only.
"""

from __future__ import annotations

import json
from pathlib import Path

CORE_LIBRARY = "lifernel_cuda.so"
# The attention member that is a compiled extension, by compute capability. The sm90 member
# is Gluon, which Triton compiles.
MEMBER_LIBRARIES = {(8, 0): "triattn_sm80_ext_32.so"}


def _refuse(reason: str) -> None:
    raise RuntimeError(
        f"OpenDDE-Kernel cannot serve this environment: {reason}. A CUDA 12 environment "
        "gets these objects from protrelay/tools/fold/opendde/prebuild.sh"
    )


def require_packaged_objects(capability: tuple[int, int]) -> Path:
    """Return the core that a run on a device of ``capability`` loads, or raise.

    The loader must resolve the packaged core, and the packaged ``native_abi.json`` must
    record the CUDA runtime of this PyTorch. In a CUDA 12 environment the packaged member of
    the device must exist as well. A CUDA 13 environment holds the published wheel, which
    compiles a member that it does not carry.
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
    member = MEMBER_LIBRARIES.get(tuple(capability))
    if member and str(runtime).startswith("12.") and not (package / "lib" / member).is_file():
        _refuse(f"{package / 'lib' / member} is missing, so a run would compile it")
    return core

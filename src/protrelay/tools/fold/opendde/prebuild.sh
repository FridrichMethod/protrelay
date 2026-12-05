#!/bin/bash
# Build OpenDDE-Kernel's CUDA objects into the installed opendde_kernel package, so that no
# job compiles them: the CUDA core for compute capability 8.0 and 9.0 and the native sm80
# triangle-attention member (the sm90 member is Gluon, which Triton compiles on its first use).
# Both hold device code (SASS) only, never PTX that the driver would have to compile.
#
# Run it with the environment's bin directory first on PATH, as
# `protrelay container build-script opendde --prebuild THIS_FILE` does; no GPU is needed. It
# needs a CUDA 12 toolkit with nvcc and cuobjdump at CUDA_HOME (default /usr/local/cuda), a
# c++ compiler and ninja. The objects are built and checked in a temporary directory and
# installed only when every check passes; OpenDDE-Kernel's own loaders then load the
# installed ones back.
set -euo pipefail

fail() {
    printf 'opendde prebuild: %s\n' "$1" >&2
    exit 1
}

export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
python=$(command -v python) || fail "no python on PATH"
[[ -x $CUDA_HOME/bin/nvcc ]] || fail "no nvcc at $CUDA_HOME/bin/nvcc"
[[ -x $CUDA_HOME/bin/cuobjdump ]] || fail "no cuobjdump at $CUDA_HOME/bin/cuobjdump"
command -v ninja >/dev/null || fail "no ninja on PATH"
command -v c++ >/dev/null || fail "no c++ compiler on PATH"

exec "$python" -I -B - <<'PYTHON'
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# The compute capabilities of OpenDDE-Kernel's native members: sm80 (8.0) and sm90 (9.0).
ARCHES = "8.0;9.0"
CORE, MEMBER = "lifernel_cuda.so", "triattn_sm80_ext_32.so"
DEVICE_CODE = {CORE: ["sm_80", "sm_90"], MEMBER: ["sm_80"]}
# The operators OpenDDE-Kernel's inference preflight requires of the core.
CORE_OPS = (
    "channel_major_layer_norm_forward",
    "pair_transition_packed_swiglu",
    "softmax_backward_fused",
)
# The functions of the sm80 member that its Python module calls.
MEMBER_API = ("fwd", "stage_bias", "stage_mask", "geometry", "fix_elems", "dense_stride", "dims")

# Loads the installed objects through OpenDDE-Kernel's own loaders, in a process of its own.
# The sm80 loader asks the allocated GPU for its capability; the build has none, so the
# process answers 8.0, the one capability that member serves.
LOAD = """
import json, sys
import torch
from opendde_kernel.ops.cuda_library import load_cuda_library
from opendde_kernel.runtime import architecture
from opendde_kernel._vendor.flashpairformer_sm80 import triattn_sm80

core_ops, member_api = sys.argv[1].split(","), sys.argv[2].split(",")
core = load_cuda_library()
architecture.current_attention_target = (
    lambda device=None: architecture.attention_target((8, 0))
)
member = triattn_sm80._build()
print(json.dumps({
    "core": str(core),
    "core_missing": [op for op in core_ops if not hasattr(torch.ops.lifernel, op)],
    "member": str(member.__file__),
    "member_missing": [name for name in member_api if not hasattr(member, name)],
    "dims": list(member.dims()) if hasattr(member, "dims") else None,
}))
"""


def fail(message):
    sys.exit(f"opendde prebuild: {message}")


def objects_of(cuobjdump, path, flag):
    """The architectures that ``cuobjdump flag`` lists for ``path``, one per object."""
    command = [cuobjdump, flag, str(path)]
    listed = subprocess.run(command, check=False, capture_output=True, text=True)
    if listed.returncode != 0:
        fail(f"cuobjdump {flag} failed on {path.name}: {listed.stderr.strip()}")
    return re.findall(r"\.(sm_\d+[a-z]*)\.(?:cubin|ptx)\s*$", listed.stdout, re.MULTILINE)


def check_device_code(cuobjdump, path):
    """Require ``path`` to hold SASS for exactly its architectures and no PTX."""
    ptx = objects_of(cuobjdump, path, "--list-ptx")
    if ptx:
        fail(f"{path.name} holds PTX ({' '.join(sorted(set(ptx)))}); build device code only")
    elf = objects_of(cuobjdump, path, "--list-elf")
    wanted = DEVICE_CODE[path.name]
    if sorted(set(elf)) != wanted:
        fail(
            f"{path.name} holds device code for {' '.join(sorted(set(elf))) or 'nothing'}, "
            f"not for {' '.join(wanted)}"
        )
    counts = [elf.count(arch) for arch in wanted]
    if len(set(counts)) != 1:
        listed = " and ".join(f"{count} {arch}" for count, arch in zip(counts, wanted))
        fail(f"{path.name} holds {listed} objects; every object needs each architecture")
    return len(elf)


def install(source, target):
    """Replace ``target`` in one rename, so that no other link to its old file changes."""
    partial = target.with_name(target.name + ".partial")
    shutil.copyfile(source, partial)
    partial.chmod(0o755 if target.suffix == ".so" else 0o644)
    os.replace(partial, target)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    cuda_home = Path(os.environ["CUDA_HOME"])
    cuobjdump = str(cuda_home / "bin" / "cuobjdump")
    command = [str(cuda_home / "bin" / "nvcc"), "--version"]
    release = subprocess.run(command, check=False, capture_output=True, text=True)
    found = re.search(r"release (\d+)\.(\d+)", release.stdout)
    if release.returncode != 0 or found is None:
        fail(f"cannot read the release of {cuda_home}/bin/nvcc")
    if found[1] != "12":
        fail(f"nvcc is release {found[1]}.{found[2]}, not CUDA 12")

    import torch

    if not str(torch.version.cuda).startswith("12."):
        fail(f"torch {torch.__version__} is built for CUDA {torch.version.cuda}, not CUDA 12")
    # The compiled architectures; torch.cuda.get_arch_list() is empty without a GPU.
    compiled = torch._C._cuda_getArchFlags().split()
    for arch in DEVICE_CODE[CORE]:
        if arch not in compiled:
            fail(f"torch {torch.__version__} has no {arch} code: {' '.join(compiled)}")
    spec = importlib.util.find_spec("opendde_kernel")
    if spec is None or spec.origin is None:
        fail("the environment has no opendde_kernel; resolve the checkout's gpu extra")
    package = Path(spec.origin).resolve().parent

    from opendde_kernel.native_build import build_cuda_core, build_matching_attention_members

    # OpenDDE-Kernel's own limit; the allocation may hold fewer processors.
    jobs = min(len(os.sched_getaffinity(0)), 8)
    with tempfile.TemporaryDirectory(prefix="opendde-prebuild-") as scratch:
        stage = Path(scratch) / "objects"
        stage.mkdir()
        _, contract = build_cuda_core(output=stage / CORE, arches=ARCHES, max_jobs=jobs)
        built = build_matching_attention_members(output_dir=stage, arches=ARCHES, max_jobs=jobs)
        if [path.name for path in built] != [MEMBER]:
            fail(f"the attention members built are {[p.name for p in built]}, not {MEMBER}")
        objects = {
            name: {"device_code_objects": check_device_code(cuobjdump, stage / name)}
            for name in (CORE, MEMBER)
        }
        expected = {
            "torch": str(torch.__version__),
            "cuda_runtime": str(torch.version.cuda),
            "gpu_arches": ARCHES.split(";"),
            "ptx_arches": [],
            "core_sha256": digest(stage / CORE),
        }
        differing = sorted(key for key, value in expected.items() if contract.get(key) != value)
        if differing or not str(contract.get("cuda_build_toolkit")).startswith("12."):
            fail(f"the build contract differs from the build: {json.dumps(contract)}")
        (stage / "native_abi.json").write_text(
            json.dumps(contract, indent=2, sort_keys=True) + "\n"
        )

        library = package / "lib"
        library.mkdir(exist_ok=True)
        for name, record in objects.items():
            install(stage / name, library / name)
            record["sha256"] = digest(library / name)
        install(stage / "native_abi.json", package / "native_abi.json")

        # A run must find these files: no override, no cache and no compiler fallback.
        empty = Path(scratch) / "empty"
        environment = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith(("OPENDDE_KERNEL_", "LIFERNEL_", "TRIATTN_"))
        }
        environment.update(
            OPENDDE_KERNEL_AUTO_BUILD="0",
            TRIATTN_SM80_DIMS="32",
            XDG_CACHE_HOME=str(empty),
            TORCH_EXTENSIONS_DIR=str(empty),
        )
        command = [sys.executable, "-I", "-B", "-c", LOAD]
        command += [",".join(CORE_OPS), ",".join(MEMBER_API)]
        loaded = subprocess.run(
            command, env=environment, check=False, capture_output=True, text=True
        )
        if loaded.returncode != 0:
            fail(f"the installed objects do not load: {loaded.stderr.strip()}")
        report = json.loads(loaded.stdout.splitlines()[-1])
        if Path(report["core"]) != library / CORE:
            fail(f"a run loads the core {report['core']}, not {library / CORE}")
        if report["core_missing"]:
            fail(f"the installed core exports no {', '.join(report['core_missing'])}")
        if Path(report["member"]) != library / MEMBER:
            fail(f"a run loads the member {report['member']}, not {library / MEMBER}")
        if report["member_missing"]:
            fail(f"the installed sm80 member exports no {', '.join(report['member_missing'])}")
        if report["dims"] != [32]:
            fail(f"the installed sm80 member serves head dims {report['dims']}, not [32]")

    print(json.dumps({"package": str(package), "arches": ARCHES, "objects": objects}))


main()
PYTHON

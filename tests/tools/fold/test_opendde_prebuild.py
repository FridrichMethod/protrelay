"""The OpenDDE-Kernel prebuild file installs device code only, or fails without installing.

The script runs against a throwaway virtual environment whose ``torch`` and ``opendde_kernel``
are stand-ins, with a stand-in CUDA toolkit: each "built" object is a JSON file naming the
device code it holds, which the stand-in ``cuobjdump`` lists. Fixture evidence: nothing is
compiled and no CUDA library is loaded.
"""

import json
import subprocess
import sys
import venv
from importlib.resources import files
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = files("protrelay.tools.fold.opendde") / "prebuild.sh"
CORE_OPS = [
    "channel_major_layer_norm_forward",
    "pair_transition_packed_swiglu",
    "softmax_backward_fused",
]
MEMBER_API = ["fwd", "stage_bias", "stage_mask", "geometry", "fix_elems", "dense_stride", "dims"]

# torch: the build's CUDA release and architecture list come from state.json; a library that
# starts with "{" loads as the JSON description of a stand-in object.
FAKE_TORCH = """
import importlib.machinery, json, types
from pathlib import Path

STATE = json.loads((Path(__file__).parent / "state.json").read_text())
__version__ = STATE["torch"]
version = types.SimpleNamespace(cuda=STATE["cuda"])
_C = types.SimpleNamespace(_cuda_getArchFlags=lambda: STATE["arch_flags"])
ops = types.SimpleNamespace(lifernel=types.SimpleNamespace())


def load_library(path):
    for name in json.loads(Path(path).read_text())["ops"]:
        setattr(ops.lifernel, name, True)


ops.load_library = load_library
_create = importlib.machinery.ExtensionFileLoader.create_module
_exec = importlib.machinery.ExtensionFileLoader.exec_module


def _create_module(self, spec):
    data = Path(spec.origin).read_bytes()
    if not data.startswith(b"{"):
        return _create(self, spec)
    described = json.loads(data)
    module = types.ModuleType(spec.name)
    module.__stand_in__ = True
    for name in described["api"]:
        setattr(module, name, (lambda: described["dims"]) if name == "dims" else (lambda *a: None))
    return module




def _exec_module(self, module):
    if not getattr(module, "__stand_in__", False):
        _exec(self, module)


importlib.machinery.ExtensionFileLoader.create_module = _create_module
importlib.machinery.ExtensionFileLoader.exec_module = _exec_module
"""

# native_build: writes the objects that state.json describes and records its calls.
FAKE_BUILD = """
import hashlib, json
from pathlib import Path

import torch


def _log(entry):
    with (Path(torch.__file__).parent / "calls.jsonl").open("a") as log:
        log.write(json.dumps(entry) + "\\n")


def build_cuda_core(*, output, arches=None, max_jobs=None, **_):
    _log({"core": arches, "jobs": max_jobs})
    output.write_text(json.dumps(torch.STATE["core"]))
    clean = sorted(piece for piece in arches.split(";"))
    return output, {
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_build_toolkit": "12.9",
        "gpu_arches": clean,
        "ptx_arches": [],
        "core_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    }


def build_matching_attention_members(*, output_dir, arches=None, max_jobs=None, **_):
    _log({"member": arches, "jobs": max_jobs})
    target = output_dir / "triattn_sm80_ext_32.so"
    target.write_text(json.dumps(torch.STATE["member"]))
    return [target]
"""

FAKE_LOADER = """
from pathlib import Path

import torch


def load_cuda_library():
    path = Path(__file__).resolve().parents[1] / "lib" / "lifernel_cuda.so"
    torch.ops.load_library(str(path))
    return path
"""

# The sm80 member's loader: it asks the allocated GPU for its capability and takes the
# packaged object for D=32, as OpenDDE-Kernel's does.
FAKE_MEMBER_LOADER = """
import importlib.util, os, types
from pathlib import Path

import torch


def _build():
    from opendde_kernel.runtime.architecture import current_attention_target

    target = current_attention_target()
    if torch.STATE.get("compiles") or os.environ.get("TRIATTN_SM80_DIMS") != "32":
        names = {name: None for name in torch.STATE["member"]["api"] if name != "dims"}
        return types.SimpleNamespace(
            __file__="/cache/compiled.so", dims=lambda: [32], **names
        )
    packaged = Path(__file__).resolve().parents[2] / "lib" / f"triattn_{target.tag}_ext_32.so"
    spec = importlib.util.spec_from_file_location(packaged.stem, packaged)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
"""

FAKE_ARCHITECTURE = """
import types


def attention_target(capability):
    return types.SimpleNamespace(tag="sm%d%d" % capability)


def current_attention_target(device=None):
    raise RuntimeError("no CUDA GPUs are available")
"""

FAKE_CUOBJDUMP = """
import json, sys

flag, path = sys.argv[1:]
described = json.loads(open(path).read())
kind, suffix, key = (
    ("ELF", "cubin", "elf") if flag == "--list-elf" else ("PTX", "ptx", "ptx")
)
for index, arch in enumerate(described[key], 1):
    print(f"{kind} file    {index}: object.{index}.{arch}.{suffix}")
"""

STATE = {
    "torch": "2.12.1+cu126",
    "cuda": "12.6",
    "arch_flags": "sm_70 sm_75 sm_80 sm_86 sm_90",
    "core": {"elf": ["sm_80", "sm_90", "sm_80", "sm_90"], "ptx": [], "ops": CORE_OPS},
    "member": {"elf": ["sm_80"], "ptx": [], "api": MEMBER_API, "dims": [32]},
}


def executable(path, text):
    path.write_text(text)
    path.chmod(0o755)


@pytest.fixture
def environment(tmp_path):
    """A prefix with stand-in torch and opendde_kernel, and a stand-in toolkit."""
    prefix = tmp_path / "prefix"
    venv.EnvBuilder(with_pip=False, symlinks=True).create(prefix)
    site = prefix / "lib" / f"python{sys.version_info[0]}.{sys.version_info[1]}" / "site-packages"
    torch = site / "torch"
    torch.mkdir()
    (torch / "__init__.py").write_text(FAKE_TORCH)
    kernel = site / "opendde_kernel"
    for directory in ("lib", "ops", "runtime", "_vendor/flashpairformer_sm80"):
        (kernel / directory).mkdir(parents=True)
    for package in ("", "ops", "runtime", "_vendor", "_vendor/flashpairformer_sm80"):
        (kernel / package / "__init__.py").write_text("")
    (kernel / "native_build.py").write_text(FAKE_BUILD)
    (kernel / "ops" / "cuda_library.py").write_text(FAKE_LOADER)
    (kernel / "runtime" / "architecture.py").write_text(FAKE_ARCHITECTURE)
    (kernel / "_vendor" / "flashpairformer_sm80" / "triattn_sm80.py").write_text(
        FAKE_MEMBER_LOADER
    )
    (kernel / "lib" / "lifernel_cuda.so").write_text("shipped for CUDA 13")
    (kernel / "native_abi.json").write_text('{"cuda_runtime": "13.0"}')

    toolkit = tmp_path / "cuda" / "bin"
    toolkit.mkdir(parents=True)
    executable(
        toolkit / "nvcc",
        "#!/bin/sh\necho 'Cuda compilation tools, release 12.9, V12.9.86'\n",
    )
    executable(toolkit / "cuobjdump", f"#!{sys.executable}\n{FAKE_CUOBJDUMP}")
    tools = tmp_path / "tools"
    tools.mkdir()
    for name in ("ninja", "c++"):
        executable(tools / name, "#!/bin/sh\n")
    (tmp_path / "tmp").mkdir()

    def run(**changes):
        (torch / "state.json").write_text(json.dumps({**STATE, **changes}))
        return subprocess.run(
            ["/bin/bash", str(SCRIPT)],
            env={
                "PATH": f"{prefix / 'bin'}:{tools}",
                "CUDA_HOME": str(tmp_path / "cuda"),
                "TMPDIR": str(tmp_path / "tmp"),
            },
            capture_output=True,
            text=True,
            check=False,
        )

    def snapshot():
        return {
            path.relative_to(kernel).as_posix(): path.read_bytes()
            for path in sorted(kernel.rglob("*"))
            if path.is_file() and "__pycache__" not in path.parts
        }

    return SimpleNamespace(
        run=run,
        kernel=kernel,
        torch=torch,
        toolkit=toolkit,
        tools=tools,
        tmp=tmp_path / "tmp",
        snapshot=snapshot,
    )


def test_prebuild_installs_device_code_for_the_native_members(environment):
    completed = environment.run()
    assert completed.returncode == 0, completed.stderr
    summary = json.loads(completed.stdout.splitlines()[-1])
    calls = [json.loads(x) for x in (environment.torch / "calls.jsonl").read_text().splitlines()]
    assert [(next(iter(c)), next(iter(c.values()))) for c in calls] == [
        ("core", "8.0;9.0"),
        ("member", "8.0;9.0"),
    ]
    library = environment.kernel / "lib"
    assert json.loads((library / "lifernel_cuda.so").read_text()) == STATE["core"]
    assert json.loads((library / "triattn_sm80_ext_32.so").read_text()) == STATE["member"]
    contract = json.loads((environment.kernel / "native_abi.json").read_text())
    assert contract["cuda_runtime"] == "12.6" and contract["ptx_arches"] == []
    assert sorted(summary["objects"]) == ["lifernel_cuda.so", "triattn_sm80_ext_32.so"]
    assert sorted(path.name for path in library.iterdir()) == sorted(summary["objects"])
    assert list(environment.tmp.iterdir()) == []


CORE, MEMBER = STATE["core"], STATE["member"]
REFUSALS = {
    "PTX in the core": (
        {"core": {**CORE, "ptx": ["sm_90"]}},
        "lifernel_cuda.so holds PTX",
    ),
    "no sm_90 code in the core": (
        {"core": {**CORE, "elf": ["sm_80", "sm_80"]}},
        "lifernel_cuda.so holds device code for sm_80, not for sm_80 sm_90",
    ),
    "another architecture in the core": (
        {"core": {**CORE, "elf": ["sm_80", "sm_90", "sm_100"]}},
        "lifernel_cuda.so holds device code for sm_100 sm_80 sm_90, not for sm_80 sm_90",
    ),
    "unequal device code in the core": (
        {"core": {**CORE, "elf": ["sm_80", "sm_90", "sm_80"]}},
        "lifernel_cuda.so holds 2 sm_80 and 1 sm_90 objects",
    ),
    "sm_90 code in the sm80 member": (
        {"member": {**MEMBER, "elf": ["sm_90"]}},
        "triattn_sm80_ext_32.so holds device code for sm_90, not for sm_80",
    ),
    "PTX in the sm80 member": (
        {"member": {**MEMBER, "ptx": ["sm_80"]}},
        "triattn_sm80_ext_32.so holds PTX",
    ),
    "a CUDA 13 torch": (
        {"torch": "2.12.1+cu130", "cuda": "13.0"},
        "torch 2.12.1+cu130 is built for CUDA 13.0, not CUDA 12",
    ),
    "a torch without sm_90": (
        {"arch_flags": "sm_70 sm_80"},
        "torch 2.12.1+cu126 has no sm_90 code",
    ),
}


@pytest.mark.parametrize("case", REFUSALS, ids=list(REFUSALS))
def test_prebuild_refuses_without_touching_the_package(environment, case):
    changes, message = REFUSALS[case]
    before = environment.snapshot()
    completed = environment.run(**changes)
    assert completed.returncode != 0
    assert f"opendde prebuild: {message}" in completed.stderr
    assert environment.snapshot() == before


@pytest.mark.parametrize(
    "missing, message",
    [
        ("toolkit/nvcc", "no nvcc"),
        ("toolkit/cuobjdump", "no cuobjdump"),
        ("tools/ninja", "no ninja on PATH"),
        ("tools/c++", "no c++ compiler on PATH"),
    ],
)
def test_prebuild_requires_its_build_tools(environment, missing, message):
    directory, name = missing.split("/")
    (getattr(environment, directory) / name).rename(environment.tmp / "removed")
    before = environment.snapshot()
    completed = environment.run()
    assert completed.returncode != 0
    assert f"opendde prebuild: {message}" in completed.stderr
    assert environment.snapshot() == before


def test_prebuild_requires_a_cuda_12_compiler(environment):
    executable(
        environment.toolkit / "nvcc",
        "#!/bin/sh\necho 'Cuda compilation tools, release 13.1, V13.1.80'\n",
    )
    completed = environment.run()
    assert completed.returncode != 0
    assert "opendde prebuild: nvcc is release 13.1, not CUDA 12" in completed.stderr


@pytest.mark.parametrize(
    "changes, message",
    [
        (
            {"core": {**CORE, "ops": CORE_OPS[:2]}},
            "the installed core exports no softmax_backward_fused",
        ),
        (
            {"member": {**MEMBER, "api": [n for n in MEMBER_API if n != "fwd"]}},
            "the installed sm80 member exports no fwd",
        ),
        (
            {"member": {**MEMBER, "dims": [16, 32, 64]}},
            "the installed sm80 member serves head dims [16, 32, 64], not [32]",
        ),
        ({"compiles": True}, "a run loads the member /cache/compiled.so, not "),
    ],
)
def test_prebuild_loads_the_installed_objects(environment, changes, message):
    completed = environment.run(**changes)
    assert completed.returncode != 0
    assert f"opendde prebuild: {message}" in completed.stderr


def test_prebuild_is_packaged_beside_the_adapter():
    text = Path(str(SCRIPT)).read_text(encoding="ascii")
    assert text.startswith("#!/bin/bash\n")

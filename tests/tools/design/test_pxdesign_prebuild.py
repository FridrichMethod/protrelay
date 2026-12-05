"""Gate the image prebuild of the PXDesign fused LayerNorm extension.

Fixture evidence only: the packaged script runs under bash against a stand-in Protenix
package, compiler helper and ``cuobjdump``. Nothing is compiled.
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from importlib.resources import files
from pathlib import Path

import pytest

from protrelay.tools.design.pxdesign import _pxdesign_layernorm

PACKAGE = "protrelay.tools.design.pxdesign"
ARCHES = ("sm_70", "sm_80", "sm_86", "sm_90")
EXTENSION = "fastfold_layer_norm_cuda.so"
RECORD = "/opt/protrelay/pxdesign/extensions/pxdesign-layernorm-binding.json"

# The stand-in for the fork's torch_ext_compile.py: it writes the shared object that
# torch.utils.cpp_extension.load would leave in the build directory.
COMPILE = """\
import json
import os
from pathlib import Path


def compile(name, sources, extra_include_paths, build_directory):
    call = {
        "name": name,
        "sources": sources,
        "includes": extra_include_paths,
        "build_directory": build_directory,
        "visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    Path(os.environ["FAKE_CALL"]).write_text(json.dumps(call))
    if os.environ.get("FAKE_COMPILE_FAILS"):
        raise RuntimeError("Error building extension")
    assert all(Path(source).is_file() for source in sources)
    Path(build_directory, name + ".so").write_bytes(b"stand-in device code")
    if os.environ.get("FAKE_STRAY"):
        Path(__file__).with_name(name + ".so").write_bytes(b"built into the package")
"""

CUOBJDUMP = """\
#!/bin/sh
[ -f "$2" ] || exit 3
case "$1" in
--list-elf) cat "$FAKE_ELF" ;;
--list-ptx) cat "$FAKE_PTX" ;;
*) exit 2 ;;
esac
exit "${FAKE_CUOBJDUMP_STATUS:-0}"
"""


def elf(arches):
    return "".join(
        f"ELF file    {index}: fastfold_layer_norm_cuda.{index}.{arch}.cubin\n"
        for index, arch in enumerate(arches, 1)
    )


def executable(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)
    return path


class Sandbox:
    """A tool root, a stand-in vendor package and the tools the script calls."""

    def __init__(self, root: Path):
        self.root = root
        self.tool = root / "opt/pxdesign"
        executable(
            self.tool / "env/prefix/bin/python", f'#!/bin/sh\nexec "{sys.executable}" "$@"\n'
        )
        self.site = root / "site"
        self.vendor = self.site / "protenix/model/layer_norm"
        (self.vendor / "kernel").mkdir(parents=True)
        (self.site / "protenix/__init__.py").write_text("")
        (self.site / "protenix/model/__init__.py").write_text("")
        # Importing the fork's package would build into it.
        (self.vendor / "__init__.py").write_text("raise AssertionError('layer_norm imported')\n")
        (self.vendor / "torch_ext_compile.py").write_text(COMPILE)
        for name in ("layer_norm_cuda.cpp", "layer_norm_cuda_kernel.cu"):
            (self.vendor / "kernel" / name).write_text("")
        # A Triton without NVIDIA tools, so an installed one cannot stand in.
        (self.site / "triton").mkdir()
        (self.site / "triton/__init__.py").write_text("")
        self.bin = root / "bin"
        for name in ("nvcc", "ninja"):
            executable(self.bin / name, "#!/bin/sh\nexit 0\n")
        executable(self.bin / "cuobjdump", CUOBJDUMP)
        (root / "tmp").mkdir()
        (root / "elf").write_text(elf(ARCHES))
        (root / "ptx").write_text("")

    def run(self, **environment):
        script = files(PACKAGE).joinpath("prebuild.sh")
        env = {
            "PATH": os.pathsep.join([str(self.bin), "/usr/bin", "/bin"]),
            "HOME": str(self.root),
            "TMPDIR": str(self.root / "tmp"),
            "PYTHONPATH": str(self.site),
            "FAKE_CALL": str(self.root / "call.json"),
            "FAKE_ELF": str(self.root / "elf"),
            "FAKE_PTX": str(self.root / "ptx"),
            **environment,
        }
        return subprocess.run(
            ["bash", str(script), str(self.tool)],
            env=env,
            cwd=self.root,
            capture_output=True,
            text=True,
            check=False,
        )

    @property
    def record(self):
        return self.tool / "extensions/pxdesign-layernorm-binding.json"


@pytest.fixture
def sandbox(tmp_path):
    if shutil.which("bash") is None:
        pytest.skip("bash is not available")
    return Sandbox(tmp_path.resolve())


def refused(sandbox, done, message):
    assert done.returncode != 0, done.stdout
    assert message in done.stderr, done.stderr
    assert not sandbox.record.exists()
    assert list((sandbox.root / "tmp").iterdir()) == []


def test_the_prebuild_freezes_an_extension_outside_the_import_path(sandbox):
    done = sandbox.run()
    assert done.returncode == 0, done.stderr
    extension = sandbox.tool / "extensions/layernorm" / EXTENSION
    record = json.loads(sandbox.record.read_text())
    assert record == {
        "path": str(extension),
        "size": extension.stat().st_size,
        "sha256": hashlib.sha256(extension.read_bytes()).hexdigest(),
    }
    assert _pxdesign_layernorm.validate(record) == extension
    assert record["sha256"] in done.stdout
    assert extension.stat().st_mode & 0o555 == 0o555
    assert sandbox.record.stat().st_mode & 0o444 == 0o444
    assert list(sandbox.vendor.rglob("*.so")) == []
    assert [p.name for p in extension.parent.iterdir()] == [EXTENSION]
    # Intermediates stay in a temporary directory that is removed.
    assert list((sandbox.root / "tmp").iterdir()) == []
    call = json.loads((sandbox.root / "call.json").read_text())
    assert call["name"] == _pxdesign_layernorm.MODULE
    assert [Path(s).name for s in call["sources"]] == [
        "layer_norm_cuda.cpp",
        "layer_norm_cuda_kernel.cu",
    ]
    assert call["includes"] == [str(sandbox.vendor / "kernel")]
    assert Path(call["build_directory"]).parent == sandbox.root / "tmp"
    assert call["visible"] == ""


@pytest.mark.parametrize("missing", ARCHES)
def test_a_missing_architecture_fails_the_build(missing, sandbox):
    (sandbox.root / "elf").write_text(elf([a for a in ARCHES if a != missing]))
    refused(sandbox, sandbox.run(), f"no {missing} device code")


def test_an_architecture_specific_cubin_does_not_stand_in(sandbox):
    (sandbox.root / "elf").write_text(elf(["sm_70", "sm_80", "sm_86", "sm_90a"]))
    refused(sandbox, sandbox.run(), "no sm_90 device code")


def test_any_ptx_fails_the_build(sandbox):
    (sandbox.root / "ptx").write_text("PTX file    1: fastfold_layer_norm_cuda.1.sm_90.ptx\n")
    refused(sandbox, sandbox.run(), "holds PTX")


def test_an_unreadable_shared_object_fails_the_build(sandbox):
    refused(sandbox, sandbox.run(FAKE_CUOBJDUMP_STATUS="255"), "cuobjdump cannot list")


def test_a_failed_compile_fails_the_build(sandbox):
    refused(sandbox, sandbox.run(FAKE_COMPILE_FAILS="1"), "did not compile")


def test_an_extension_inside_the_vendor_package_fails_the_build(sandbox):
    refused(sandbox, sandbox.run(FAKE_STRAY="1"), "without a digest check")


def test_an_extension_on_the_import_path_fails_the_build(sandbox):
    (sandbox.site / EXTENSION).write_bytes(b"importable by name")
    refused(sandbox, sandbox.run(), "without a digest check")


def without(sandbox, tool):
    if shutil.which(tool, path="/usr/bin:/bin"):
        pytest.skip(f"the host installs {tool} in a system directory")
    (sandbox.bin / tool).unlink()


@pytest.mark.parametrize("tool", ["nvcc", "ninja"])
def test_a_missing_build_tool_fails_the_build(tool, sandbox):
    without(sandbox, tool)
    refused(sandbox, sandbox.run(), f"{tool} is not on PATH")


def test_the_disassembler_of_the_environment_serves_a_base_image_without_one(sandbox):
    without(sandbox, "cuobjdump")
    executable(sandbox.site / "triton/backends/nvidia/bin/cuobjdump", CUOBJDUMP)
    done = sandbox.run()
    assert done.returncode == 0, done.stderr
    assert sandbox.record.is_file()


def test_no_disassembler_fails_the_build(sandbox):
    without(sandbox, "cuobjdump")
    refused(sandbox, sandbox.run(), "no cuobjdump on PATH or in the Triton")


def test_an_earlier_extension_is_never_overwritten(sandbox):
    assert sandbox.run().returncode == 0
    before = sandbox.record.read_bytes()
    done = sandbox.run()
    assert done.returncode != 0 and "exists" in done.stderr
    assert sandbox.record.read_bytes() == before


def test_the_script_and_the_installation_guide_are_packaged_together():
    package = files(PACKAGE)
    script = package.joinpath("prebuild.sh").read_text(encoding="ascii")
    guide = package.joinpath("install.md").read_text(encoding="ascii")
    assert "root=${1:-/opt/protrelay/pxdesign}" in script
    assert f"module={_pxdesign_layernorm.MODULE}\n" in script
    assert "extensions=$root/extensions\n" in script
    assert f"record=$extensions/{_pxdesign_layernorm.BINDING}\n" in script
    assert RECORD.endswith("/" + _pxdesign_layernorm.BINDING)
    for named in ("prebuild.sh", "--prebuild", "pxdesign_layernorm_binding", RECORD):
        assert named in guide, named

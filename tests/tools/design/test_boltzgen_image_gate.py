"""The build gate of a CUDA 12 PyTorch image refuses missing device code.

Fixture evidence only: the gate packaged with BoltzGen runs against a stand-in ``torch``, files
that stand for libraries and a stand-in ``cuobjdump``. No vendor package, CUDA library or GPU is
used.
"""

import importlib.util
import re
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest

from protrelay.runtime.image import served
from protrelay.tools.design import boltzgen

GATE = Path(boltzgen.__file__).with_name("prebuild.sh")
# PyTorch 2.11 for CUDA 12.8 and 12.9 carries no Volta code; the CUDA 12.6 build does.
CU126 = ["sm_50", "sm_60", "sm_70", "sm_75", "sm_80", "sm_86", "sm_90"]
CU128 = ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"]
# Architecture lists of libraries in the resolved wheels, cuDNN's operators among them.
CUBLASLT = [*CU126, "sm_89", "sm_90a"]
CUDNN_OPS = ["sm_50", "sm_60", "sm_61", "sm_70", "sm_80", "sm_100", "sm_120", "sm_90a"]


@pytest.fixture
def gate(tmp_path):
    """The Python program of the gate, imported without running its main."""
    script = GATE.read_text(encoding="ascii")
    program = tmp_path / "image_gate.py"
    program.write_text(script.split("<<'PYTHON'\n", 1)[1].rsplit("\nPYTHON\n", 1)[0] + "\n")
    spec = importlib.util.spec_from_file_location("image_gate", program)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_the_gate_is_packaged_beside_the_adapter_and_parses():
    assert subprocess.run(["bash", "-n", str(GATE)], check=False).returncode == 0


@pytest.mark.parametrize(
    "arches", [CU126, CU128, CUBLASLT, CUDNN_OPS, ["sm_86"], ["sm_90a"], ["compute_70"], []]
)
def test_the_gate_serves_what_the_runtime_serves(gate, arches):
    assert gate.unserved(arches) == [c for c in gate.CLASSES if not served(arches, c)]


def test_the_gate_asks_for_every_submitted_class(gate):
    assert list(gate.CLASSES) == ["7.0", "8.0", "8.6", "8.9", "9.0"]
    assert gate.unserved(CU126) == []
    assert gate.unserved(CU128) == ["7.0"]


class Installation:
    """A site directory with the libraries the gate reads and the device code of each."""

    def __init__(self, gate, tmp_path, monkeypatch):
        self.gate = gate
        self.site = tmp_path / "site-packages"
        for relative in gate.LIBRARIES:
            self.library(relative, CUDNN_OPS)
        self.cuobjdump = self.site / gate.CUOBJDUMP
        self.cuobjdump.parent.mkdir(parents=True)
        # Print what `cuobjdump --list-elf` prints for the cubins listed beside the library.
        self.cuobjdump.write_text(
            f"#!{sys.executable}\n"
            "import pathlib, sys\n"
            "arches = pathlib.Path(sys.argv[2] + '.arches').read_text().split()\n"
            "for index, arch in enumerate(arches, 1):\n"
            "    print(f'ELF file    {index}: lib.{index}.{arch}.cubin')\n"
        )
        self.cuobjdump.chmod(0o755)
        self.compiled = []
        monkeypatch.setattr(gate, "compile_with_nvrtc", self.compiled.append)
        self.monkeypatch = monkeypatch

    def library(self, relative, arches):
        path = self.site / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
        Path(f"{path}.arches").write_text(" ".join(arches))

    def run(self, torch_arches=CU126):
        torch = types.SimpleNamespace(
            __file__=str(self.site / "torch" / "__init__.py"),
            __version__="stand-in",
            _C=types.SimpleNamespace(_cuda_getArchFlags=lambda: " ".join(torch_arches)),
        )
        self.monkeypatch.setitem(sys.modules, "torch", torch)
        self.gate.main()


@pytest.fixture
def installation(gate, tmp_path, monkeypatch):
    return Installation(gate, tmp_path, monkeypatch)


def test_a_complete_installation_passes_and_compiles_for_every_class(installation):
    installation.run()
    assert installation.compiled == ["sm_70", "sm_80", "sm_86", "sm_89", "sm_90"]


def test_a_torch_without_volta_code_is_refused(installation):
    with pytest.raises(SystemExit, match=r"torch stand-in has no device code.*7\.0"):
        installation.run(CU128)
    assert installation.compiled == []


@pytest.mark.parametrize("carried", [CU128, []])
@pytest.mark.parametrize(
    "relative",
    ["torch/lib/libtorch_cuda_linalg.so", "nvidia/cublas/lib/libcublas.so.12"],
)
def test_a_library_without_volta_code_is_refused(installation, relative, carried):
    installation.library(relative, carried)
    with pytest.raises(SystemExit, match=rf"{re.escape(relative)} has no device code.*7\.0"):
        installation.run()


def test_a_missing_library_is_refused(installation):
    (installation.site / "nvidia/cudnn/lib/libcudnn_ops.so.9").unlink()
    with pytest.raises(SystemExit, match="libcudnn_ops.so.9 is not installed"):
        installation.run()


def test_a_missing_cuobjdump_is_refused(installation):
    installation.cuobjdump.unlink()
    with pytest.raises(SystemExit, match="cannot run"):
        installation.run()

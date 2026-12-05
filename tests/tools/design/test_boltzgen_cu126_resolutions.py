"""The cuda12 resolutions of BoltzGen and ESMFold2 lock PyTorch with Volta device code.

PyTorch 2.11 built for CUDA 12.8 carries no ``sm_70``, so a V100 needs the CUDA 12.6 build.
Fixture evidence: the committed files are read and validated; nothing is installed.
"""

from pathlib import Path

import pytest

from protrelay import provision

RESOLUTIONS = Path(__file__).resolve().parents[3] / "examples" / "resolutions"

if not RESOLUTIONS.is_dir():
    pytest.skip("no examples/ beside the tests", allow_module_level=True)


@pytest.mark.parametrize("label", ["boltzgen", "esmfold2-fast", "esmfold2-full"])
def test_the_cuda12_resolution_locks_the_cuda_12_6_build(label):
    (directory,) = RESOLUTIONS.glob(f"{label}/*/cuda12")
    record = provision.validate_resolution(label, directory)
    assert record["policy"]["torch_backend"] == "cu126"
    assert record["packages"]["torch"] == "2.11.0+cu126"
    # Every CUDA 12 library comes from the same toolkit release as the PyTorch build.
    assert record["packages"]["cuda-toolkit"] == "12.6.3"
    for name in ("nvidia-cublas-cu12", "nvidia-cuda-nvrtc-cu12", "nvidia-cuda-runtime-cu12"):
        assert record["packages"][name].startswith("12.6.")

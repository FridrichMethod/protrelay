"""BoltzGen and ESMFold2 keep a resolution for devices above compute capability 9.

Their ``cuda12`` resolutions lock PyTorch built for CUDA 12.6, whose newest device code is
``sm_90``. Their ``cuda12.8`` resolutions lock the CUDA 12.8 build of the same releases, which
carries ``sm_100`` and ``sm_120`` and no ``sm_70``.
Fixture evidence: the committed files are read and validated; nothing is installed.
"""

from pathlib import Path

import pytest

from protrelay import provision
from protrelay.runtime.image import served

RESOLUTIONS = Path(__file__).resolve().parents[3] / "examples" / "resolutions"

if not RESOLUTIONS.is_dir():
    pytest.skip("no examples/ beside the tests", allow_module_level=True)

LABELS = ["boltzgen", "esmfold2-fast", "esmfold2-full"]
# What torch._C._cuda_getArchFlags() reports in an environment of each locked PyTorch build.
ARCH_LISTS = {
    "2.11.0+cu126": ["sm_50", "sm_60", "sm_70", "sm_75", "sm_80", "sm_86", "sm_90"],
    "2.11.0+cu128": ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"],
}
CAPABILITIES = ["7.0", "8.0", "8.6", "8.9", "9.0", "10.0", "12.0"]


def standard(label, profile):
    """The validated record of the one resolution of ``label`` with this profile."""
    directories = list(RESOLUTIONS.glob(f"{label}/*/{profile}"))
    assert len(directories) == 1, f"{label} has no {profile} resolution"
    return provision.validate_resolution(label, directories[0])


def follows_the_build(name):
    """Whether the CUDA release that PyTorch was built for decides a distribution's version."""
    return name in ("torch", "cuda-toolkit") or (
        name.startswith("nvidia-") and name.endswith("-cu12")
    )


@pytest.mark.parametrize("label", LABELS)
def test_the_standard_set_serves_every_compute_capability(label):
    builds = [
        provision.validate_resolution(label, directory)["packages"]["torch"]
        for directory in RESOLUTIONS.glob(f"{label}/*/*")
    ]
    unserved = [c for c in CAPABILITIES if not any(served(ARCH_LISTS[b], c) for b in builds)]
    assert unserved == []


@pytest.mark.parametrize("label", LABELS)
def test_the_cuda12_8_resolution_differs_only_in_the_cuda_build(label):
    cu126, cu128 = standard(label, "cuda12"), standard(label, "cuda12.8")
    assert cu128["policy"] == {**cu126["policy"], "torch_backend": "cu128"}
    assert cu128["packages"]["torch"] == "2.11.0+cu128"
    assert cu128["packages"]["cuda-toolkit"].startswith("12.8.")
    for key in ("backend", "source_sha", "source_tree", "pyproject_sha256", "conda_packages"):
        assert cu128[key] == cu126[key], key
    assert sorted(cu128["packages"]) == sorted(cu126["packages"])
    changed = {
        name for name, version in cu128["packages"].items() if version != cu126["packages"][name]
    }
    assert [name for name in sorted(changed) if not follows_the_build(name)] == []
    # The compiler of PyTorch's run-time kernels belongs to the same CUDA release.
    assert cu128["packages"]["nvidia-cuda-nvrtc-cu12"].startswith("12.8.")

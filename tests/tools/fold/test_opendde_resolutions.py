"""What the standard OpenDDE resolutions declare about their environments.

Fixture evidence: the committed files are read and validated; nothing is installed.
"""

from pathlib import Path

import pytest

from protrelay import provision
from protrelay.runtime.deployment import Deployment
from protrelay.runtime.image import served

EXAMPLES = Path(__file__).resolve().parents[3] / "examples"
RESOLUTIONS = EXAMPLES / "resolutions" / "opendde"

if not RESOLUTIONS.is_dir():
    pytest.skip("no examples/ beside the tests", allow_module_level=True)


# What torch._C._cuda_getArchFlags() lists in an environment of each locked PyTorch build,
# after .ci/manywheel/build_cuda.sh of that release.
ARCH_LISTS = {
    "2.12.1+cu126": ["sm_50", "sm_60", "sm_70", "sm_75", "sm_80", "sm_86", "sm_90"],
    "2.12.1+cu129": ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"],
}


def standard(profile):
    """The validated record of the one OpenDDE resolution with this profile."""
    directories = list(RESOLUTIONS.glob(f"*/{profile}"))
    assert len(directories) == 1, f"opendde has no {profile} resolution"
    return provision.validate_resolution("opendde", directories[0])


def test_the_cuda12_image_needs_its_prebuild_file():
    # Its wheels hold no CUDA 12 build of OpenDDE-Kernel's core or sm80 member.
    record = standard("cuda12")
    assert "opendde-kernel" in record["packages"]
    assert record["policy"]["requires_prebuild"] is True


def test_the_example_deployment_lists_what_the_cuda12_image_serves():
    # The example container is the cuda12 image, whose PyTorch build has sm_70 code for a V100.
    deployment = Deployment.load(EXAMPLES / "containers" / "profile.json")
    listed = deployment.containers["opendde"].compute_capabilities
    assert listed == ("7.0", "8.0", "8.6", "8.9", "9.0")
    arch_list = ARCH_LISTS[standard("cuda12")["packages"]["torch"]]
    assert all(served(arch_list, capability) for capability in listed)


def test_the_standard_set_serves_every_compute_capability():
    builds = [
        provision.validate_resolution("opendde", directory)["packages"]["torch"]
        for directory in RESOLUTIONS.glob("*/*")
    ]
    unserved = [
        capability
        for capability in ("7.0", "8.0", "8.6", "8.9", "9.0", "10.0", "12.0")
        if not any(served(ARCH_LISTS[build], capability) for build in builds)
    ]
    assert unserved == []


def test_the_cuda12_9_resolution_serves_blackwell_without_the_kernel():
    cu126, cu129 = standard("cuda12"), standard("cuda12.9")
    assert cu129["policy"]["torch_backend"] == "cu129"
    assert cu129["packages"]["torch"] == "2.12.1+cu129"
    assert cu129["packages"]["cuequivariance-ops-torch-cu12"] == "0.13.0"
    assert "opendde-kernel" not in cu129["packages"]
    assert "requires_prebuild" not in cu129["policy"]
    for key in ("backend", "source_sha", "source_tree", "pyproject_sha256", "conda_packages"):
        assert cu129[key] == cu126[key], key

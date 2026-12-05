"""What the standard OpenDDE resolutions declare about their environments.

Fixture evidence: the committed files are read and validated; nothing is installed.
"""

from pathlib import Path

import pytest

from protrelay import provision

RESOLUTIONS = Path(__file__).resolve().parents[3] / "examples" / "resolutions" / "opendde"

if not RESOLUTIONS.is_dir():
    pytest.skip("no examples/ beside the tests", allow_module_level=True)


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

"""The BindCraft2 image holds Triton, and its build check fails without it.

cuequivariance-jax imports Triton without declaring it, so only the resolution can bring it
into an image. Fixture evidence: it reads files and runs the check without any third-party
package; no image is built and no kernel is compiled.
"""

import shlex
import subprocess
import sys
from importlib.resources import files
from pathlib import Path

import pytest

from protrelay import provision

CHECK = files("protrelay.tools.design.bindcraft2").joinpath("prebuild.sh")
RESOLUTIONS = Path(__file__).resolve().parents[3] / "examples" / "resolutions" / "bindcraft2"


@pytest.mark.skipif(not RESOLUTIONS.is_dir(), reason="no examples/ beside the tests")
def test_every_resolution_locks_a_triton_that_cuequivariance_accepts():
    found = sorted(RESOLUTIONS.glob("*/*"))
    assert found
    for directory in found:
        record = provision.validate_resolution("bindcraft2", directory)
        assert "cuequivariance-jax" in record["packages"], directory
        version = record["packages"].get("triton")
        assert version is not None, f"{directory} locks no triton"
        # cuequivariance-jax refuses Triton 3.3.
        assert not version.startswith("3.3."), directory


def test_the_image_check_is_a_bash_script_of_the_installed_adapter():
    subprocess.run(["bash", "-n"], input=CHECK.read_text(encoding="ascii"), text=True, check=True)


def test_the_image_check_fails_when_triton_is_missing(tmp_path):
    # The image's python, without any third-party package.
    python = tmp_path / "python"
    python.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} -S "$@"\n')
    python.chmod(0o755)
    done = subprocess.run(
        ["bash", "-s"],
        input=CHECK.read_text(encoding="ascii"),
        env={"PATH": f"{tmp_path}:/usr/bin:/bin", "HOME": str(tmp_path)},
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode != 0
    assert "No module named 'triton'" in done.stderr

"""The resident BindCraft2 process applies the vendor XLA settings before JAX initializes.

The shared resident runs as it is. A stand-in ``jax`` records the environment at its first
device query and stops there, and a stand-in BindCraft2 source carries the settings that the
package sets on import. Fixture evidence: no JAX, BindCraft2 or GPU is used.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from protrelay.runtime.native import resident
from protrelay.tools.design import bindcraft2

GEMM_OFF = "--xla_gpu_enable_triton_gemm=false"
WATCHED = ("XLA_PYTHON_CLIENT_PREALLOCATE", "XLA_FLAGS", "JAX_COMPILATION_CACHE_DIR")
SNAPSHOT = f"""\
import json, os
def snapshot(path):
    with open(path, "x") as stream:
        json.dump({{name: os.environ.get(name) for name in {WATCHED!r}}}, stream)
"""
# The environment lines of bindcraft/__init__.py at the registered revision; like the package,
# the stand-in imports no JAX.
VENDOR = f"""\
import os, sys
assert "jax" not in sys.modules
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", "/vendor/default/cache")
if "triton_gemm" not in os.environ.get("XLA_FLAGS", ""):
    os.environ["XLA_FLAGS"] = f"{{os.environ.get('XLA_FLAGS', '')}} {GEMM_OFF}".strip()
"""


def start_resident(tmp_path, *, compute_driver, extra=None):
    """Run the resident on one member until the stand-in JAX is asked for its devices."""
    stubs, source, run = tmp_path / "stubs", tmp_path / "source", tmp_path / "run"
    for directory in (stubs / "jax", stubs / "bindcraft", source / "bindcraft", run):
        directory.mkdir(parents=True)
    (stubs / "snapshot.py").write_text(SNAPSHOT)
    (stubs / "jax/__init__.py").write_text(
        "from snapshot import snapshot\n"
        "def devices(kind):\n"
        f"    snapshot({str(run / 'at-jax-init.json')!r})\n"
        "    raise RuntimeError('stop at the first device query')\n"
    )
    # An installed package of the same name must not stand in for the bound source.
    (stubs / "bindcraft/__init__.py").write_text("raise RuntimeError('not the bound source')\n")
    (source / "bindcraft/__init__.py").write_text(VENDOR)
    argv = []
    if compute_driver:
        driver = run / "compute.py"
        driver.write_text(
            "from snapshot import snapshot\n"
            "def select_policy(source):\n"
            f"    snapshot({str(run / 'at-probes.json')!r})\n"
            "    return {'device': {'uuid': 'GPU-stand-in'}}\n"
        )
        argv = ["--compute-driver", str(driver)]
    row = {
        "module": str(Path(bindcraft2.__file__).with_name("_resident_bindcraft2.py")),
        "engine": "jax",
        "request": {"seed": 0, "native_argv": argv, "runtime": {"source_dir": str(source)}},
        "cwd": str(run),
        "result": str(run / "result.json"),
        "stdout": str(run / "out.log"),
        "stderr": str(run / "err.log"),
    }
    batch = run / "batch.json"
    batch.write_text(json.dumps([row]))
    env = {k: v for k, v in os.environ.items() if not k.startswith(("XLA_", "JAX_", "BC2_"))}
    env.update(PYTHONPATH=str(stubs), PYTHONDONTWRITEBYTECODE="1", **(extra or {}))
    subprocess.run([sys.executable, resident.__file__, str(batch)], env=env, check=True)
    report = json.loads((run / "result.json").read_text())
    log = (run / "err.log").read_text()
    assert report["error"] == "RuntimeError: stop at the first device query", log
    return run


@pytest.mark.parametrize("compute_driver", [True, False], ids=["auto", "no-compute-driver"])
def test_jax_initializes_under_the_vendor_xla_settings(tmp_path, compute_driver):
    run = start_resident(tmp_path, compute_driver=compute_driver)
    seen = json.loads((run / "at-jax-init.json").read_text())
    assert seen["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"
    assert seen["XLA_FLAGS"] == GEMM_OFF
    # The vendor's default persistent compile cache is not switched on for the resident.
    assert seen["JAX_COMPILATION_CACHE_DIR"] is None


def test_the_probes_inherit_the_unchanged_environment(tmp_path):
    run = start_resident(tmp_path, compute_driver=True)
    assert json.loads((run / "at-probes.json").read_text()) == dict.fromkeys(WATCHED)


def test_settings_of_the_job_are_kept(tmp_path):
    job = {
        "XLA_PYTHON_CLIENT_PREALLOCATE": "true",
        "XLA_FLAGS": "--xla_dump_to=/tmp/dump",
        "JAX_COMPILATION_CACHE_DIR": "/job/cache",
    }
    run = start_resident(tmp_path, compute_driver=False, extra=job)
    seen = json.loads((run / "at-jax-init.json").read_text())
    assert seen == {**job, "XLA_FLAGS": f"{job['XLA_FLAGS']} {GEMM_OFF}"}

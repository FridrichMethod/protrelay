"""Load the compatibility helpers by path; the test directories are not packages."""

import importlib.util
import shutil
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent


def _load(name):
    qualified = f"protrelay_compat_{name}"
    if qualified in sys.modules:
        return sys.modules[qualified]
    spec = importlib.util.spec_from_file_location(qualified, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[qualified] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def support():
    return _load("support")


@pytest.fixture(scope="session")
def probes():
    return _load("probes")


@pytest.fixture(scope="session")
def writer():
    return _load("legacy_writer")


@pytest.fixture
def sample(support, tmp_path):
    """A scratch copy of the committed legacy samples; SQLite files may be opened in place."""
    shutil.copytree(HERE / "legacy", tmp_path / "sample")
    return support.Sample(tmp_path / "sample")

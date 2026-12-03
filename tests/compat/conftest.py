"""Load the compatibility helpers by path; the test directories are not packages."""

import importlib.util
import json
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


@pytest.fixture
def extension_sample(support, tmp_path):
    """A scratch copy of the samples written for a shard that carries consumer members."""
    shutil.copytree(HERE / "legacy_extension", tmp_path / "extension")
    return support.Sample(tmp_path / "extension")


@pytest.fixture(scope="session")
def observation(probes):
    """One observation of the installed build, made in a separate process.

    The vocabulary scenario patches module state of a worker, so it never runs in the test
    process.
    """
    return probes.run_observation(None)


@pytest.fixture(scope="session")
def frozen():
    return json.loads((HERE / "frozen_bytes.json").read_text())


@pytest.fixture(scope="session")
def vocabulary():
    return json.loads((HERE / "vocabulary.json").read_text())

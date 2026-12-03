"""Shared CPU producer fixtures for conformance and cross-site transport tests."""

import importlib.util
from pathlib import Path

import pytest

from tests.opendde_fixture import opendde_fixture_bindings as opendde_fixture_bindings


@pytest.fixture(scope="session")
def adapter_scenarios():
    source = Path(__file__).parent / "conformance" / "scenarios.py"
    spec = importlib.util.spec_from_file_location("protrelay_adapter_scenarios", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

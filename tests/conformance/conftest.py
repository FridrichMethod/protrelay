"""Run the adapter scenarios of the compatibility probes once and record what they prepare.

The suite is table-driven from the declarations in ``protrelay.tools`` and
``protrelay.runtime.native.contract``. It runs against the installed distribution
(``make check`` installs the wheel and runs ``python -I -m pytest tests``). Everything is CPU
and fixture evidence: no native or GPU execution happens here.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

COMPAT = Path(__file__).resolve().parents[1] / "compat"


def _load(name):
    qualified = f"protrelay_conformance_{name}"
    if qualified in sys.modules:
        return sys.modules[qualified]
    spec = importlib.util.spec_from_file_location(qualified, COMPAT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[qualified] = module
    spec.loader.exec_module(module)
    return module


class Recording:
    """An adapter module that keeps every invocation it prepared and every result it read."""

    def __init__(self, label, module, log):
        self._label, self._module, self._log = label, module, log

    def prepare(self, spec, workdir):
        invocation = self._module.prepare(spec, workdir)
        self._log.setdefault(self._label, {"prepared": [], "collected": []})["prepared"].append(
            invocation
        )
        return invocation

    def collect(self, invocation, member_id):
        result = self._module.collect(invocation, member_id)
        self._log.setdefault(self._label, {"prepared": [], "collected": []})["collected"].append(
            (invocation, result)
        )
        return result

    def __getattr__(self, key):
        return getattr(self._module, key)


@pytest.fixture(scope="session")
def probes():
    return _load("probes")


@pytest.fixture(scope="session")
def recorded(probes, tmp_path_factory):
    """``{label: {"prepared": [...], "collected": [(invocation, result), ...]}}``."""
    from protrelay import tools

    log = {}
    original = tools.adapter
    root = tmp_path_factory.mktemp("conformance")
    tools.adapter = lambda label: Recording(label, original(label), log)
    try:
        probes.stage_inputs(root)
        logical = probes.Logical(root)
        for scenario in probes.SCENARIOS:
            scenario(root, logical)
    finally:
        tools.adapter = original
    return log

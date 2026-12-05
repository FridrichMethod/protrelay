"""A run never lets OpenDDE-Kernel compile its CUDA core.

The adapter module is imported beside stand-in helpers, so the test reads the environment that
the isolated kernel smoke and the model process inherit. Fixture evidence: no GPU, no model.
"""

import importlib
import os
import sys
from importlib.resources import files

import pytest

SWITCH = "OPENDDE_KERNEL_AUTO_BUILD"

POLICY = """
import os

SEEN = []


class Selected(Exception):
    pass


def prepare_resident_kernels(request):
    SEEN.append(os.environ.get("OPENDDE_KERNEL_AUTO_BUILD"))
    return {"selected_route": "reference"}


def normalize_policy(value):
    SEEN.append(os.environ.get("OPENDDE_KERNEL_AUTO_BUILD"))
    raise Selected
"""

DRIVER = """
import types


def asset_binding(runtime):
    return {"source_sha": "s", "assets": {"checkpoint": {"sha256": "c", "path": "/c"}}}


def verify_binding(binding, *, model_name):
    return "/source"


def offline_runner(source):
    return types.SimpleNamespace(init_logging=lambda: None)
"""

REQUEST = {"runtime": {}, "model": {"name": "opendde_v2"}, "use_kernels": "auto"}


@pytest.fixture
def adapter(tmp_path, monkeypatch):
    """The adapter module in a package of its own, with the switch unset."""
    package = tmp_path / "stand_in_opendde"
    package.mkdir()
    (package / "__init__.py").write_text("")
    for name in ("resident.py", "_native_core.py"):
        source = files("protrelay.tools.fold.opendde") / name
        (package / name).write_text(source.read_text())
    (package / "_kernel_policy.py").write_text(POLICY)
    (package / "_opendde_driver.py").write_text(DRIVER)
    monkeypatch.syspath_prepend(str(tmp_path))
    for name in (SWITCH, "LAYERNORM_TYPE"):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    yield importlib.import_module("stand_in_opendde.resident")
    for name in [m for m in sys.modules if m.split(".")[0] == "stand_in_opendde"]:
        del sys.modules[name]


def test_the_kernel_smoke_inherits_no_compilation(adapter):
    assert adapter.prepare_kernels(REQUEST) == {"selected_route": "reference"}
    assert adapter._kernel_policy.SEEN == ["0"]


def test_the_model_process_inherits_no_compilation(adapter):
    with pytest.raises(adapter._kernel_policy.Selected):
        adapter.Adapter(REQUEST)
    assert adapter._kernel_policy.SEEN == ["0"]


def test_an_explicit_setting_is_kept(adapter, monkeypatch):
    monkeypatch.setenv(SWITCH, "auto")
    adapter.prepare_kernels(REQUEST)
    assert adapter._kernel_policy.SEEN == ["auto"]
    assert os.environ[SWITCH] == "auto"

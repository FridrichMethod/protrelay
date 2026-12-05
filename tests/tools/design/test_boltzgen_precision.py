"""BoltzGen refuses under ``use_kernels="auto"`` a dtype that the allocated device does not run.

Fixture evidence only: the shared policy runs against a stand-in ``torch`` and vendor stubs,
with the isolated device inspection and the operator smokes replaced; no GPU is used.
"""

import json
import sys
import types
from pathlib import Path

import pytest

from protrelay.runtime.native import _kernel_policy
from protrelay.runtime.native._loader import load
from protrelay.tools.design import boltzgen
from protrelay.tools.design.boltzgen import _boltzgen_driver as driver

REFUSAL = r"compute capability 7\.0\) runs this model in fp32, but the request asks for bf16"


def _torch(cc):
    cuda = types.SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 1,
        get_device_properties=lambda _: types.SimpleNamespace(
            name="stand-in", uuid="u", total_memory=2**30
        ),
        get_device_capability=lambda _: cc,
    )
    return types.SimpleNamespace(
        cuda=cuda, version=types.SimpleNamespace(cuda="12"), __version__="0"
    )


@pytest.fixture
def allocation(monkeypatch):
    """Serve the shared policy a device of one compute capability, as an allocation would."""

    def allocate(cc):
        torch = _torch(cc)
        monkeypatch.setitem(sys.modules, "torch", torch)
        device = _kernel_policy.allocated_device(torch)
        monkeypatch.setattr(_kernel_policy, "_isolated_device", lambda: device)
        monkeypatch.setattr(_kernel_policy, "_isolated_probe", lambda *args, **kwargs: None)
        monkeypatch.setattr(driver.runpy, "run_path", lambda path: vars(_kernel_policy))
        return device

    return allocate


def _argv():
    return ["run", "input.yaml", "--use_kernels", "false"]


def test_a_cold_bf16_request_is_refused_where_the_device_runs_fp32(allocation, tmp_path):
    allocation((7, 0))
    argv = _argv()
    with pytest.raises(ValueError, match=REFUSAL):
        driver._select_kernels(argv, None, "bf16", tmp_path)
    assert argv == _argv()
    # The receipt of the decision stays, so the refusal can be read back.
    receipt = json.loads((tmp_path / "kernel-selection.json").read_text())
    assert (receipt["requested_dtype"], receipt["selected_dtype"]) == ("bf16", "fp32")


def test_a_supplied_selection_is_refused_for_the_same_dtype(allocation, tmp_path):
    device = allocation((7, 0))
    selection = tmp_path / "kernel-selection.json"
    selection.write_text(
        json.dumps(
            {
                "device": device,
                "requested_dtype": "bf16",
                "selected_dtype": "fp32",
                "selected_kernel_backend": "reference",
            }
        )
    )
    argv = _argv()
    with pytest.raises(ValueError, match=REFUSAL):
        driver._select_kernels(argv, selection, "bf16", tmp_path)
    assert argv == _argv()


@pytest.mark.parametrize(
    ("cc", "dtype", "kernels", "overrides"),
    [
        ((7, 0), "fp32", "false", ["--config", "design", "trainer.precision=32-true"]),
        ((8, 0), "bf16", "true", []),
        ((8, 0), "fp32", "true", ["--config", "design", "trainer.precision=32-true"]),
    ],
)
def test_a_dtype_the_device_runs_keeps_its_native_options(
    allocation, tmp_path, cc, dtype, kernels, overrides
):
    allocation(cc)
    argv = _argv()
    driver._select_kernels(argv, None, dtype, tmp_path)
    assert argv == ["run", "input.yaml", "--use_kernels", kernels, *overrides]


def _vendor_stubs(monkeypatch):
    """The vendor names the resident adapter reads before it can load a checkpoint."""
    names = {
        "boltzgen": {},
        "boltzgen.cli": {},
        "boltzgen.cli.boltzgen": {
            "get_artifact_path": None,
            "configure_command": None,
            "execute_command": None,
            "hydra": types.SimpleNamespace(utils=types.SimpleNamespace(instantiate=None)),
        },
        "boltzgen.data": {},
        "boltzgen.data.feature": {},
        "boltzgen.data.feature.featurizer": {"Featurizer": type("Featurizer", (), {})},
        "boltzgen.model": {},
        "boltzgen.model.models": {},
        "boltzgen.model.models.boltz": {"Boltz": type("Boltz", (), {"load_from_checkpoint": None})},
        "boltzgen.model.modules": {},
        "boltzgen.model.modules.diffusion": {"AtomDiffusion": type("AtomDiffusion", (), {})},
        "boltzgen.model.modules.masker": {"BoltzMasker": type("BoltzMasker", (), {})},
        "pytorch_lightning": {},
        "pytorch_lightning.strategies": {
            "SingleDeviceStrategy": type("SingleDeviceStrategy", (), {"teardown": None})
        },
    }
    for name, attributes in names.items():
        module = types.ModuleType(name)
        module.__path__ = []
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
        parent, _, child = name.rpartition(".")
        if parent:
            setattr(sys.modules[parent], child, module)


@pytest.fixture
def adapter_module(monkeypatch):
    """The resident adapter, loaded as the vendor process loads it."""
    name = "_boltzgen_precision_test"
    monkeypatch.setattr(sys, "path", list(sys.path))
    module = load(Path(boltzgen.__file__).with_name("_resident_boltzgen.py"), name=name)
    _vendor_stubs(monkeypatch)
    yield module
    for loaded in [key for key in sys.modules if key == name or key.startswith(name + ".")]:
        del sys.modules[loaded]


def _request(tmp_path, dtype, use_kernels="auto"):
    checkpoint = tmp_path / "design.ckpt"
    checkpoint.write_bytes(b"x")
    return {
        "use_kernels": use_kernels,
        "settings": {"dtype": dtype},
        "runtime": {"checkpoint": str(checkpoint)},
    }


def _selection(requested, selected):
    return {"device": {"cc": [7, 0]}, "requested_dtype": requested, "selected_dtype": selected}


def test_the_resident_adapter_refuses_before_it_loads_a_checkpoint(adapter_module, tmp_path):
    with pytest.raises(ValueError, match=REFUSAL):
        adapter_module.Adapter(_request(tmp_path, "bf16"), selection=_selection("bf16", "fp32"))


def test_the_resident_adapter_takes_the_dtype_the_device_runs(adapter_module, tmp_path):
    selection = _selection("fp32", "fp32")
    adapter = adapter_module.Adapter(_request(tmp_path, "fp32"), selection=selection)
    assert adapter.selection == selection
    assert adapter.loads == 0


@pytest.mark.parametrize("use_kernels", [False, True])
def test_the_resident_adapter_takes_no_decision_outside_auto(adapter_module, tmp_path, use_kernels):
    adapter = adapter_module.Adapter(_request(tmp_path, "bf16", use_kernels))
    assert adapter.selection is None

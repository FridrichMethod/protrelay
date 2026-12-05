"""RFD4 refuses, before it loads a model, a dtype that the allocated device does not run.

Fixture evidence only: the shared policy runs against a stand-in ``torch``, with the isolated
device inspection and the operator smokes replaced, and the native driver and observer are
recorders; no GPU and no vendor package is used.
"""

import hashlib
import json
import sys
import types

import pytest

from protrelay.runtime.native import _kernel_policy
from protrelay.tools.design.rfd4 import _generate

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


class Unit:
    """One prepared generation unit and what its run reached."""

    def __init__(self, tmp_path, monkeypatch, cc):
        self.directory = tmp_path / "work"
        self.directory.mkdir()
        self.bundle = tmp_path / "bundle"
        self.bundle.mkdir()
        (self.bundle / "model.safetensors").write_bytes(b"x")
        (self.bundle / "config.json").write_text(
            json.dumps({"model_type": "rfd4_proteina", "config": {"autoencoder_config": [1]}})
        )
        self.annotated = tmp_path / "annotated.cif"
        self.annotated.write_text("data_x\n")
        self.native_calls = []
        self.monkeypatch = monkeypatch
        torch = _torch(cc)
        monkeypatch.setitem(sys.modules, "torch", torch)
        self.device = _kernel_policy.allocated_device(torch)
        monkeypatch.setattr(_kernel_policy, "_isolated_device", lambda: self.device)
        monkeypatch.setattr(_kernel_policy, "_isolated_probe", lambda *args, **kwargs: None)
        monkeypatch.setattr(_generate.runpy, "run_path", self._run_path)
        for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
            monkeypatch.setenv(name, "1")

    def _run_path(self, path, run_name=None):
        name = path.rsplit("/", 1)[-1]
        if name == "_kernel_policy.py":
            return vars(_kernel_policy)
        if name == "_rfd4_driver.py":
            return {}
        assert name == "_rfd4_shard_observer.py"
        self.native_calls.append(list(sys.argv))
        return {}

    def supplied(self, requested, selected):
        selection = self.directory / "kernel-selection.json"
        selection.write_text(
            json.dumps(
                {
                    "device": self.device,
                    "requested_dtype": requested,
                    "selected_dtype": selected,
                    "selected_kernel_backend": "reference",
                }
            )
        )
        return selection

    def run(self, dtype, use_kernels="auto", selection=None):
        config = {
            "directory": str(self.directory),
            "model_snapshot": str(self.bundle),
            "members": [
                {
                    "example": "member00000000",
                    "annotated_cif": str(self.annotated),
                    "input_digest": hashlib.sha256(self.annotated.read_bytes()).hexdigest(),
                }
            ],
            "native_argv": [],
            "kernel_selection": None if selection is None else str(selection),
            "use_kernels": use_kernels,
            "dtype": dtype,
        }
        request = self.directory / "generate.json"
        request.write_text(json.dumps(config))
        self.monkeypatch.setattr(sys, "argv", ["_generate.py", str(request)])
        _generate.main()


def test_a_bf16_request_is_refused_before_anything_native_runs(tmp_path, monkeypatch):
    unit = Unit(tmp_path, monkeypatch, (7, 0))
    with pytest.raises(ValueError, match=REFUSAL):
        unit.run("bf16")
    assert unit.native_calls == []
    assert not (unit.directory / "inputs").exists()
    # The receipt of the decision stays, so the refusal can be read back.
    receipt = json.loads((unit.directory / "kernel-selection.json").read_text())
    assert (receipt["requested_dtype"], receipt["selected_dtype"]) == ("bf16", "fp32")


# A supplied selection forces its precision on the native run whatever the kernel policy is.
@pytest.mark.parametrize("use_kernels", ["auto", False])
def test_a_supplied_selection_is_refused_for_the_same_dtype(tmp_path, monkeypatch, use_kernels):
    unit = Unit(tmp_path, monkeypatch, (7, 0))
    with pytest.raises(ValueError, match=REFUSAL):
        unit.run("bf16", use_kernels, selection=unit.supplied("bf16", "fp32"))
    assert unit.native_calls == []
    assert not (unit.directory / "inputs").exists()


@pytest.mark.parametrize(("cc", "dtype"), [((7, 0), "fp32"), ((8, 0), "bf16"), ((8, 0), "fp32")])
@pytest.mark.parametrize("supplied", [False, True])
def test_a_dtype_the_device_runs_reaches_the_native_entry(
    tmp_path, monkeypatch, cc, dtype, supplied
):
    unit = Unit(tmp_path, monkeypatch, cc)
    selection = unit.supplied(dtype, dtype) if supplied else None
    unit.run(dtype, selection=selection)
    (argv,) = unit.native_calls
    assert argv[-2:] == ["--kernel-selection", str(unit.directory / "kernel-selection.json")]

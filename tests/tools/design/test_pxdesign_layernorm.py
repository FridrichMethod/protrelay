"""Bind the frozen fast LayerNorm record and refuse a precision the device does not run.

Fixture evidence only: the resident driver is loaded as the vendor process loads it, the
GPU is a stand-in ``torch``, the isolated probes are replaced and no extension is imported.
"""

import hashlib
import json
import sys
import types
from pathlib import Path

import pytest

from protrelay.execution import worker
from protrelay.runtime.native import _loader
from protrelay.tools.design import pxdesign

KEY = "pxdesign_layernorm_binding"
RECORD_NAME = "pxdesign-layernorm-binding.json"
PACKAGE = "_protrelay_native_pxdesign_layernorm_test"


@pytest.fixture
def driver():
    """The resident module in a private namespace of its own, removed afterwards."""
    path = list(sys.path)
    yield _loader.load(Path(pxdesign.__file__).parent / "_resident_pxdesign.py", name=PACKAGE)
    for name in [n for n in sys.modules if n == PACKAGE or n.startswith(PACKAGE + ".")]:
        del sys.modules[name]
    sys.path[:] = path


def fake_torch(cc):
    cuda = types.SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 1,
        get_device_properties=lambda _: types.SimpleNamespace(
            name="stand-in", uuid="u", total_memory=2**35
        ),
        get_device_capability=lambda _: cc,
    )
    return types.SimpleNamespace(
        cuda=cuda, version=types.SimpleNamespace(cuda="12"), __version__="0"
    )


def device(driver, monkeypatch, cc):
    """Stand in for the GPU. Returns what each optional route's probe was given."""
    torch, policy, probed = fake_torch(cc), driver._kernel_policy, []

    def probe(backend, dtype, uuid, binding=None, route=None):
        """Every probe succeeds; a route probe records the binding file it was given."""
        if route is not None:
            record = None if binding is None else json.loads(Path(binding).read_text())
            probed.append((route, binding, record))

    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(policy, "_isolated_device", lambda: policy.allocated_device(torch))
    monkeypatch.setattr(policy, "_isolated_probe", probe)
    monkeypatch.setattr(
        driver,
        "_pxdesign_native",
        lambda decision: (types.SimpleNamespace(InferenceRunner=object), None),
    )
    # The adapter sets these in its own process; restore them after the test.
    monkeypatch.setenv("PROTENIX_DATA_ROOT_DIR", "unset")
    monkeypatch.setenv("LAYERNORM_TYPE", "unset")
    return probed


def frozen(root):
    """A stand-in extension and its record, as the image prebuild writes them."""
    directory = root / "image/extensions"
    (directory / "layernorm").mkdir(parents=True)
    extension = directory / "layernorm/fastfold_layer_norm_cuda.so"
    extension.write_bytes(b"stand-in extension")
    record = {
        "path": str(extension.resolve()),
        "size": extension.stat().st_size,
        "sha256": hashlib.sha256(extension.read_bytes()).hexdigest(),
    }
    (directory / RECORD_NAME).write_text(json.dumps(record))
    return directory / RECORD_NAME, record, extension


def request(root, *, record=None, dtype="bf16", use_kernels="auto"):
    work = root / "work"
    for directory in (work, root / "data", root / "weights"):
        directory.mkdir(exist_ok=True)
    runtime = {"data_dir": str(root / "data"), "checkpoints": str(root / "weights")}
    if record is not None:
        runtime[KEY] = str(record)
    return {
        "backend": "pxdesign",
        "out": str(work / "native"),
        "runtime": runtime,
        "model": {"name": "pxdesign_v0.1.0"},
        "settings": {"dtype": dtype, "num_steps": 2},
        "use_kernels": use_kernels,
        "seed": 1,
    }


def resident(driver, row):
    """The resident process: decide before the engine, then construct the adapter."""
    return driver.Adapter(row, selection=driver.prepare_kernels(row))


def cold(driver, row):
    """The ``_launch.py`` entry: the adapter decides for itself."""
    return driver.Adapter(row)


PATHS = pytest.mark.parametrize("start", [resident, cold], ids=["resident", "cold"])


@PATHS
@pytest.mark.parametrize("cc", [(8, 0), (8, 6), (8, 9), (9, 0)])
def test_the_bound_record_is_beside_the_decision_when_the_route_is_probed(
    start, cc, driver, tmp_path, monkeypatch
):
    probed = device(driver, monkeypatch, cc)
    source, record, _ = frozen(tmp_path)
    adapter = start(driver, request(tmp_path, record=source))
    placed = tmp_path / "work" / RECORD_NAME
    assert probed == [("layernorm", placed, record)]
    assert json.loads(placed.read_text()) == record
    receipt = json.loads((tmp_path / "work/kernel-selection.json").read_text())
    assert receipt == adapter.selection
    assert receipt["selected_route"] == "layernorm"
    assert receipt["selected_kernel_backend"] == "fused"
    assert receipt["pxdesign_fast_layernorm"] == record
    assert receipt["probe_errors"] == {}
    assert adapter.fast_ln is True
    assert adapter.dtype == "bf16"


@PATHS
def test_without_the_key_the_reference_layernorm_serves(start, driver, tmp_path, monkeypatch):
    probed = device(driver, monkeypatch, (9, 0))
    adapter = start(driver, request(tmp_path))
    assert probed == []
    assert not (tmp_path / "work" / RECORD_NAME).exists()
    assert adapter.selection["selected_route"] == "reference"
    assert "no frozen PXDesign" in adapter.selection["route_attempts"][0]["reason"]
    assert adapter.fast_ln is False


def lose_record(source, extension):
    source.unlink()


def lose_extension(source, extension):
    extension.unlink()


def change_digest(source, extension):
    extension.write_bytes(extension.read_bytes()[::-1])


def change_size(source, extension):
    extension.write_bytes(extension.read_bytes() + b"x")


def rename_extension(source, extension):
    other = extension.with_name("other.so")
    extension.rename(other)
    record = json.loads(source.read_text())
    source.write_text(json.dumps(record | {"path": str(other.resolve())}))


def drop_digest(source, extension):
    record = json.loads(source.read_text())
    del record["sha256"]
    source.write_text(json.dumps(record))


@PATHS
@pytest.mark.parametrize(
    ("damage", "error", "message"),
    [
        (lose_record, FileNotFoundError, RECORD_NAME),
        (lose_extension, FileNotFoundError, "fastfold_layer_norm_cuda"),
        (change_digest, ValueError, "digest differs"),
        (change_size, ValueError, "size differs"),
        (rename_extension, ValueError, "differs from its frozen binding"),
        (drop_digest, KeyError, "sha256"),
    ],
)
@pytest.mark.parametrize("cc", [(7, 0), (9, 0)])
def test_a_bound_record_that_does_not_verify_raises_before_any_decision(
    cc, damage, error, message, start, driver, tmp_path, monkeypatch
):
    probed = device(driver, monkeypatch, cc)
    source, _, extension = frozen(tmp_path)
    damage(source, extension)
    with pytest.raises(error, match=message):
        start(driver, request(tmp_path, record=source, dtype="fp32"))
    assert probed == []
    assert list((tmp_path / "work").iterdir()) == []


@PATHS
def test_a_relative_record_path_is_refused(start, driver, tmp_path, monkeypatch):
    device(driver, monkeypatch, (9, 0))
    with pytest.raises(ValueError, match=f"runtime.{KEY} must be an absolute path"):
        start(driver, request(tmp_path, record=RECORD_NAME))


@PATHS
def test_a_record_already_beside_the_decision_is_not_overwritten(
    start, driver, tmp_path, monkeypatch
):
    probed = device(driver, monkeypatch, (9, 0))
    source, _, _ = frozen(tmp_path)
    row = request(tmp_path, record=source)
    (tmp_path / "work" / RECORD_NAME).write_text("{}")
    with pytest.raises(FileExistsError):
        start(driver, row)
    assert probed == []


@pytest.mark.parametrize("use_kernels", [False, True])
def test_only_auto_places_the_record(use_kernels, driver, tmp_path, monkeypatch):
    device(driver, monkeypatch, (9, 0))
    source, _, _ = frozen(tmp_path)
    row = request(tmp_path, record=source, use_kernels=use_kernels)
    assert driver.prepare_kernels(row) is None
    adapter = driver.Adapter(row)
    assert adapter.selection is None
    assert list((tmp_path / "work").iterdir()) == []


@PATHS
def test_compute_capability_7_refuses_a_bf16_request(start, driver, tmp_path, monkeypatch):
    device(driver, monkeypatch, (7, 0))
    with pytest.raises(ValueError, match="compute capability 7.0.*request dtype fp32"):
        start(driver, request(tmp_path))


@PATHS
def test_compute_capability_7_serves_fp32_on_the_reference_path(
    start, driver, tmp_path, monkeypatch
):
    probed = device(driver, monkeypatch, (7, 0))
    source, _, _ = frozen(tmp_path)
    adapter = start(driver, request(tmp_path, record=source, dtype="fp32"))
    assert probed == []
    assert adapter.selection["selected_route"] == "reference"
    assert (adapter.dtype, adapter.fast_ln) == ("fp32", False)


@pytest.mark.parametrize("dtype", ["bf16", "fp32"])
def test_later_devices_run_the_requested_dtype(dtype, driver, tmp_path, monkeypatch):
    device(driver, monkeypatch, (8, 0))
    adapter = resident(driver, request(tmp_path, dtype=dtype))
    assert adapter.dtype == dtype


def vendor(driver, monkeypatch, extension):
    """Stand in for the vendor inference module and the extension loader of the resident."""
    native, loaded = types.SimpleNamespace(), []
    module = types.SimpleNamespace(__file__=str(extension))
    monkeypatch.setitem(sys.modules, "pxdesign.runner.inference", native)
    monkeypatch.setattr(
        driver._pxdesign_layernorm, "load", lambda binding: loaded.append(binding) or module
    )
    return native, module, loaded


def test_a_fused_selection_loads_the_frozen_extension_and_records_its_origin(
    driver, tmp_path, monkeypatch
):
    _, record, extension = frozen(tmp_path)
    native, module, loaded = vendor(driver, monkeypatch, extension)
    layers = types.SimpleNamespace(fastfold_layer_norm_cuda=module)
    monkeypatch.setitem(sys.modules, "protenix.model.layer_norm.layer_norm", layers)
    decision = {"selected_kernel_backend": "fused", "pxdesign_fast_layernorm": record}
    assert driver._pxdesign_native(decision) == (native, module)
    assert loaded == [record]
    driver._record_pxdesign_layernorm(tmp_path / "kernel-selection.json", decision, module)
    report = json.loads((tmp_path / "pxdesign-layernorm-native.json").read_text())
    assert report == record | {"origin": str(extension)}
    layers.fastfold_layer_norm_cuda = object()
    with pytest.raises(ValueError, match="did not import the frozen extension"):
        driver._pxdesign_native(decision)


def test_a_reference_selection_loads_and_records_no_extension(driver, tmp_path, monkeypatch):
    _, record, extension = frozen(tmp_path)
    native, _, loaded = vendor(driver, monkeypatch, extension)
    bound = {"selected_kernel_backend": "reference", "pxdesign_fast_layernorm": record}
    for decision in ({}, bound):
        assert driver._pxdesign_native(decision) == (native, None)
        driver._record_pxdesign_layernorm(tmp_path / "kernel-selection.json", decision, None)
    assert loaded == []
    assert not (tmp_path / "pxdesign-layernorm-native.json").exists()


def test_the_installation_binding_key_reaches_the_resident_request(tmp_path):
    record = "/opt/protrelay/pxdesign/extensions/" + RECORD_NAME
    binding = {"native": {"data_dir": "/data", "checkpoints": "/weights", KEY: record}}
    spec = {
        "seed": 3,
        "member_id": "m",
        "binder_length": 4,
        "native": [{"name": "t", "sequences": []}],
    }
    invocation = worker.prepare_member(pxdesign, spec, {}, binding, tmp_path / "work", {})
    native = invocation.settings["resident"]["request"]["runtime"]
    assert native[KEY] == record
    assert json.loads(Path(invocation.argv[1]).read_text())["runtime"][KEY] == record

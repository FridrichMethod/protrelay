"""The OpenDDE-Kernel route serves only CUDA objects that were built for this PyTorch.

``torch`` and ``opendde_kernel.ops.cuda_library`` are stand-ins in ``sys.modules``; the stand-in
loader answers the path that the real one would resolve. Fixture evidence: no library is
loaded and nothing runs on a GPU.
"""

import importlib
import json
import sys
import types
from importlib.resources import files
from types import SimpleNamespace

import pytest

from protrelay.tools.fold.opendde import _native_core

CORE, MEMBER = "lifernel_cuda.so", "triattn_sm80_ext_32.so"


def install_stand_ins(monkeypatch, root, *, torch_cuda="12.6", built_for="12.6", member=True):
    """An installed ``opendde_kernel`` under ``root`` beside a PyTorch of ``torch_cuda``.

    Returns the package directory and the loader stand-in, whose ``resolved`` is the core
    that the loader would load.
    """
    package = root / "opendde_kernel"
    (package / "ops").mkdir(parents=True)
    (package / "lib").mkdir()
    core = package / "lib" / CORE
    core.write_bytes(b"core")
    if member:
        (package / "lib" / MEMBER).write_bytes(b"member")
    if built_for is not None:
        (package / "native_abi.json").write_text(json.dumps({"cuda_runtime": built_for}))
    loader = types.ModuleType("opendde_kernel.ops.cuda_library")
    loader.__file__ = str(package / "ops" / "cuda_library.py")
    loader.resolved = core.resolve()
    loader.cuda_library_path = lambda: loader.resolved
    ops = types.ModuleType("opendde_kernel.ops")
    ops.cuda_library = loader
    kernel = types.ModuleType("opendde_kernel")
    kernel.ops = ops
    torch = types.ModuleType("torch")
    torch.__version__ = f"2.12.1+cu{torch_cuda.replace('.', '')}"
    torch.version = SimpleNamespace(cuda=torch_cuda)
    torch.cuda = SimpleNamespace(get_device_capability=lambda device=0: (8, 0))
    for name, module in (
        ("torch", torch),
        ("opendde_kernel", kernel),
        ("opendde_kernel.ops", ops),
        ("opendde_kernel.ops.cuda_library", loader),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    return package, loader


@pytest.mark.parametrize("capability", [(8, 0), (9, 0)])
def test_the_prebuilt_objects_serve(monkeypatch, tmp_path, capability):
    package, _ = install_stand_ins(monkeypatch, tmp_path)
    assert _native_core.require_packaged_objects(capability) == (package / "lib" / CORE).resolve()


def test_the_published_cuda_13_core_is_refused_in_a_cuda_12_environment(monkeypatch, tmp_path):
    # The loader returns its bundled core as a last resort, whatever it was built for.
    install_stand_ins(monkeypatch, tmp_path, built_for="13.0", member=False)
    with pytest.raises(RuntimeError, match=r"built for CUDA 13\.0.*CUDA 12\.6.*prebuild\.sh"):
        _native_core.require_packaged_objects((9, 0))


def test_a_core_from_elsewhere_is_refused(monkeypatch, tmp_path):
    _, loader = install_stand_ins(monkeypatch, tmp_path)
    cached = tmp_path / "cache" / CORE
    cached.parent.mkdir()
    cached.write_bytes(b"an earlier build")
    loader.resolved = cached.resolve()
    with pytest.raises(RuntimeError, match="would load the core .*cache"):
        _native_core.require_packaged_objects((9, 0))


@pytest.mark.parametrize(
    ("missing", "message"),
    [
        (f"lib/{CORE}", f"{CORE} is missing"),
        ("native_abi.json", "built for CUDA None"),
    ],
)
def test_an_incomplete_core_is_refused(monkeypatch, tmp_path, missing, message):
    package, _ = install_stand_ins(monkeypatch, tmp_path)
    (package / missing).unlink()
    with pytest.raises(RuntimeError, match=message):
        _native_core.require_packaged_objects((9, 0))


def test_a_cuda_12_environment_needs_the_packaged_sm80_member(monkeypatch, tmp_path):
    package, _ = install_stand_ins(monkeypatch, tmp_path, member=False)
    with pytest.raises(RuntimeError, match=f"{MEMBER} is missing"):
        _native_core.require_packaged_objects((8, 0))
    # The sm90 member is not a packaged object: Triton compiles it.
    assert _native_core.require_packaged_objects((9, 0)) == (package / "lib" / CORE).resolve()


def test_a_cuda_13_environment_keeps_the_published_wheel(monkeypatch, tmp_path):
    # The published wheel holds a CUDA 13 core and compiles a missing member on first use.
    package, _ = install_stand_ins(
        monkeypatch, tmp_path, torch_cuda="13.0", built_for="13.0", member=False
    )
    assert _native_core.require_packaged_objects((8, 0)) == (package / "lib" / CORE).resolve()


POLICY = """
OPENDDE_KERNEL_MEMBERS = {(8, 0): "sm80", (9, 0): "sm90"}


def normalize_policy(value):
    return value


def resident_decision(request):
    return {"selected_route": "opendde_kernel"}


def require_selected_dtype(selection, requested):
    pass
"""

DRIVER = """
import types


def asset_binding(runtime):
    return {"source_sha": "s", "assets": {"checkpoint": {"sha256": "c", "path": "/c"}}}


def verify_binding(binding, *, model_name):
    return "/source"


def offline_runner(source):
    return types.SimpleNamespace(init_logging=lambda: None)


def native_arguments(*args, **kwargs):
    raise NotImplementedError("reached the native arguments")
"""

REQUEST = {
    "runtime": {},
    "model": {"name": "opendde_v2"},
    "use_kernels": "auto",
    "settings": {"dtype": "bf16", "samples_per_seed": 1},
    "input": "/input.json",
    "out": "/out",
    "seed": 0,
    "guided": False,
}


@pytest.fixture
def adapter(tmp_path, monkeypatch):
    """The adapter module and the real check, beside stand-in policy and driver modules."""
    package = tmp_path / "stand_in_resident"
    package.mkdir()
    (package / "__init__.py").write_text("")
    for name in ("resident.py", "_native_core.py"):
        source = files("protrelay.tools.fold.opendde") / name
        (package / name).write_text(source.read_text())
    (package / "_kernel_policy.py").write_text(POLICY)
    (package / "_opendde_driver.py").write_text(DRIVER)
    monkeypatch.syspath_prepend(str(tmp_path))
    for name in (
        "OPENDDE_KERNEL",
        "OPENDDE_KERNEL_AUTO_BUILD",
        "LIFERNEL_FLASHPAIRFORMER_MEMBER",
        "LAYERNORM_TYPE",
    ):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    yield importlib.import_module("stand_in_resident.resident")
    for name in [m for m in sys.modules if m.split(".")[0] == "stand_in_resident"]:
        del sys.modules[name]


def test_the_resident_refuses_a_foreign_core_before_it_builds_a_model(
    adapter, monkeypatch, tmp_path
):
    install_stand_ins(monkeypatch, tmp_path / "site", built_for="13.0")
    with pytest.raises(RuntimeError, match="built for CUDA 13.0"):
        adapter.Adapter(REQUEST)


def test_the_resident_goes_on_with_the_prebuilt_objects(adapter, monkeypatch, tmp_path):
    install_stand_ins(monkeypatch, tmp_path / "site")
    with pytest.raises(NotImplementedError, match="reached the native arguments"):
        adapter.Adapter(REQUEST)

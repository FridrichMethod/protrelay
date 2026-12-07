"""The production loader of resident modules, observed with CPU stand-ins.

Fixture evidence only: stand-in modules play the vendor and the tool driver.
"""

import hashlib
import json
import random
import subprocess
import sys
import venv
from pathlib import Path

import pytest

from protrelay.contracts import NativeInvocation
from protrelay.runtime import run_resident

BINDING = {"kind": "executable", "entrypoint": sys.executable}


def member(tmp_path, module, seed, name=None, **settings):
    directory = tmp_path / (name or f"member-{seed}")
    directory.mkdir()
    request = {"seed": seed, "settings": settings, "out": str(directory / "value.json")}
    spec = {
        "module": str(module),
        "engine": "cpu",
        "compatibility": {"model": "stand-in"},
        "request": request,
    }
    return NativeInvocation("stand-in", (), str(directory), {}, {"resident": spec})


def vendor_environment(tmp_path, files):
    prefix = tmp_path / "vendor"
    venv.EnvBuilder(with_pip=False).create(prefix)
    purelib = Path(
        subprocess.check_output(
            [prefix / "bin/python", "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
            text=True,
        ).strip()
    )
    for name, text in files.items():
        (purelib / name).write_text(text)
    return {"kind": "venv", "entrypoint": "python", "prefix": str(prefix)}


def test_vendor_module_named_like_a_runtime_helper_stays_the_vendor_module(tmp_path):
    # The resident script's own directory holds supervise.py, resident.py and the helpers of
    # the kernel policy. None of them may answer a vendor import of the same name.
    names = ("supervise", "resident", "_kernel_policy", "_native_compute")
    binding = vendor_environment(
        tmp_path, {f"{name}.py": f"OWNER = 'vendor:{name}'\n" for name in names}
    )
    module = tmp_path / "_standin.py"
    module.write_text(
        "import importlib\n"
        "class Adapter:\n"
        "    def __init__(self, request): pass\n"
        "    def predict(self, request):\n"
        f"        return {{n: importlib.import_module(n).OWNER for n in {names!r}}}\n"
    )
    (run,) = run_resident(binding, [member(tmp_path, module, 1)], timeout=20)
    assert run.returncode == 0, run.stderr
    assert run.provenance["resident"]["metrics"] == {n: f"vendor:{n}" for n in names}


def load_loader():
    import importlib.util

    from protrelay.runtime import native

    path = Path(native.__file__).with_name("_loader.py")
    spec = importlib.util.spec_from_file_location("_loader_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def namespace(tmp_path, monkeypatch):
    """An isolated tool directory and runtime directory, and a clean module registry."""
    tool, runtime = tmp_path / "tool", tmp_path / "runtime"
    tool.mkdir()
    runtime.mkdir()
    for name in [n for n in sys.modules if n.startswith("_protrelay_native")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "path", list(sys.path))
    return tool, runtime


def test_search_path_lists_the_tool_directory_before_the_runtime_directory(tmp_path, monkeypatch):
    tool, runtime = namespace(tmp_path, monkeypatch)
    (tool / "adapter.py").write_text("from . import helper, shared\nSOURCE = helper.WHO\n")
    (tool / "helper.py").write_text("WHO = 'tool'\n")
    (runtime / "helper.py").write_text("WHO = 'runtime'\n")
    (runtime / "shared.py").write_text("WHO = 'runtime'\n")
    loader = load_loader()
    assert loader.search_roots(tool / "adapter.py", runtime) == [str(tool), str(runtime)]
    module = loader.load(tool / "adapter.py", runtime=runtime)
    assert module.__name__ == "_protrelay_native.adapter"
    assert module.SOURCE == "tool"
    assert module.shared.WHO == "runtime"
    assert sys.modules["_protrelay_native.helper"].WHO == "tool"
    with pytest.raises(ModuleNotFoundError):
        __import__("_protrelay_native.absent")


def test_one_root_when_the_module_sits_in_the_runtime_directory(tmp_path, monkeypatch):
    _, runtime = namespace(tmp_path, monkeypatch)
    (runtime / "alone.py").write_text("")
    assert load_loader().search_roots(runtime / "alone.py", runtime) == [str(runtime)]


def test_loader_hides_both_roots_from_the_top_level_namespace(tmp_path, monkeypatch):
    tool, runtime = namespace(tmp_path, monkeypatch)
    (tool / "adapter.py").write_text("")
    monkeypatch.syspath_prepend(str(runtime))
    monkeypatch.syspath_prepend(str(tool))
    loader = load_loader()
    loader.install(tool / "adapter.py", runtime=runtime)
    assert str(tool) not in sys.path and str(runtime) not in sys.path


def test_one_process_holds_one_namespace(tmp_path, monkeypatch):
    tool, runtime = namespace(tmp_path, monkeypatch)
    (tool / "adapter.py").write_text("")
    other = tmp_path / "other"
    other.mkdir()
    (other / "adapter.py").write_text("")
    loader = load_loader()
    first = loader.install(tool / "adapter.py", runtime=runtime)
    assert loader.install(tool / "adapter.py", runtime=runtime) is first
    with pytest.raises(ValueError, match="already installed"):
        loader.install(other / "adapter.py", runtime=runtime)


def test_resident_reuses_one_model_for_compatible_members(tmp_path):
    module = tmp_path / "_counted.py"
    module.write_text(
        "class Adapter:\n"
        "    loads = 0\n"
        "    def __init__(self, request): self.calls = 0\n"
        "    def predict(self, request):\n"
        "        self.calls += 1\n"
        "        return {'calls': self.calls, 'seed': request['seed']}\n"
    )
    runs = run_resident(BINDING, [member(tmp_path, module, seed) for seed in (1, 2, 3)], timeout=20)
    records = [r.provenance["resident"] for r in runs]
    assert [r["model_initialized"] for r in records] == [True, False, False]
    assert [r["metrics"]["calls"] for r in records] == [1, 2, 3]
    assert len({r["pid"] for r in records}) == 1


def test_timeout_fails_the_stuck_member_and_recovers_in_a_new_process(tmp_path):
    module = tmp_path / "_slow.py"
    module.write_text(
        "import time\n"
        "class Adapter:\n"
        "    def __init__(self, request): pass\n"
        "    def predict(self, request):\n"
        "        if request['settings'].get('hang'): time.sleep(60)\n"
        "        return {'seed': request['seed']}\n"
    )
    members = [
        member(tmp_path, module, 1),
        member(tmp_path, module, 2, hang=True),
        member(tmp_path, module, 3),
    ]
    runs = run_resident(BINDING, members, timeout=3)
    assert [r.returncode for r in runs] == [0, 124, 0]
    assert "resident" not in runs[1].provenance
    first, _, third = runs
    assert third.provenance["resident"]["model_initialized"] is True
    assert third.provenance["resident"]["pid"] != first.provenance["resident"]["pid"]


def test_hard_exit_mid_batch_fails_one_member_and_the_rest_recover(tmp_path):
    module = tmp_path / "_crash.py"
    module.write_text(
        "import os\n"
        "class Adapter:\n"
        "    def __init__(self, request): pass\n"
        "    def predict(self, request):\n"
        "        if request['settings'].get('crash'): os._exit(7)\n"
        "        return {}\n"
    )
    members = [
        member(tmp_path, module, 1),
        member(tmp_path, module, 2, crash=True),
        member(tmp_path, module, 3),
        member(tmp_path, module, 4),
    ]
    runs = run_resident(BINDING, members, timeout=20)
    assert [r.returncode for r in runs] == [0, 7, 0, 0]
    assert "without a member record" not in runs[0].stderr
    assert runs[2].provenance["resident"]["model_initialized"] is True
    assert runs[3].provenance["resident"]["model_initialized"] is False


def test_a_member_that_raises_ends_the_interpreter_and_the_rest_run_in_a_new_one(tmp_path):
    # A model whose state is undefined after an exception must not serve later members.
    module = tmp_path / "_raises.py"
    module.write_text(
        "class Adapter:\n"
        "    def __init__(self, request): pass\n"
        "    def predict(self, request):\n"
        "        if request['settings'].get('raise'): raise ValueError('broken state')\n"
        "        return {}\n"
    )
    members = [
        member(tmp_path, module, 1),
        member(tmp_path, module, 2, **{"raise": True}),
        member(tmp_path, module, 3),
        member(tmp_path, module, 4),
    ]
    runs = run_resident(BINDING, members, timeout=20)
    assert [r.returncode for r in runs] == [0, 1, 0, 0]
    records = [r.provenance["resident"] for r in runs]
    assert records[1]["pid"] == records[0]["pid"]
    assert records[2]["model_initialized"] is True
    assert records[2]["pid"] != records[0]["pid"]
    assert records[3]["model_initialized"] is False
    assert records[3]["pid"] == records[2]["pid"]


def test_partial_return_publishes_each_member_before_the_batch_ends(tmp_path):
    # A member that follows another waits until the parent has published the earlier one. A
    # publication deferred to the end of the batch, or of the group that crashed, is never seen.
    module = tmp_path / "_partial.py"
    module.write_text(
        "import os, time\n"
        "class Adapter:\n"
        "    def __init__(self, request): pass\n"
        "    def predict(self, request):\n"
        "        settings = request['settings']\n"
        "        if settings.get('crash'): os._exit(9)\n"
        "        marker = settings.get('after')\n"
        "        if marker is None: return {}\n"
        "        deadline = time.monotonic() + 5\n"
        "        while not os.path.exists(marker) and time.monotonic() < deadline:\n"
        "            time.sleep(0.01)\n"
        "        return {'published_before_start': os.path.exists(marker)}\n"
    )

    def marker(index):
        return str(tmp_path / f"published-{index}")

    members = [
        member(tmp_path, module, 1),
        member(tmp_path, module, 2, after=marker(0)),
        member(tmp_path, module, 3, crash=True),
        member(tmp_path, module, 4, after=marker(2)),
    ]
    seen = []

    def publish(index, run):
        seen.append((index, run.returncode))
        Path(marker(index)).write_text("")

    runs = run_resident(BINDING, members, timeout=60, on_result=publish)
    assert seen == [(0, 0), (1, 0), (2, 9), (3, 0)]
    assert [r.returncode for r in runs] == [0, 0, 9, 0]
    for index in (1, 3):
        assert runs[index].provenance["resident"]["metrics"] == {"published_before_start": True}


def test_pxdesign_entry_loads_its_resident_module_through_the_shared_loader(tmp_path):
    from protrelay.runtime import native
    from protrelay.tools.design import pxdesign

    root = tmp_path / "package"
    tool = root / "tools/design/pxdesign"
    shared = root / "runtime/native"
    tool.mkdir(parents=True)
    shared.mkdir(parents=True)
    (tool / "_launch.py").write_bytes((Path(pxdesign.__file__).parent / "_launch.py").read_bytes())
    (shared / "_loader.py").write_bytes((Path(native.__file__).parent / "_loader.py").read_bytes())
    (tool / "_resident_pxdesign.py").write_text(
        "import json\n"
        "from . import _sibling\n"
        "class Adapter:\n"
        "    def __init__(self, request): self.request = request\n"
        "    def predict(self, request):\n"
        "        json.dump([__name__, _sibling.WHO], open(request['out'], 'w'))\n"
    )
    (tool / "_sibling.py").write_text("WHO = 'tool'\n")
    out = tmp_path / "out.json"
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"out": str(out)}))
    done = subprocess.run(
        [sys.executable, str(tool / "_launch.py"), str(request)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert json.loads(out.read_text()) == ["_protrelay_native._resident_pxdesign", "tool"]


def test_resident_probes_before_model_construction_and_member_seeds(tmp_path):
    binding = vendor_environment(tmp_path, {
        "jax.py": (
            "from types import SimpleNamespace\n"
            "held = False\n"
            "__version__ = 'fixture'\n"
            "def devices(platform):\n"
            "    global held\n"
            "    held = True\n"
            "    return [SimpleNamespace(device_kind='fixture GPU')]\n"
            "def effects_barrier(): pass\n"
        ),
        "numpy.py": "from types import SimpleNamespace\nrandom = SimpleNamespace(seed=lambda n: None)\n",
    })
    module = tmp_path / "stand_in.py"
    module.write_text(
        "import random, jax\n"
        "def prepare_kernels(request):\n"
        "    assert not jax.held\n"
        "    random.seed(999)\n"
        "    return {'uuid': 'allocated'}\n"
        "class Adapter:\n"
        "    def __init__(self, request, selection=None):\n"
        "        assert jax.held\n"
        "        assert selection == {'uuid': 'allocated'}\n"
        "        self.model_draw = random.random()\n"
        "    def predict(self, request):\n"
        "        return {'model': self.model_draw, 'member': random.random()}\n"
    )

    def member(seed):
        directory = tmp_path / str(seed)
        directory.mkdir()
        spec = {"module": str(module), "engine": "jax", "compatibility": {},
                "request": {"seed": seed}}
        return NativeInvocation("stand-in", (), str(directory), {}, {"resident": spec})

    results = run_resident(
        binding,
        [member(1), member(2)], timeout=20,
    )
    for seed, result in enumerate(results, 1):
        assert result.returncode == 0, result.stderr
        assert result.provenance["resident"]["metrics"] == {
            "model": random.Random(1).random(), "member": random.Random(seed).random(),
        }


def test_bindcraft_prepares_one_decision_and_rechecks_the_device(tmp_path):
    from protrelay.runtime.native._loader import load
    from protrelay.tools.design import bindcraft2

    module = load(Path(bindcraft2.__file__).with_name("_resident_bindcraft2.py"),
                  name="_bc2_probe_order_test")
    marker = tmp_path / "probed"
    uuid = tmp_path / "uuid"
    uuid.write_text("allocated")
    compute = tmp_path / "compute.py"
    compute.write_text(
        "from pathlib import Path\n"
        f"def allocated_device(): return {{'uuid': Path({str(uuid)!r}).read_text()}}\n"
        "def select_policy(source):\n"
        f"    Path({str(marker)!r}).open('x').close()\n"
        "    return {'device': allocated_device()}\n"
    )
    request = {"native_argv": ["--compute-driver", str(compute)],
               "runtime": {"source_dir": str(tmp_path)}}
    assert module.prepare_kernels({"native_argv": []}) is None
    chosen = module.prepare_kernels(request)
    adapter = module.Adapter(request, selection=chosen)
    assert adapter.compute["select_policy"](tmp_path) == chosen
    uuid.write_text("other")
    with pytest.raises(RuntimeError, match="device differs"):
        adapter.compute["select_policy"](tmp_path)


class Reached(Exception):
    """The driver got past its asset check."""


@pytest.mark.parametrize("compute_driver", [True, False], ids=["auto", "forced"])
def test_bindcraft_predict_verifies_its_assets_through_the_shared_check(
    tmp_path, monkeypatch, compute_driver
):
    from protrelay.runtime.native._loader import load
    from protrelay.tools.design import bindcraft2

    module = load(
        Path(bindcraft2.__file__).with_name("_resident_bindcraft2.py"), name="_bc2_asset_check_test"
    )
    compute = tmp_path / "compute.py"
    compute.write_text(
        "def allocated_device(): return {'uuid': 'allocated'}\n"
        "def select_policy(source): return {'device': allocated_device()}\n"
    )
    weights = tmp_path / "weights.npz"
    weights.write_bytes(b"weights")
    record = {
        "path": str(weights),
        "sha256": hashlib.sha256(b"weights").hexdigest(),
        "size": weights.stat().st_size,
    }
    (tmp_path / "assets.json").write_text(json.dumps({"mpnn_checkpoint": record}))
    (tmp_path / "settings.json").write_text(json.dumps({"campaign_seed": 7}))
    argv = ["--source", str(tmp_path), "--source-sha", "revision",
            "--settings", str(tmp_path / "settings.json"),
            "--assets", str(tmp_path / "assets.json"),
            "--af-params", str(tmp_path), "--mpnn-checkpoint", str(weights),
            "--receipt", str(tmp_path / "receipt.json"), "--seed", "7"]  # fmt: skip
    if compute_driver:
        argv += ["--compute-driver", str(compute)]
    request = {"native_argv": argv, "runtime": {"source_dir": str(tmp_path)}}

    def reached(args, settings):
        raise Reached

    monkeypatch.setattr(module.driver, "_source", lambda source, expected: None)
    monkeypatch.setattr(module.driver, "_verify_selected_paths", reached)
    with pytest.raises(Reached):
        module.Adapter(request).predict(request)

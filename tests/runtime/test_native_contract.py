"""CPU checks for the native resident protocol and standalone revision readers."""

import ast
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from protrelay import tools
from protrelay.contracts import NativeInvocation
from protrelay.runtime import run_resident


def test_resident_records_success_and_failure_for_each_member(tmp_path):
    module = tmp_path / "stand_in.py"
    module.write_text(
        "class Adapter:\n"
        "    def __init__(self, request): pass\n"
        "    def predict(self, request):\n"
        "        if request['settings']['fail']: raise ValueError('declared failure')\n"
        "        return {'ok': True}\n"
    )

    def member(seed, fail):
        directory = tmp_path / f"m{seed}"
        directory.mkdir()
        request = {"seed": seed, "settings": {"fail": fail}, "out": str(directory / "v")}
        spec = {
            "module": str(module),
            "engine": "cpu",
            "compatibility": {},
            "request": request,
        }
        return NativeInvocation("stand-in", (), str(directory), {}, {"resident": spec})

    binding = {"kind": "executable", "entrypoint": sys.executable}
    ok, failed = run_resident(binding, [member(1, False), member(2, True)], timeout=20)
    good, bad = ok.provenance["resident"], failed.provenance["resident"]
    common = {
        "index", "pid", "ok", "seed", "executable", "python", "model_initialized", "elapsed_seconds"
    }
    assert set(good) == common | {"device", "metrics"}
    assert set(bad) == common | {"error"}
    assert (good["ok"], bad["ok"]) == (True, False)
    assert good["metrics"] == {"ok": True}


@pytest.mark.parametrize("label", ["boltz", "esmfold2-fast", "esmfold2-full", "protenix"])
def test_the_run_provenance_of_a_prepared_fold_records_its_model(label, tmp_path):
    # A fold resident reports no model, so the run provenance takes it from the prepared
    # invocation's settings["model"]. A stand-in resident replaces the native one.
    module = tmp_path / "stand_in.py"
    module.write_text(
        "class Adapter:\n"
        "    def __init__(self, request): pass\n"
        "    def predict(self, request): return {}\n"
    )
    molecule = {"components": [{"instance_id": "A", "kind": "protein", "value": "A", "role": "e"}]}
    inv = tools.adapter(label).prepare({"molecule": molecule, "seed": 5}, tmp_path / "work")
    stand_in = {**inv.settings["resident"], "module": str(module), "engine": "cpu"}
    binding = {"kind": "executable", "entrypoint": sys.executable}
    (run,) = run_resident(
        binding, [replace(inv, settings={**inv.settings, "resident": stand_in})], timeout=20
    )
    assert run.provenance["resident"]["ok"]
    recorded = run.provenance["settings"]
    assert recorded["model"]["name"] == inv.settings["resident"]["request"]["model"]["name"]
    assert recorded["requested"] == inv.settings["requested"]
    assert run.provenance["requested_dtype"] == "bf16"
    if label == "boltz":
        assert recorded["model"] == {"name": "boltz2_conf"}


@pytest.mark.parametrize(
    ("label", "reader"),
    [
        ("bioemu2", "_bioemu2_driver.py"),
        ("opendde", "_opendde_driver.py"),
        ("ligandmpnn", "_resident_ligandmpnn.py"),
    ],
)
def test_native_lock_reader_uses_sibling_lock_without_host_package(label, reader):
    directory = Path(tools.adapter(label).__file__).parent
    tree = ast.parse((directory / reader).read_text(encoding="utf-8"))
    functions = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert "read_lock_revisions" in functions
    assigned = {
        t.id for n in tree.body if isinstance(n, ast.Assign) for t in n.targets if hasattr(t, "id")
    }
    assert "ADAPTER_API" in assigned
    imported = {
        (n.module if isinstance(n, ast.ImportFrom) else a.name).split(".")[0]
        for n in ast.walk(tree)
        if isinstance(n, (ast.Import, ast.ImportFrom))
        for a in (n.names if isinstance(n, ast.Import) else [None])
        if not (isinstance(n, ast.ImportFrom) and n.level)
    }
    assert "protrelay" not in imported
    assert (directory / "lock.json").is_file()

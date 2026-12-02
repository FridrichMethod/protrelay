"""Every adapter package conforms to its four declared native interface facts.

Fixture evidence only: nothing here starts a vendor process or needs a vendor installation.
The resident member record is observed with a CPU stand-in module.
"""

import ast
import json
import sys
from pathlib import Path

import pytest

from protrelay import revisions, tools
from protrelay.contracts import NativeInvocation
from protrelay.execution.protocol import check_source_revision
from protrelay.runtime import run_resident
from protrelay.runtime.native import contract

TOOLS_DIR = Path(tools.__file__).resolve().parent


def package_labels():
    """One execution label per adapter package."""
    found = {}
    for label, module in tools.TOOLS.items():
        found.setdefault(module.rsplit(".", 1)[1], label)
    return found


LABELS = package_labels()
PACKAGED = sorted(p for p, f in contract.COLD.items() if f.entry == "packaged")
RESIDENT = sorted(p for p, f in contract.RESIDENT.items() if f)
NATIVE_LOCK = sorted(p for p, f in contract.LOAD.items() if f.native_lock)


# The parametrized tests below are derived from the contract tables, so a removed table entry
# would silently remove its test. These literals fail instead.
EXPECTED_PACKAGED = {
    "absolute_stability",
    "bindcraft2",
    "bioemu2",
    "boltzgen",
    "colabfold",
    "pxdesign",
    "rfd4",
}
EXPECTED_RESIDENT = {
    "absolute_stability",
    "bindcraft2",
    "bioemu2",
    "boltz",
    "boltzgen",
    "esmfold2",
    "ligandmpnn",
    "opendde",
    "protenix",
    "pxdesign",
}
EXPECTED_NATIVE_LOCK = {"bioemu2", "ligandmpnn", "opendde"}


def test_the_derived_parametrizations_match_their_literal_expectations():
    assert set(PACKAGED) == EXPECTED_PACKAGED
    assert set(RESIDENT) == EXPECTED_RESIDENT
    assert set(NATIVE_LOCK) == EXPECTED_NATIVE_LOCK
    assert set(contract.PACKAGES) == EXPECTED_PACKAGED | EXPECTED_RESIDENT | {"ligandmpnn"}
    assert {p for p, f in contract.COLD.items() if f.entry == "vendor"} == {"ligandmpnn"}
    assert {p for p, f in contract.COLD.items() if f.entry == "none"} == (
        set(contract.PACKAGES) - EXPECTED_PACKAGED - {"ligandmpnn"}
    )


def directory(package):
    return TOOLS_DIR.joinpath(*tools.TOOLS[LABELS[package]].split(".")[2:])


def parse(path):
    return ast.parse(path.read_text(encoding="utf-8"))


def test_each_fact_is_declared_for_exactly_the_adapter_packages():
    assert set(LABELS) == set(contract.PACKAGES)
    for table in (contract.COLD, contract.RESIDENT, contract.LOAD, contract.REPLAY):
        assert set(table) == set(contract.PACKAGES)
    assert [contract.package_of(label) for label in tools.TOOLS] == [
        tools.TOOLS[label].rsplit(".", 1)[1] for label in tools.TOOLS
    ]
    with pytest.raises(ValueError, match="Unknown tool"):
        contract.package_of("nonexistent")


@pytest.mark.parametrize("package", PACKAGED)
def test_packaged_cold_script_exists_and_is_runnable(package):
    fact = contract.COLD[package]
    path = directory(package) / fact.script
    assert path.is_file()
    tree = parse(path)
    guards = [
        node
        for node in tree.body
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Compare)
        and getattr(node.test.left, "id", None) == "__name__"
    ]
    assert guards, f"{fact.script} is run as a script and needs a __main__ guard"


@pytest.mark.parametrize("package", RESIDENT)
def test_resident_module_defines_the_adapter_protocol(package):
    fact = contract.RESIDENT[package]
    path = directory(package) / fact.module
    assert path.is_file()
    classes = {n.name: n for n in parse(path).body if isinstance(n, ast.ClassDef)}
    adapter = classes["Adapter"]
    methods = {n.name: n for n in adapter.body if isinstance(n, ast.FunctionDef)}
    for name in ("__init__", "predict"):
        assert [a.arg for a in methods[name].args.args] == ["self", "request"], name


def test_resident_member_record_keys_match_the_declaration(tmp_path):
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
    assert set(good) == contract.MEMBER_KEYS | contract.MEMBER_SUCCESS_KEYS
    assert set(bad) == contract.MEMBER_KEYS | contract.MEMBER_FAILURE_KEYS
    assert (good["ok"], bad["ok"]) == (True, False)
    assert good["metrics"] == {"ok": True}


@pytest.mark.parametrize("package", sorted(LABELS))
def test_adapter_api_covers_every_registered_revision(package):
    fact = contract.LOAD[package]
    module = tools.adapter(LABELS[package])
    served = getattr(module, "ADAPTER_API", None)
    lock = revisions.lock(LABELS[package])
    assert (lock is not None) == fact.registry
    if not fact.adapter_api:
        assert served is None
        return
    assert isinstance(served, frozenset) and served
    assert all(type(level) is int and level >= 1 for level in served)
    for revision in lock.revisions:
        assert revision.adapter_api in served
        binding = {
            "source": {"checkout": "/vendor", "revision": revision.sha},
            "native": {"source_sha": revision.sha},
        }
        assert check_source_revision(LABELS[package], binding, served) is revision
        unserved = frozenset({max(served) + 1})
        with pytest.raises(ValueError, match="adapter_api"):
            check_source_revision(LABELS[package], binding, unserved)


@pytest.mark.parametrize("package", NATIVE_LOCK)
def test_native_lock_reader_is_a_standard_library_module(package):
    name = contract.LOAD[package].native_lock
    tree = parse(directory(package) / name)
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
    assert (directory(package) / "lock.json").is_file()


def test_only_rfd4_declares_an_ordered_replay_unit(tmp_path):
    assert {p for p, fact in contract.REPLAY.items() if fact} == {"rfd4"}
    fact = contract.REPLAY["rfd4"]
    source = tmp_path / "in.cif"
    source.write_text("data_x\n")
    spec = {
        "seed": 34,
        "batch_size": 2,
        "model_snapshot": str(tmp_path),
        "members": [
            {"member_id": "second", "requested_seed": 34, "annotated_cif": str(source)},
            {"member_id": "first", "requested_seed": 97, "annotated_cif": str(source)},
        ],
    }
    inv = tools.adapter("rfd4").prepare(spec, tmp_path / "a")
    unit = inv.settings[fact.unit]
    assert [m["member_id"] for m in unit[fact.members]] == ["second", "first"]
    assert {"seed", "batch_size"} <= set(unit)
    assert inv.settings[fact.identity]
    json.dumps(unit)

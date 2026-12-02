"""The installed distribution carries and exposes everything an adapter needs.

Fixture evidence: it reads files and runs the installed entry points. It does not start a
native process.
"""

import json
import subprocess
import sys
from importlib import metadata
from importlib.resources import files
from pathlib import Path

import pytest

from protrelay import revisions, tools
from protrelay.runtime.native import contract

PACKAGES = sorted(contract.PACKAGES)
LABELS = sorted(tools.TOOLS)
RUNTIME_FILES = (
    "resident.py",
    "supervise.py",
    "_loader.py",
    "_kernel_policy.py",
    "_portable_fold_entry.py",
    "_native_compute.py",
    "_resident_diagnostics.py",
    "contract.py",
    "capability.py",
)
SOURCE = Path(__file__).resolve().parents[2] / "src" / "protrelay"
BOLTZGEN_DRIVERS = ("_boltzgen_driver.py", "_boltzgen_hard.py", "_boltzgen_protocol.py")


def resource(*parts):
    return files("protrelay").joinpath(*parts)


def adapter_resource(label, *parts):
    return resource(*tools.TOOLS[label].split(".")[1:], *parts)


def first_label(package):
    return next(label for label in LABELS if contract.package_of(label) == package)


def test_resources_come_from_the_installed_distribution():
    distribution = metadata.distribution("protrelay")
    listed = {str(f) for f in distribution.files or ()}
    if "protrelay/__init__.py" not in listed:
        pytest.skip("not a regular installation (editable); run make check")
    assert "site-packages" in str(Path(sys.modules["protrelay"].__file__).resolve())
    for label in LABELS:
        for name in ("_declaration.py", "lock.json"):
            relative = "/".join(("protrelay", *tools.TOOLS[label].split(".")[1:], name))
            assert relative in listed, relative


@pytest.mark.parametrize("package", PACKAGES)
def test_adapter_resources_are_readable(package):
    label = first_label(package)
    for name in ("_declaration.py", "lock.json", "__init__.py"):
        assert adapter_resource(label, name).read_text(encoding="utf-8"), name
    guide = [n for n in ("install.md", "INSTALL.md") if adapter_resource(label, n).is_file()]
    assert guide, f"{package} ships no installation guide"
    cold, resident = contract.COLD[package], contract.RESIDENT[package]
    if cold.entry == "packaged":
        assert adapter_resource(label, cold.script).read_text(encoding="utf-8")
    if resident:
        assert adapter_resource(label, resident.module).read_text(encoding="utf-8")
    if contract.LOAD[package].native_lock:
        assert adapter_resource(label, contract.LOAD[package].native_lock).is_file()


@pytest.mark.parametrize("label", LABELS)
def test_registry_and_environments_are_readable(label):
    lock = revisions.lock(label)
    document = json.loads(adapter_resource(label, "lock.json").read_text(encoding="utf-8"))
    if lock is None:
        assert "revisions" not in document
        return
    assert [r.sha for r in lock.revisions] == [r["source"]["sha"] for r in document["revisions"]]
    for revision in lock.revisions:
        for profile, relative in revision.environments.items():
            record = json.loads(
                adapter_resource(label, relative, "resolution.json").read_text(encoding="utf-8")
            )
            assert record["profile"] == profile and record["source_sha"] == revision.sha
            for name in ("requirements.txt", "conda-explicit.txt"):
                assert adapter_resource(label, relative, name).read_bytes()


def source_resources():
    """Every non-Python file tracked under the source package, relative to it."""
    if not SOURCE.is_dir():
        pytest.skip("no source tree beside the tests")
    return sorted(
        path.relative_to(SOURCE).as_posix()
        for path in SOURCE.rglob("*")
        if path.is_file()
        and path.suffix not in {".py", ".pyc"}
        and "__pycache__" not in path.parts
        and path.name != ".gitattributes"
    )


def test_the_source_tree_declares_resources_to_check():
    found = source_resources()
    assert any(name.endswith(".patch") for name in found)
    assert any(name.endswith("lock.json") for name in found)
    assert any(name.endswith("conda-explicit.txt") for name in found)


def test_every_non_python_resource_in_the_source_is_readable_from_the_install():
    missing = [
        name
        for name in source_resources()
        if not resource(*name.split("/")).is_file() or not resource(*name.split("/")).read_bytes()
    ]
    assert not missing, f"not packaged or empty in the installed distribution: {missing}"


def test_boltzgen_control_drivers_ship_as_resources():
    for name in BOLTZGEN_DRIVERS:
        assert adapter_resource("boltzgen", name).read_bytes()


@pytest.mark.parametrize("name", RUNTIME_FILES)
def test_native_runtime_files_are_packaged(name):
    assert resource("runtime", "native", name).read_text(encoding="utf-8")


def run(*argv, **kwargs):
    return subprocess.run(
        [sys.executable, "-I", *argv], capture_output=True, text=True, check=False, **kwargs
    )


def test_cli_lists_every_execution_label():
    done = run("-m", "protrelay.cli", "tools")
    assert done.returncode == 0, done.stderr
    listed = json.loads(done.stdout)
    assert [row["name"] for row in listed] == list(tools.TOOLS)
    assert {row["module"] for row in listed} == set(tools.TOOLS.values())


def test_cli_rejects_a_label_it_does_not_list():
    done = run("-m", "protrelay.cli", "prepare", "nonexistent", "spec.json", "--workdir", "w")
    assert done.returncode == 2
    assert "invalid choice" in done.stderr


@pytest.mark.parametrize("label", LABELS)
def test_cli_accepts_every_label_for_every_verb(label):
    for verb in ("prepare", "collect", "install"):
        done = run("-m", "protrelay.cli", verb, label, "--help")
        assert done.returncode == 0, (verb, label, done.stderr)


def test_cli_prepare_and_collect_round_trip_for_the_query_only_adapter(tmp_path):
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"mode": "query-only", "chains": [{"id": "E", "sequence": "AGT"}]}))
    prepared = run(
        "-m", "protrelay.cli", "prepare", "colabfold", str(spec), "--workdir", str(tmp_path / "w")
    )
    assert prepared.returncode == 0, prepared.stderr
    invocation = json.loads(prepared.stdout)
    assert invocation["tool"] == "colabfold"
    (tmp_path / "inv.json").write_text(prepared.stdout)
    missing = run(
        "-m", "protrelay.cli", "collect", "colabfold", str(tmp_path / "inv.json"), "--member", "a"
    )
    assert missing.returncode == 0 and json.loads(missing.stdout)["state"] == "missing"
    other = run(
        "-m", "protrelay.cli", "collect", "boltz", str(tmp_path / "inv.json"), "--member", "a"
    )
    assert other.returncode == 2 and "different tools" in other.stderr


def test_console_script_matches_the_module_entry():
    script = Path(sys.executable).with_name("protrelay")
    if not script.is_file():
        pytest.skip("no console script beside the interpreter")
    done = subprocess.run([str(script), "tools"], capture_output=True, text=True, check=False)
    assert done.returncode == 0
    assert [row["name"] for row in json.loads(done.stdout)] == list(tools.TOOLS)


def test_kernel_policy_cli_validates_before_it_needs_a_device():
    script = str(resource("runtime", "native", "_kernel_policy.py"))
    helped = run(script, "--help")
    assert helped.returncode == 0 and "decide" in helped.stdout and "probe" in helped.stdout
    bad_dtype = run(script, "decide", "boltz", "fp16", "receipt.json")
    assert bad_dtype.returncode == 2 and "invalid choice" in bad_dtype.stderr
    no_receipt = run(script, "decide", "boltz", "bf16")
    assert no_receipt.returncode == 2 and "receipt path is required" in no_receipt.stderr
    stray = run(script, "decide", "pxdesign", "bf16", "r.json", "--pxdesign-layernorm", "b.json")
    assert stray.returncode == 2 and "requires the PXDesign probe" in stray.stderr


@pytest.mark.parametrize(
    "module",
    [
        "protrelay.execution.slurm",
        "protrelay.integrations.sherlock_kit",
        "protrelay.runtime.native.contract",
    ],
)
def test_old_and_new_import_paths_import(module):
    done = run("-c", f"import {module}")
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize(
    "module", ["protrelay.execution.slurm", "protrelay.integrations.sherlock_kit"]
)
def test_kit_module_entry_points_run(module):
    done = run("-m", module, "--help")
    assert done.returncode == 0, done.stderr
    assert "dry-run" in done.stdout


def test_worker_import_does_not_load_the_kit():
    done = run(
        "-c",
        "import sys, protrelay.execution.worker\n"
        "raise SystemExit(any('sherlock_kit' in m or 'execution.slurm' in m for m in sys.modules))",
    )
    assert done.returncode == 0

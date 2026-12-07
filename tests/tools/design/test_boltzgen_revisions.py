"""BoltzGen vendor hashes come from the revision registry and the emitted controls stay stable."""

import copy
import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest

from protrelay import revisions
from protrelay.contracts import file_digest
from protrelay.revisions import UnregisteredRevision
from protrelay.tools.design import boltzgen
from protrelay.tools.design.boltzgen import controls as boltzgen_controls

REGISTERED_SHA = "6472b44e8072187e6eaa51271ae6838245206013"
OTHER_SHA = "c" * 40
GUARD_ROOT = "src/boltzgen"

# Compare emitted controls to the exact revision selected from the installed distribution.
REGISTERED_GUARDS = revisions.lock("boltzgen").select(REGISTERED_SHA).guarded[1]


CONTROLS = {
    "mode": "soft",
    "geometry": "G0",
    "fixed_atoms": [],
    "target_chains": ["X"],
    "motif_residues": [],
}
ADAPTER_FILES = ("_boltzgen_hard.py", "_boltzgen_driver.py", "_boltzgen_protocol.py")


def _spec(tmp_path, *, source_sha=None, controls=True):
    runtime = {
        name: str(tmp_path / name)
        for name in ("checkpoint", "folding_checkpoint", "moldir", "cache")
    }
    if source_sha is not None:
        runtime["source_sha"] = source_sha
    spec = {
        "seed": 1,
        "member_id": "d",
        "runtime": runtime,
        "native": {"entities": [{"protein": {"id": "X", "sequence": "3"}}]},
    }
    if controls:
        spec["controls"] = copy.deepcopy(CONTROLS)
    return spec


def _controls_file(invocation):
    return Path(invocation.cwd) / "controls.json"


@pytest.fixture
def boltzgen_lock(tmp_path, monkeypatch):
    """Replace the registered boltzgen lock by a temporary document."""
    real = revisions.lock_path
    document = json.loads(real("boltzgen").read_text(encoding="utf-8"))

    def install(edit=None):
        edited = copy.deepcopy(document)
        if edit is not None:
            edit(edited)
        path = tmp_path / "lock" / "lock.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(edited), encoding="utf-8")
        monkeypatch.setattr(
            revisions, "lock_path", lambda tool: path if tool == "boltzgen" else real(tool)
        )
        revisions._lock.cache_clear()
        return edited

    revisions._lock.cache_clear()
    yield install
    revisions._lock.cache_clear()


def _second_revision(document):
    second = copy.deepcopy(document["revisions"][0])
    second["id"] = "second"
    second["source"]["sha"] = OTHER_SHA
    second["guarded_files"]["files"] = {
        "model/modules/utils.py": "e" * 64,
        "extra/module.py": "f" * 64,
    }
    document["revisions"].append(second)
    return second


def test_controls_read_the_guards_of_the_selected_revision():
    table = boltzgen_controls.registered_revision().guarded[1]
    assert table == REGISTERED_GUARDS
    assert list(table.items()) == list(REGISTERED_GUARDS.items())
    assert boltzgen_controls.registered_revision(REGISTERED_SHA).guarded[1] == table
    root, files = revisions.lock("boltzgen").select(REGISTERED_SHA).guarded
    assert root == GUARD_ROOT
    assert files == REGISTERED_GUARDS


def test_registered_guards_are_a_private_copy():
    first = boltzgen_controls.registered_revision().guarded[1]
    first["model/modules/utils.py"] = "0" * 64
    first.clear()
    assert boltzgen_controls.registered_revision().guarded[1] == REGISTERED_GUARDS


@pytest.mark.parametrize("source_sha", [None, REGISTERED_SHA])
def test_emitted_controls_select_the_registered_source_and_driver_hashes(tmp_path, source_sha):
    invocation = boltzgen.prepare(_spec(tmp_path, source_sha=source_sha), tmp_path / "w")
    expected = {
        **CONTROLS,
        "schema": "protrelay-boltzgen-controls-v1",
        "vendor_sha256": REGISTERED_GUARDS,
        "adapter_sha256": {
            name: file_digest(Path(boltzgen.__file__).with_name(name)) for name in ADAPTER_FILES
        },
        "batch_size": 1,
        "multiplicity": 1,
    }
    assert json.loads(_controls_file(invocation).read_text()) == expected



@pytest.mark.parametrize("controls", [True, False])
def test_unregistered_sha_is_refused_with_or_without_controls(tmp_path, controls):
    spec = _spec(tmp_path, source_sha=OTHER_SHA, controls=controls)
    with pytest.raises(UnregisteredRevision, match=REGISTERED_SHA):
        boltzgen.prepare(spec, tmp_path / "refused")
    plain = _spec(tmp_path, source_sha=REGISTERED_SHA, controls=False)
    invocation = boltzgen.prepare(plain, tmp_path / "plain")
    assert not _controls_file(invocation).exists()


def test_prepare_without_controls_refuses_to_choose_between_revisions(tmp_path, boltzgen_lock):
    boltzgen_lock(_second_revision)
    with pytest.raises(ValueError, match="declare runtime.source_sha"):
        boltzgen.prepare(_spec(tmp_path, controls=False), tmp_path / "none")


def test_second_revision_is_selected_by_its_own_sha(tmp_path, boltzgen_lock):
    boltzgen_lock(_second_revision)
    second_table = {"model/modules/utils.py": "e" * 64, "extra/module.py": "f" * 64}
    assert boltzgen_controls.registered_revision(REGISTERED_SHA).guarded[1] == REGISTERED_GUARDS
    assert boltzgen_controls.registered_revision(OTHER_SHA).guarded[1] == second_table
    assert list(boltzgen_controls.registered_revision(OTHER_SHA).guarded[1]) == list(second_table)
    with pytest.raises(ValueError, match="declare runtime.source_sha"):
        boltzgen_controls.registered_revision()
    chosen = boltzgen.prepare(_spec(tmp_path, source_sha=OTHER_SHA), tmp_path / "second")
    assert json.loads(_controls_file(chosen).read_text())["vendor_sha256"] == second_table
    original = boltzgen.prepare(_spec(tmp_path, source_sha=REGISTERED_SHA), tmp_path / "first")
    assert json.loads(_controls_file(original).read_text())["vendor_sha256"] == (
        REGISTERED_GUARDS
    )
    with pytest.raises(UnregisteredRevision, match="second=" + OTHER_SHA):
        boltzgen_controls.registered_revision(REGISTERED_SHA[:12])


def test_unsupported_adapter_api_is_refused(boltzgen_lock):
    def bump(document):
        document["revisions"][0]["adapter_api"] = 2

    boltzgen_lock(bump)
    with pytest.raises(ValueError, match=r"needs adapter_api 2; this adapter serves \[1\]"):
        boltzgen_controls.registered_revision(REGISTERED_SHA)


def test_revision_without_a_package_guard_is_refused(boltzgen_lock):
    def drop(document):
        del document["revisions"][0]["guarded_files"]

    boltzgen_lock(drop)
    with pytest.raises(ValueError, match="imported boltzgen package"):
        boltzgen_controls.registered_revision()

    def move(document):
        document["revisions"][0]["guarded_files"]["root"] = "src/other"

    boltzgen_lock(move)
    with pytest.raises(ValueError, match="imported boltzgen package"):
        boltzgen_controls.registered_revision()


def _vendor_checkout():
    root = os.environ.get("PROTRELAY_TEST_VENDOR_ROOT")
    if not root:
        pytest.skip("Set PROTRELAY_TEST_VENDOR_ROOT to a directory of vendor checkouts")
    return Path(root) / "boltzgen"


def test_registered_guards_match_the_pinned_git_blobs():
    checkout = _vendor_checkout()
    if not (checkout / ".git").exists():
        pytest.skip(f"No BoltzGen source repository at {checkout}")
    git = ["git", "-C", str(checkout)]
    if subprocess.run([*git, "cat-file", "-e", REGISTERED_SHA], capture_output=True).returncode:
        pytest.skip(f"Registered BoltzGen source is unavailable at {checkout}")
    guards = boltzgen_controls.registered_revision(REGISTERED_SHA).guarded[1]
    for name, expected in guards.items():
        blob = subprocess.check_output([*git, "show", f"{REGISTERED_SHA}:{GUARD_ROOT}/{name}"])
        assert hashlib.sha256(blob).hexdigest() == expected, name


def test_prepare_refuses_duplicate_nested_keys_before_normalizing(tmp_path):
    path = tmp_path / "native.yml"
    path.write_text("entities: [{protein: {id: A, id: B, sequence: GG}}]\n")
    spec = {**_spec(tmp_path), "native": str(path)}
    with pytest.raises(ValueError, match=r"duplicate key 'id'"):
        boltzgen.prepare(spec, tmp_path / "w")
    assert not (tmp_path / "w").exists()


@pytest.mark.parametrize("listed", [True, False])
def test_prepare_checks_every_possible_include(tmp_path, listed):
    import yaml

    spec_dir = tmp_path / "specs"
    spec_dir.mkdir()
    good = spec_dir / "good.yaml"
    good.write_text("path: a.cif\n")
    bad = spec_dir / ("bad.txt" if listed else "bad.yaml")
    bad.write_text("path: a.cif\ninclude: [{chain: {id: A, id: R}}]\n")
    paths = [good.name, bad.name] if listed else bad.name
    root = spec_dir / "root.yaml"
    root.write_text(yaml.safe_dump({"entities": [{"file": {"path": paths}}]}))
    spec = {**_spec(tmp_path), "native": str(root)}
    with pytest.raises(ValueError, match="duplicate key 'id'") as error:
        boltzgen.prepare(spec, tmp_path / "work")
    assert bad.name in str(error.value)
    assert not (tmp_path / "work").exists()


def test_merge_overrides_file_locations_and_chain_references_reach_native_input(tmp_path):
    import yaml

    directory = tmp_path / "input"
    directory.mkdir()
    included = directory / "scaffold.yaml"
    included.write_text(
        "base: &base {id: R}\npath: model.cif\n"
        "include: [{chain: {<<: *base, id: S}}]\n"
    )
    root = directory / "root.yaml"
    root.write_text(
        "entities:\n"
        "  - protein: &chain {id: R, sequence: GG}\n"
        "  - protein: {<<: *chain, id: S}\n"
        "  - file: {path: scaffold.yaml}\n"
        "constraints:\n"
        "  - bond: {atom1: [R, 1, N], atom2: [S, 2, C]}\n"
        "leaving_atoms: [{atom: [S, 2, O]}]\n"
    )
    spec = {**_spec(tmp_path), "native": str(root)}
    invocation = boltzgen.prepare(spec, tmp_path / "work")
    argv = invocation.argv
    emitted = yaml.safe_load(Path(argv[argv.index("run") + 1]).read_text())
    expected = yaml.safe_load(root.read_text())
    expected["entities"][-1]["file"]["path"] = str(included)
    assert emitted == expected


def test_distinct_quoted_merge_key_and_yaml_merge_have_separate_meanings(tmp_path):
    import yaml

    path = tmp_path / "root.yaml"
    document = (
        "defaults: &defaults {id: Q, sequence: GG}\n"
        "entities: [{protein: {<<: *defaults, '<<': literal, id: R}}]\n"
    )
    path.write_text(document)
    invocation = boltzgen.prepare({**_spec(tmp_path), "native": path}, tmp_path / "work")
    assert yaml.safe_load((Path(invocation.cwd) / "input.yaml").read_text()) == yaml.safe_load(document)


def test_cold_and_resident_apply_the_same_precision_and_keep_sampling_overrides(tmp_path, monkeypatch):
    from protrelay.runtime.native._kernel_policy import require_selected_dtype
    from protrelay.tools.design.boltzgen import _boltzgen_driver as driver

    spec = {
        **_spec(tmp_path, controls=False),
        "dtype": "fp32", "use_kernels": "auto", "sampling_steps": 12, "recycling_steps": 2,
    }
    inv = boltzgen.prepare(spec, tmp_path / "attempt")
    receipt = tmp_path / "kernel-selection.json"
    calls = []

    def decide(backend, dtype, path):
        calls.append((backend, dtype, path))
        record = {
            "requested_dtype": dtype, "selected_dtype": dtype, "selected_kernel_backend": "reference",
        }
        path.write_text(json.dumps(record))
        return record

    policy = {
        "decision": decide,
        "verify_device": lambda decision: None,
        "require_selected_dtype": require_selected_dtype,
    }
    monkeypatch.setattr(driver.runpy, "run_path", lambda path: policy)
    for given in (None, receipt):
        args = list(inv.argv[1:])
        dtype = args[args.index("--auto-kernel-dtype") + 1]
        assert driver._select_kernels(args, given, dtype, tmp_path) == (receipt, False)
        assert args[args.index("--use_kernels") + 1] == "false"
        groups = [i for i, arg in enumerate(args) if arg == "--config"]
        sampling, precision = groups
        assert args[sampling + 1 : precision] == [
            "design", "sampling_steps=12", "recycling_steps=2", "data.num_workers=0",
        ]
        assert args[precision + 1 :] == ["design", "trainer.precision=32-true"]
    assert calls == [("boltzgen", "fp32", receipt)]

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

# Frozen copy of the table that was a Python literal in controls.py before the registry held it.
# Keys are relative to the imported boltzgen package directory.
FROZEN_VENDOR_HASHES = {
    "model/modules/utils.py": "4e495117a75f93a2d79b43e53a0192ae5d85946341201bd02fd2216e5d326bfc",
    "model/models/boltz.py": "349dd853fcf06d5816a44ec1b9f86c8f96f471d33a050d4ece1908dd7e2c0109",
    "data/parse/schema.py": "d5ed97ccdbe0bf4125ec1c778e934be0882dbec22f0cf9f6ff5afde8ab5a75fb",
    "data/parse/yaml.py": "8b6ef686cff334b7661c177bacf245d632a1db73e02460211021c5421f0e6317",
    "data/tokenize/tokenizer.py": "1de1517cb927e7f4b10c4199dd25f90b948d0a136db0c16b01f9b000d16fa9b6",
    "model/modules/masker.py": "d5d151cc49ec99820a170860825fb3a86fa22062f1120aa575e43a12fad0fb58",
    "model/modules/trunk.py": "873f8e7515041f31c1700dcee67e19255908706ddb465f7abf54a7dedb0f0257",
    "model/modules/encoders.py": "8a3cd3fab8480226b7666d3c0c5f53b42c0c8650f5bd47d94da1be7f958a0e7d",
    "data/parse/mmcif.py": "20c5e19a70915cdd30fdca3a7537777ac5d55762de39f28fec9c02c6d86678bc",
    "data/data.py": "214d7346745e4f0f652ce982dd2b70635272cb2380a3eb068a88de778b631951",
    "data/write/mmcif.py": "135d1b1d046cda4488b1cc60a96a548d82477058553c424902a5ee1bdd7f88c3",
    "model/modules/diffusion.py": "dc9b4a686cfc82578228956970b18dfcbcc272e0a33b4c6006c169c5395cfb3c",
    "data/feature/featurizer.py": "c5064e7a8419b7bbf6907bc00ee7026d3f864f42f9c954990c3469b4b373258b",
    "task/predict/data_from_yaml.py": "4dd518849cf70569d0c2005d6e34623ce547f7768981a180bf2b88c1f483f789",
    "task/predict/writer.py": "0723f59d6ef1fe1a288c03193023a9b36ae8b2eabcc733f881b5889e007ccf77",
    "model/loss/diffusion.py": "91a175d7506ab7e435271a9061b3e54e624aa29388265a5ee068495f575409de",
}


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


def test_registry_table_equals_the_frozen_literal():
    table = boltzgen_controls.vendor_hashes()
    assert table == FROZEN_VENDOR_HASHES
    assert list(table.items()) == list(FROZEN_VENDOR_HASHES.items())
    assert boltzgen_controls.vendor_hashes(REGISTERED_SHA) == table
    root, files = revisions.lock("boltzgen").select(REGISTERED_SHA).guarded
    assert root == GUARD_ROOT
    assert files == FROZEN_VENDOR_HASHES


def test_vendor_hashes_are_a_private_copy():
    first = boltzgen_controls.vendor_hashes()
    first["model/modules/utils.py"] = "0" * 64
    first.clear()
    assert boltzgen_controls.vendor_hashes() == FROZEN_VENDOR_HASHES


@pytest.mark.parametrize("source_sha", [None, REGISTERED_SHA])
def test_controls_json_bytes_equal_the_frozen_table(tmp_path, source_sha):
    invocation = boltzgen.prepare(_spec(tmp_path, source_sha=source_sha), tmp_path / "w")
    expected = {
        **CONTROLS,
        "schema": "protrelay-boltzgen-controls-v1",
        "vendor_sha256": FROZEN_VENDOR_HASHES,
        "adapter_sha256": {
            name: file_digest(Path(boltzgen.__file__).with_name(name)) for name in ADAPTER_FILES
        },
        "batch_size": 1,
        "multiplicity": 1,
    }
    written = _controls_file(invocation).read_bytes()
    assert written == json.dumps(expected, indent=2, allow_nan=False).encode()
    keys = list(json.loads(written))
    assert keys == [
        *CONTROLS,
        "schema",
        "vendor_sha256",
        "adapter_sha256",
        "batch_size",
        "multiplicity",
    ]
    assert list(json.loads(written)["vendor_sha256"]) == list(FROZEN_VENDOR_HASHES)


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
    assert boltzgen_controls.vendor_hashes(REGISTERED_SHA) == FROZEN_VENDOR_HASHES
    assert boltzgen_controls.vendor_hashes(OTHER_SHA) == second_table
    assert list(boltzgen_controls.vendor_hashes(OTHER_SHA)) == list(second_table)
    with pytest.raises(ValueError, match="declare runtime.source_sha"):
        boltzgen_controls.vendor_hashes()
    chosen = boltzgen.prepare(_spec(tmp_path, source_sha=OTHER_SHA), tmp_path / "second")
    assert json.loads(_controls_file(chosen).read_text())["vendor_sha256"] == second_table
    original = boltzgen.prepare(_spec(tmp_path, source_sha=REGISTERED_SHA), tmp_path / "first")
    assert json.loads(_controls_file(original).read_text())["vendor_sha256"] == (
        FROZEN_VENDOR_HASHES
    )
    with pytest.raises(UnregisteredRevision, match="second=" + OTHER_SHA):
        boltzgen_controls.vendor_hashes(REGISTERED_SHA[:12])


def test_unsupported_adapter_api_is_refused(boltzgen_lock):
    def bump(document):
        document["revisions"][0]["adapter_api"] = 2

    boltzgen_lock(bump)
    with pytest.raises(ValueError, match=r"needs adapter_api 2; this adapter serves \[1\]"):
        boltzgen_controls.vendor_hashes(REGISTERED_SHA)


def test_revision_without_a_package_guard_is_refused(boltzgen_lock):
    def drop(document):
        del document["revisions"][0]["guarded_files"]

    boltzgen_lock(drop)
    with pytest.raises(ValueError, match="imported boltzgen package"):
        boltzgen_controls.vendor_hashes()

    def move(document):
        document["revisions"][0]["guarded_files"]["root"] = "src/other"

    boltzgen_lock(move)
    with pytest.raises(ValueError, match="imported boltzgen package"):
        boltzgen_controls.vendor_hashes()


def _vendor_checkout():
    root = os.environ.get("PROTRELAY_TEST_VENDOR_ROOT")
    base = Path(root) if root else Path.home() / "data/research/rasraser/vendor"
    return base / "boltzgen"


def test_registered_hashes_match_a_real_checkout():
    checkout = _vendor_checkout()
    if not (checkout / GUARD_ROOT).is_dir():
        pytest.skip(f"No BoltzGen checkout at {checkout}")
    head = subprocess.run(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if head.returncode or head.stdout.strip() != REGISTERED_SHA:
        pytest.skip(f"{checkout} is not at the registered BoltzGen revision")
    package = checkout / GUARD_ROOT
    observed = {
        name: hashlib.sha256((package / name).read_bytes()).hexdigest()
        for name in boltzgen_controls.vendor_hashes(REGISTERED_SHA)
    }
    assert observed == FROZEN_VENDOR_HASHES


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

    monkeypatch.setattr(driver.runpy, "run_path", lambda path: {"decision": decide})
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

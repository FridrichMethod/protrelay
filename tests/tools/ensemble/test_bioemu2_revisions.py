"""Revision registry behavior of the BioEmu2 adapter.

These are fixture tests of the host adapter and of the driver's gate. None of them starts a
native process or loads a model, so they are not native GPU evidence.
"""

import copy
import json
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from protrelay import revisions
from protrelay.contracts import file_digest
from protrelay.tools.ensemble import bioemu2
from protrelay.tools.ensemble.bioemu2 import _bioemu2_driver as driver

SECOND = "b" * 40
REQUEST_KEYS = {
    "system",
    "profile",
    "precision",
    "model_identity",
    "chemistry_contract",
    "reference_structure",
    "input_identities",
    "msa",
    "source_dir",
    "checkpoint_path",
    "ccd_cache",
}
PROFILE = {
    "seeds": [123],
    "mode": "propagation",
    "lag_time_ns": 10.0,
    "trajectory_steps": 2,
    "num_steps": 5,
    "batch_size": 1,
}


# Read before any test redirects the registry, so helpers keep returning the shipped lock.
SHIPPED = json.loads(revisions.lock_path("bioemu2").read_text())
# The model identity carries the registered weights of the shipped revision.
WEIGHTS = {
    role: {"sha256": artifact["sha256"], "size": 1}
    for role, artifact in zip(
        ("checkpoint", "config"),
        (
            next(a for a in SHIPPED["revisions"][0]["artifacts"] if a["id"] == name)
            for name in ("checkpoint.ckpt", "config.yaml")
        ),
    )
}


def _real_document():
    return copy.deepcopy(SHIPPED)


def _first_sha():
    return SHIPPED["revisions"][0]["source"]["sha"]


def _two_revisions(second_api=1):
    """The shipped lock plus a second revision that differs only in id, sha and adapter_api."""
    document = _real_document()
    other = copy.deepcopy(document["revisions"][0])
    other["id"] = "v-second"
    other["adapter_api"] = second_api
    other["source"]["sha"] = SECOND
    document["revisions"].append(other)
    return document


@pytest.fixture
def use_lock(tmp_path, monkeypatch):
    """Point the host registry and the driver at a temporary lock.json."""
    path = tmp_path / "registry" / "lock.json"
    path.parent.mkdir()

    def install(document):
        path.write_text(json.dumps(document))
        monkeypatch.setattr(revisions, "lock_path", lambda tool: path)
        monkeypatch.setattr(driver, "_LOCK", path)
        revisions._lock.cache_clear()
        return path

    revisions._lock.cache_clear()
    yield install
    revisions._lock.cache_clear()


def _spec(root, sha, *, identity_file=False):
    root.mkdir(parents=True, exist_ok=True)
    reference = root / "reference.cif"
    reference.write_text("data_model\n")
    atoms = [["A", 1, "ALA", "CA", "C"]]
    chemistry = root / "mapping.json"
    chemistry.write_text(json.dumps({"source_sha256": file_digest(reference), "atom_order": atoms}))
    msa = root / "a.a3m"
    msa.write_text(">query\nA\n")
    runtime = {k: str(root / k) for k in ("source_dir", "checkpoint_path", "ccd_cache")}
    spec = {
        "components": [{"instance_id": "A", "kind": "protein", "value": "A", "role": "probe"}],
        "msa": {"A": str(msa)},
        "reference_structure": str(reference),
        "chemistry_contract": str(chemistry),
        "runtime": runtime,
        "profile": dict(PROFILE),
    }
    identity = {"source_sha": sha, "assets": copy.deepcopy(WEIGHTS)}
    if identity_file:
        runtime["asset_identity"] = str(root / "identity.json")
        Path(runtime["asset_identity"]).write_text(json.dumps(identity))
    else:
        spec["model_identity"] = identity
    return spec, atoms


def _finish(inv, atoms, sha, times=(0, 10000, 20000)):
    """Write a complete native readout whose receipt names source revision `sha`."""
    directory = Path(inv.expected["123/coordinates.npz"]).parent
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "atoms.json").write_text(json.dumps({"atom_order": atoms}))
    (directory / "physicality.json").write_text(
        json.dumps([{"frame": i, "status": "passed", "reason": None} for i in range(3)])
    )
    for name in ("samples.xtc", "topology.cif"):
        (directory / name).write_text("fixture")
    np.savez(
        directory / "coordinates.npz",
        coordinates_nm=np.zeros((3, 1, 3)),
        time_ps=np.asarray(times),
        reference_nm=np.zeros((1, 3)),
    )
    Path(inv.expected["receipt"]).write_text(
        json.dumps(
            {
                "request_sha256": inv.settings["request_sha256"],
                "source_sha": sha,
                "resolved_profile": inv.settings["profile"],
                "runs": [{"seed": 123, "raw_frames": 3}],
            }
        )
    )


# Host adapter: prepare


def test_prepare_refuses_unregistered_revision(tmp_path):
    spec, _ = _spec(tmp_path, "c" * 40)
    with pytest.raises(revisions.UnregisteredRevision, match="not registered") as caught:
        bioemu2.prepare(spec, tmp_path / "run")
    assert _first_sha() in str(caught.value)
    assert not (tmp_path / "run" / "request.json").exists()


@pytest.mark.parametrize("variant", ["prefix", "upper", "empty"])
def test_prepare_selects_by_the_exact_full_sha(tmp_path, variant):
    sha = {"prefix": _first_sha()[:12], "upper": _first_sha().upper(), "empty": ""}[variant]
    spec, _ = _spec(tmp_path, sha)
    with pytest.raises(revisions.UnregisteredRevision):
        bioemu2.prepare(spec, tmp_path / "run")


@pytest.mark.parametrize("identity_file", [False, True])
def test_prepare_accepts_registered_revision_and_keeps_the_request_shape(tmp_path, identity_file):
    spec, _ = _spec(tmp_path, _first_sha(), identity_file=identity_file)
    inv = bioemu2.prepare(spec, tmp_path / "run")
    path = Path(inv.settings["request"])
    request = json.loads(path.read_bytes())
    assert set(request) == REQUEST_KEYS
    assert request["model_identity"] == {"source_sha": _first_sha(), "assets": WEIGHTS}
    assert path.read_bytes() == json.dumps(request, sort_keys=True, allow_nan=False).encode()
    assert inv.settings["request_sha256"] == file_digest(path)


def test_prepare_refuses_an_adapter_api_the_adapter_does_not_serve(tmp_path, use_lock):
    use_lock(_two_revisions(second_api=2))
    spec, _ = _spec(tmp_path / "second", SECOND)
    with pytest.raises(ValueError, match=r"needs adapter_api 2; this adapter serves \[1\]"):
        bioemu2.prepare(spec, tmp_path / "second" / "run")
    assert not (tmp_path / "second" / "run" / "request.json").exists()
    # The earlier revision of the same lock is unaffected.
    spec, _ = _spec(tmp_path / "first", _first_sha())
    bioemu2.prepare(spec, tmp_path / "first" / "run")


def test_prepare_accepts_every_registered_revision_when_several_exist(tmp_path, use_lock):
    use_lock(_two_revisions())
    for name, sha in (("first", _first_sha()), ("second", SECOND)):
        spec, _ = _spec(tmp_path / name, sha)
        inv = bioemu2.prepare(spec, tmp_path / name / "run")
        assert (
            json.loads(Path(inv.settings["request"]).read_text())["model_identity"]["source_sha"]
            == sha
        )


# Host adapter: collect


def test_receipt_of_an_earlier_revision_verifies_after_a_second_is_registered(tmp_path, use_lock):
    spec, atoms = _spec(tmp_path / "first", _first_sha())
    inv = bioemu2.prepare(spec, tmp_path / "first" / "run")
    _finish(inv, atoms, _first_sha())
    assert bioemu2.collect(inv, "m").state == "complete"

    use_lock(_two_revisions())
    assert bioemu2.collect(inv, "m").state == "complete"

    spec, atoms = _spec(tmp_path / "second", SECOND)
    later = bioemu2.prepare(spec, tmp_path / "second" / "run")
    _finish(later, atoms, SECOND)
    assert bioemu2.collect(later, "m").state == "complete"
    assert bioemu2.collect(inv, "m").state == "complete"


def test_receipt_must_name_the_revision_the_stored_request_declares(tmp_path, use_lock):
    use_lock(_two_revisions())
    spec, atoms = _spec(tmp_path, _first_sha())
    inv = bioemu2.prepare(spec, tmp_path / "run")
    _finish(inv, atoms, SECOND)  # registered, but not the revision this request declares
    result = bioemu2.collect(inv, "m")
    assert result.state == "failed"
    reason = result.metadata["reason"]
    assert f"receipt source_sha '{SECOND}' differs from the stored request's" in reason
    assert _first_sha() in reason


def test_receipt_of_an_unknown_revision_is_refused(tmp_path):
    spec, atoms = _spec(tmp_path, _first_sha())
    inv = bioemu2.prepare(spec, tmp_path / "run")
    _finish(inv, atoms, "d" * 40)
    result = bioemu2.collect(inv, "m")
    assert result.state == "failed"
    assert f"receipt source_sha '{'d' * 40}' differs" in result.metadata["reason"]


def test_receipt_revision_must_still_be_registered(tmp_path, use_lock):
    use_lock(_two_revisions())
    spec, atoms = _spec(tmp_path, SECOND)
    inv = bioemu2.prepare(spec, tmp_path / "run")
    _finish(inv, atoms, SECOND)
    assert bioemu2.collect(inv, "m").state == "complete"

    use_lock(_real_document())  # the revision the request and receipt agree on is gone
    result = bioemu2.collect(inv, "m")
    assert result.state == "failed"
    assert "not registered" in result.metadata["reason"]


def test_stored_request_cannot_be_rewritten_to_declare_another_revision(tmp_path, use_lock):
    use_lock(_two_revisions())
    spec, atoms = _spec(tmp_path, _first_sha())
    inv = bioemu2.prepare(spec, tmp_path / "run")
    _finish(inv, atoms, SECOND)
    path = Path(inv.settings["request"])
    request = json.loads(path.read_text())
    request["model_identity"]["source_sha"] = SECOND
    path.write_text(json.dumps(request, sort_keys=True, allow_nan=False))
    result = bioemu2.collect(inv, "m")
    assert result.state == "failed"
    assert result.metadata["reason"] == "Stored BioEmu2 request bytes changed"


def test_missing_receipt_is_still_missing(tmp_path):
    spec, _ = _spec(tmp_path, _first_sha())
    inv = bioemu2.prepare(spec, tmp_path / "run")
    assert bioemu2.collect(inv, "m").state == "missing"


# Driver: registry reader and gate


def _lock_file(tmp_path, document, name="lock.json"):
    path = tmp_path / name
    path.write_text(json.dumps(document))
    return path


def test_driver_reads_the_same_revisions_as_the_host_registry():
    host = [(r.id, r.sha, r.adapter_api) for r in revisions.lock("bioemu2").revisions]
    assert driver.registered_revisions() == host
    assert driver._LOCK == Path(driver.__file__).absolute().with_name("lock.json")
    assert driver._LOCK.is_file()


def test_driver_source_sha_is_derived_from_the_lock(use_lock):
    use_lock(_real_document())
    assert driver.SOURCE_SHA == _first_sha()
    use_lock(_two_revisions())
    with pytest.raises(AttributeError, match="ambiguous with 2"):
        driver.SOURCE_SHA  # noqa: B018
    with pytest.raises(AttributeError, match="no attribute 'OTHER'"):
        driver.OTHER  # noqa: B018


def test_driver_selects_exactly_a_registered_adapter_api_supported_revision(tmp_path):
    document = _two_revisions(second_api=2)
    path = _lock_file(tmp_path, document)
    assert driver.select_revision(_first_sha(), path) == document["revisions"][0]["id"]
    with pytest.raises(ValueError, match=r"adapter_api 2.*supports \[1\]"):
        driver.select_revision(SECOND, path)
    with pytest.raises(ValueError, match="differs from audited request") as caught:
        driver.select_revision(_first_sha()[:12], path)
    assert _first_sha() in str(caught.value) and SECOND in str(caught.value)
    assert repr(_first_sha()[:12]) in str(caught.value)
    with pytest.raises(ValueError, match="not registered"):
        driver.select_revision(None, path)


BAD_LOCKS = {
    "bool-api": lambda d: d["revisions"][0].update(adapter_api=True),
    "schema-1": lambda d: d.update(schema_version=1),
    "no-revisions": lambda d: d.update(revisions=[]),
    "no-sha": lambda d: d["revisions"][0]["source"].pop("sha"),
}


@pytest.mark.parametrize("name", BAD_LOCKS)
def test_driver_refuses_an_unusable_lock(tmp_path, name):
    document = _real_document()
    BAD_LOCKS[name](document)
    with pytest.raises(ValueError):
        driver.select_revision(_first_sha(), _lock_file(tmp_path, document))


def test_driver_refuses_duplicate_keys_and_an_absent_lock(tmp_path):
    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text('{"schema_version": 2, "schema_version": 2, "revisions": []}')
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        driver.registered_revisions(duplicate)
    with pytest.raises(ValueError, match="Invalid revision lock"):
        driver.registered_revisions(tmp_path / "absent.json")


def _git(path, *args):
    result = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
        + ["-c", "commit.gpgsign=false", "-C", str(path), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


@pytest.fixture
def checkout(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    _git(source, "init", "-q")
    (source / "tracked.txt").write_text("clean\n")
    _git(source, "add", "tracked.txt")
    _git(source, "commit", "-q", "-m", "fixture")
    return source, _git(source, "rev-parse", "HEAD")


def _runtime_request(tmp_path, source, declared):
    return {
        "source_dir": str(source),
        "checkpoint_path": str(tmp_path / "checkpoint.ckpt"),
        "ccd_cache": str(tmp_path / "ccd"),
        "precision": "bf16-mixed",
        "model_identity": {"source_sha": declared, "assets": {}},
    }


def _lock_for(head, api=1):
    document = _real_document()
    document["revisions"][0]["source"]["sha"] = head
    document["revisions"][0]["adapter_api"] = api
    return document


def test_runtime_refuses_a_checkout_that_is_not_registered(tmp_path, checkout, use_lock):
    source, head = checkout
    use_lock(_real_document())
    with pytest.raises(ValueError, match="differs from audited request"):
        driver.Runtime(_runtime_request(tmp_path, source, head))


def test_runtime_refuses_an_adapter_api_it_cannot_serve(tmp_path, checkout, use_lock):
    source, head = checkout
    use_lock(_lock_for(head, api=2))
    with pytest.raises(ValueError, match=r"adapter_api 2.*supports \[1\]"):
        driver.Runtime(_runtime_request(tmp_path, source, head))


def test_runtime_refuses_a_request_that_declares_another_revision(tmp_path, checkout, use_lock):
    source, head = checkout
    use_lock(_lock_for(head))
    with pytest.raises(ValueError, match=f"is at {head}, not the requested source_sha"):
        driver.Runtime(_runtime_request(tmp_path, source, _first_sha()))
    request = _runtime_request(tmp_path, source, head)
    del request["model_identity"]["source_sha"]
    with pytest.raises(ValueError, match="not the requested source_sha None"):
        driver.Runtime(request)


def test_runtime_refuses_uncommitted_changes_of_a_registered_checkout(tmp_path, checkout, use_lock):
    source, head = checkout
    use_lock(_lock_for(head))
    (source / "tracked.txt").write_text("edited\n")
    with pytest.raises(ValueError, match="uncommitted changes"):
        driver.Runtime(_runtime_request(tmp_path, source, head))


def test_runtime_passes_the_revision_gate_for_a_registered_clean_checkout(
    tmp_path, checkout, use_lock
):
    source, head = checkout
    use_lock(_lock_for(head))
    # The first check after the gate is the checkpoint path, which does not exist here.
    with pytest.raises(FileNotFoundError):
        driver.Runtime(_runtime_request(tmp_path, source, head))


# Driver: standalone use without protrelay


def _isolated(code, *args):
    """Run code in a fresh interpreter in which protrelay cannot be imported."""
    prefix = 'import sys; sys.modules["protrelay"] = None\n'
    return subprocess.run(
        [sys.executable, "-I", "-c", prefix + textwrap.dedent(code), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def test_driver_loads_by_path_without_protrelay():
    host = [[r.id, r.sha, r.adapter_api] for r in revisions.lock("bioemu2").revisions]
    out = _isolated(
        """
        import importlib.util, json
        spec = importlib.util.spec_from_file_location("_bioemu2_driver", sys.argv[1])
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        print(json.dumps(module.registered_revisions()))
        """,
        driver.__file__,
    )
    assert json.loads(out) == host


def test_driver_loads_in_the_resident_synthetic_package_without_protrelay():
    adapter_dir = str(Path(driver.__file__).parent)
    out = _isolated(
        """
        import importlib, types
        package = types.ModuleType("_protrelay_native")
        package.__path__ = [sys.argv[1]]
        sys.modules[package.__name__] = package
        module = importlib.import_module("_protrelay_native._resident_bioemu2")
        driver = sys.modules["_protrelay_native._bioemu2_driver"]
        print(driver._LOCK, hasattr(module, "Adapter"), len(driver.registered_revisions()))
        """,
        adapter_dir,
    )
    lock, has_adapter, count = out.split()
    assert Path(lock) == Path(adapter_dir) / "lock.json"
    assert has_adapter == "True"
    assert int(count) == len(revisions.lock("bioemu2").revisions)


def test_driver_script_starts_without_protrelay():
    out = _isolated(
        """
        import runpy
        sys.argv = [sys.argv[1], "--help"]
        try:
            runpy.run_path(sys.argv[0], run_name="__main__")
        except SystemExit as stop:
            assert stop.code == 0
        """,
        driver.__file__,
    )
    assert "--request" in out


@pytest.mark.parametrize("identity", [{}, {"source_sha": None}, {"source_sha": 7}])
def test_prepare_refuses_an_identity_without_a_registered_source_sha(tmp_path, identity):
    spec, _ = _spec(tmp_path, _first_sha())
    spec["model_identity"] = {**identity, "assets": copy.deepcopy(WEIGHTS)}
    with pytest.raises(revisions.UnregisteredRevision, match="not registered") as caught:
        bioemu2.prepare(spec, tmp_path / "run")
    assert _first_sha() in str(caught.value)
    assert not (tmp_path / "run" / "request.json").exists()


@pytest.mark.parametrize("role", ["checkpoint", "config"])
def test_prepare_refuses_weights_the_revision_does_not_register(tmp_path, role):
    spec, _ = _spec(tmp_path, _first_sha())
    spec["model_identity"]["assets"][role]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match=f"{role} sha256 '0+' differs from"):
        bioemu2.prepare(spec, tmp_path / "run")
    del spec["model_identity"]["assets"][role]
    with pytest.raises(ValueError, match=f"{role} sha256 None differs from"):
        bioemu2.prepare(spec, tmp_path / "missing")


def test_prepare_refuses_an_unregistered_model_name(tmp_path):
    spec, _ = _spec(tmp_path, _first_sha())
    spec["model_identity"]["name"] = "bioemu2-other"
    with pytest.raises(ValueError, match="'bioemu2-other' is not registered"):
        bioemu2.prepare(spec, tmp_path / "run")
    spec["model_identity"]["name"] = "bioemu2-preview"
    bioemu2.prepare(spec, tmp_path / "named")


def test_missing_stored_request_of_an_invalid_receipt_is_a_failure(tmp_path):
    spec, atoms = _spec(tmp_path, _first_sha())
    inv = bioemu2.prepare(spec, tmp_path / "run")
    _finish(inv, atoms, SECOND)
    Path(inv.settings["request"]).unlink()
    result = bioemu2.collect(inv, "member")
    assert result.state == "failed"
    assert "Stored BioEmu2 request" in result.metadata["reason"]

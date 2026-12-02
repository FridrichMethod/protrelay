"""Bindings and specs written for the 75cc0f72 build against the registry of the installed build.

The installed build selects a vendor revision from ``lock.json`` and the worker refuses a
checkout whose revision is not registered. These tests pin what an older binding or spec still
does: which ones the worker and the adapters accept unchanged, and which ones are refused on
purpose. ``registry_baseline.json`` holds what the 75cc0f72 locks and controls declared. Fixture
evidence only: no native process starts.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
BASELINE = json.loads((HERE / "registry_baseline.json").read_text())
TOOLS = sorted(BASELINE["tools"])
SERVED = frozenset({1})


def _lock(tool):
    from protrelay import revisions

    return revisions.lock(tool)


def _legacy(tool):
    return BASELINE["tools"][tool]


def _binding(tool, revision, *, checkout="/vendor", **native):
    source = {} if revision is None else {"revision": revision}
    if checkout is not None:
        source["checkout"] = checkout
    return {"kind": "venv", "source": source, "native": native}


def _run(tmp_path, monkeypatch, tool, binding):
    """Run one member through the worker with an adapter whose prepare only records the call."""
    from protrelay import runtime, tools
    from protrelay.execution import run_worker
    from protrelay.execution.worker import write_json

    prepared = []

    def prepare(spec, workdir):
        prepared.append(workdir)
        raise RuntimeError("reached prepare")

    module = SimpleNamespace(ADAPTER_API=SERVED, prepare=prepare)
    monkeypatch.setattr(tools, "adapter", lambda _: module)
    monkeypatch.setattr(runtime, "run_resident", lambda *a, **k: pytest.fail("dispatched"))
    shard = {
        "schema_version": 1,
        "shard_id": "fold",
        "tool": tool,
        "attempt": "registry",
        "protocol": {"dtype": "cpu"},
        "binding": binding,
        "members": [{"member_id": "a", "spec": {}}],
        "requirements": {"size": 1, "stageable_sites": ["local"]},
        "output_dir": str(tmp_path / "out"),
        "timeout": 20,
    }
    path = tmp_path / "shard.json"
    write_json(path, shard)
    return prepared, lambda: run_worker(path)


def test_the_baseline_names_every_vendored_tool():
    from protrelay.tools import TOOLS as LABELS

    assert BASELINE["legacy_source_sha"] == "75cc0f72264754cf9bb6e29a8a85395b436c04ee"
    # Only ColabFold has no vendor source; the two ESMFold2 and the two stability labels share
    # one package each.
    packages = {LABELS[tool] for tool in TOOLS}
    assert {LABELS[label] for label in LABELS if label != "colabfold"} == packages


@pytest.mark.parametrize("tool", TOOLS)
def test_the_legacy_revision_stays_registered_with_its_models(tool):
    legacy = _legacy(tool)
    revision = _lock(tool).select(legacy["source_sha"])
    assert revision.sha == legacy["source_sha"]
    assert list(revision.model_ids) == legacy["models"]
    assert revision.adapter_api in SERVED


@pytest.mark.parametrize("tool", [t for t in TOOLS if _legacy(t)["profiles"]])
def test_the_legacy_install_profiles_name_the_legacy_resolution_directories(tool):
    from protrelay import revisions
    from protrelay.provision import install_plan

    legacy = _legacy(tool)
    revision = _lock(tool).select(legacy["source_sha"])
    assert sorted(revision.environments) == legacy["profiles"]
    for profile, relative in revision.environments.items():
        assert relative == f"locks/{profile}"
        resolution = revisions.lock_path(tool).parent / relative / "resolution.json"
        record = json.loads(resolution.read_text())
        assert (record["profile"], record["source_sha"]) == (profile, legacy["source_sha"])
    plan = install_plan(tool)
    assert plan["locked_profiles"] == legacy["profiles"]
    assert legacy["source_sha"] in {row["source_sha"] for row in plan["revisions"]}


def test_the_registered_boltzgen_hashes_are_the_ones_the_controls_embedded():
    legacy = BASELINE["boltzgen_vendor_hashes"]
    revision = _lock("boltzgen").select(_legacy("boltzgen")["source_sha"])
    root, registered = revision.guarded
    assert root.endswith("boltzgen")
    assert registered == legacy
    assert list(registered) == list(legacy)


@pytest.mark.parametrize("tool", TOOLS)
def test_a_binding_that_declares_no_revision_reaches_prepare(tool, tmp_path, monkeypatch):
    for index, binding in enumerate(
        [
            {"kind": "venv", "entrypoint": "/venv/bin/python"},
            _binding(tool, None, checkout="/vendor"),
            _binding(tool, _legacy(tool)["source_sha"], checkout=None),
        ]
    ):
        (tmp_path / str(index)).mkdir()
        prepared, run = _run(tmp_path / str(index), monkeypatch, tool, binding)
        document = run()
        assert len(prepared) == 1
        assert [r["state"] for r in document["results"]] == ["failed"]


@pytest.mark.parametrize("tool", TOOLS)
def test_a_checkout_at_the_legacy_revision_reaches_prepare(tool, tmp_path, monkeypatch):
    sha = _legacy(tool)["source_sha"]
    prepared, run = _run(tmp_path, monkeypatch, tool, _binding(tool, sha, source_sha=sha))
    document = run()
    assert len(prepared) == 1
    assert [r["state"] for r in document["results"]] == ["failed"]


@pytest.mark.parametrize("revision", ["0" * 40, "revision", "v1.2.0"])
def test_a_checkout_at_an_unregistered_revision_is_refused_before_prepare(
    revision, tmp_path, monkeypatch
):
    """The one disclosed difference: 75cc0f72 prepared against any declared checkout."""
    from protrelay import revisions

    prepared, run = _run(tmp_path, monkeypatch, "opendde", _binding("opendde", revision))
    with pytest.raises(revisions.UnregisteredRevision, match="not registered"):
        run()
    assert prepared == []
    assert not list((tmp_path / "out").rglob("results.json"))


def test_a_binding_whose_two_revision_declarations_disagree_is_refused(tmp_path, monkeypatch):
    sha = _legacy("opendde")["source_sha"]
    prepared, run = _run(
        tmp_path, monkeypatch, "opendde", _binding("opendde", sha, source_sha="0" * 40)
    )
    with pytest.raises(ValueError, match="native.source_sha .* differs from source.revision"):
        run()
    assert prepared == []


def test_a_spec_without_source_sha_selects_the_legacy_revision_while_it_is_alone():
    from protrelay.tools.design import boltzgen
    from protrelay.tools.fold import opendde

    sha = _legacy("boltzgen")["source_sha"]
    assert boltzgen.registered_revision(None).sha == boltzgen.registered_revision(sha).sha == sha
    assert opendde._model_name({}) == opendde._model_name(
        {"runtime": {"source_sha": _legacy("opendde")["source_sha"]}}
    )
    assert opendde._model_name({}) == _legacy("opendde")["models"][0]


def test_a_spec_at_an_unregistered_source_is_refused_by_the_adapters():
    from protrelay import revisions
    from protrelay.tools.design import boltzgen
    from protrelay.tools.fold import opendde

    with pytest.raises(revisions.UnregisteredRevision, match="not registered"):
        boltzgen.registered_revision("0" * 40)
    with pytest.raises(revisions.UnregisteredRevision, match="not registered"):
        opendde._model_name({"runtime": {"source_sha": "0" * 40}})


def test_a_spec_without_source_sha_needs_a_declaration_once_two_revisions_exist():
    """The implicit choice of the only revision ends when a second revision is registered."""
    from protrelay import revisions

    registry = _lock("opendde")
    document = json.loads(json.dumps(registry.raw))
    second = json.loads(json.dumps(document["revisions"][0]))
    second["id"] = "next"
    second["source"]["sha"] = "1" * 40
    document["revisions"].append(second)
    both = revisions.parse_lock(json.dumps(document), "opendde")
    assert both.select(_legacy("opendde")["source_sha"]).id == registry.sole().id
    with pytest.raises(ValueError, match="declare runtime.source_sha"):
        both.resolve(None)

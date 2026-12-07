"""The worker ties a binding's declared vendor revision to the tool's revision registry.

Fixture evidence only: no native process starts.
"""

from types import SimpleNamespace

import pytest

from protrelay import revisions
from protrelay.execution import run_worker
from protrelay.execution.protocol import bound_native, check_source_revision
from protrelay.execution.worker import write_json

REGISTERED = revisions.lock("opendde").sole()
SERVED = frozenset({2})


def binding(revision=REGISTERED.sha, *, checkout="/vendor/opendde", **native):
    source = {"revision": revision}
    if checkout is not None:
        source["checkout"] = checkout
    return {"kind": "venv", "source": source, "native": native}


def test_a_registered_checkout_revision_is_returned():
    assert check_source_revision("opendde", binding(), SERVED).sha == REGISTERED.sha
    declared = binding(source_sha=REGISTERED.sha, model_name="opendde_v2")
    declared["source"]["model_name"] = "opendde_v2"
    assert check_source_revision("opendde", declared, SERVED).id == REGISTERED.id


@pytest.mark.parametrize("revision", ["0" * 40, REGISTERED.sha[:12], REGISTERED.id])
def test_an_unregistered_checkout_revision_is_refused(revision):
    with pytest.raises(revisions.UnregisteredRevision, match="not registered"):
        check_source_revision("opendde", binding(revision), SERVED)


def test_a_revision_the_adapter_does_not_serve_is_refused():
    with pytest.raises(ValueError, match=r"needs adapter_api 2; this adapter serves \[1\]"):
        check_source_revision("opendde", binding(), frozenset({1}))


def test_native_and_source_declarations_must_agree():
    with pytest.raises(ValueError, match="native.source_sha .* differs from source.revision"):
        check_source_revision("opendde", binding(source_sha="0" * 40), SERVED)
    named = binding(model_name="opendde_v2")
    named["source"]["model_name"] = "opendde_v1"
    with pytest.raises(ValueError, match="native.model_name 'opendde_v2' differs"):
        check_source_revision("opendde", named, SERVED)


def test_a_binding_selects_the_model_only_of_a_tool_that_declares_it():
    assert bound_native("opendde", binding()) == {"source_sha": REGISTERED.sha}
    stated = binding(source_sha="0" * 40)
    stated["source"]["model_name"] = "opendde_v1"
    # The native statements win; check_source_revision, not the resolver, refuses the conflict.
    assert bound_native("opendde", stated) == {"source_sha": "0" * 40, "model_name": "opendde_v1"}
    assert bound_native("boltz", binding()) == {}


def test_unchecked_bindings_return_nothing():
    # No checkout or no declared revision: launch has nothing to compare HEAD with.
    assert check_source_revision("opendde", binding(checkout=None), SERVED) is None
    assert check_source_revision("opendde", binding(None), SERVED) is None
    # Tools without a revision registry are not checked here.
    assert check_source_revision("colabfold", binding("0" * 40), None) is None


def test_the_worker_refuses_an_unregistered_revision_before_preparing(tmp_path, monkeypatch):
    from protrelay import runtime, tools

    module = SimpleNamespace(
        ADAPTER_API=SERVED,
        prepare=lambda spec, cwd: pytest.fail("an unregistered revision was prepared"),
    )
    monkeypatch.setattr(tools, "adapter", lambda _: module)
    monkeypatch.setattr(runtime, "run_resident", lambda *a, **k: pytest.fail("dispatched"))
    shard = {
        "schema_version": 2,
        "kind": "shard",
        "shard_id": "fold",
        "tool": "opendde",
        "attempt": "registry",
        "protocol": {"dtype": "bf16", "model_assets": "1" * 64},
        "binding": binding("0" * 40),
        "members": [{"member_id": "a", "spec": {}}],
        "requirements": {"size": 1, "stageable_sites": ["local"]},
        "output_dir": str(tmp_path / "out"),
        "timeout": 20,
    }
    path = tmp_path / "shard.json"
    write_json(path, shard)
    with pytest.raises(revisions.UnregisteredRevision, match="not registered"):
        run_worker(path)

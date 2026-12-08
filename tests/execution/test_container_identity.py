"""A worker is tied to the container identity its binding states.

Fixture evidence: the launcher environment is a fake mapping, the native process is a
stand-in and no container runtime is involved.
"""

import sys
from types import SimpleNamespace

import pytest

from protrelay import runtime, tools
from protrelay.contracts import ToolResult
from protrelay.execution import run_worker
from protrelay.execution.worker import write_json
from protrelay.runtime import Run, check_container

IDENTITY = {"image": "1" * 64, "controller": "2" * 64, "bundles": {"/assets/fold": "3" * 64}}
ENV = {
    "PROTRELAY_CONTAINER_IMAGE": "1" * 64,
    "PROTRELAY_CONTAINER_CONTROLLER": "2" * 64,
    "PROTRELAY_CONTAINER_BUNDLES": "/assets/fold=" + "3" * 64,
    "PROTRELAY_CONTAINER_LABEL": "fold",
    "PROTRELAY_CONTAINER_NODE": "node1",
    "PROTRELAY_CONTAINER_GPU_MODEL": "",
    "PROTRELAY_CONTAINER_SEED": "",
}


def test_matching_identity_is_returned():
    seen = check_container({"source": {"container": IDENTITY}}, ENV)
    assert seen == IDENTITY | {
        "label": "fold",
        "node": "node1",
        "gpu_model": None,
        "seed": None,
        "project": None,
    }
    env = ENV | {"PROTRELAY_CONTAINER_GPU_MODEL": "gpu-model", "PROTRELAY_CONTAINER_SEED": "4" * 64}
    seen = check_container({"source": {"container": IDENTITY}}, env)
    assert (seen["gpu_model"], seen["seed"]) == ("gpu-model", "4" * 64)
    two = {"/assets/a": "5" * 64, "/assets/b": "6" * 64}
    env = ENV | {"PROTRELAY_CONTAINER_BUNDLES": f"/assets/a={'5' * 64},/assets/b={'6' * 64}"}
    assert check_container({"source": {"container": IDENTITY | {"bundles": two}}}, env)[
        "bundles"
    ] == two
    none = ENV | {"PROTRELAY_CONTAINER_BUNDLES": ""}
    assert check_container({"source": {"container": IDENTITY | {"bundles": {}}}}, none)[
        "bundles"
    ] == {}


def test_the_project_directory_is_recorded_and_not_compared():
    env = ENV | {"PROTRELAY_CONTAINER_PROJECT": "/site/demo/repo"}
    seen = check_container({"source": {"container": IDENTITY}}, env)
    assert seen["project"] == "/site/demo/repo"
    assert check_container({"source": {"container": IDENTITY}}, ENV)["project"] is None
    empty = ENV | {"PROTRELAY_CONTAINER_PROJECT": ""}
    assert check_container({"source": {"container": IDENTITY}}, empty)["project"] is None


def test_identity_is_both_or_neither():
    assert check_container({"source": {}}, {}) is None
    for binding, env in (({"source": {"container": IDENTITY}}, {}), ({"source": {}}, ENV)):
        with pytest.raises(ValueError, match="together"):
            check_container(binding, env)


@pytest.mark.parametrize(("key", "name"), [("image", "IMAGE"), ("controller", "CONTROLLER")])
def test_a_different_digest_is_refused(key, name):
    env = ENV | {f"PROTRELAY_CONTAINER_{name}": "9" * 64}
    with pytest.raises(ValueError, match=f"Container {key} differs"):
        check_container({"source": {"container": IDENTITY}}, env)
    with pytest.raises(ValueError, match=f"Container {key} differs"):
        check_container({"source": {"container": IDENTITY | {key: "9" * 64}}}, ENV)


def test_a_different_bundle_set_is_refused():
    binding = {"source": {"container": IDENTITY}}
    extra = "/assets/fold=" + "3" * 64 + ",/assets/more=" + "4" * 64
    for bundles in (extra, "", "/assets/fold=" + "4" * 64, "/assets/other=" + "3" * 64):
        env = ENV | {"PROTRELAY_CONTAINER_BUNDLES": bundles}
        with pytest.raises(ValueError, match="Container bundles differs"):
            check_container(binding, env)


def test_a_guest_with_an_equals_sign_matches():
    bundles = {"/assets/a=b": "5" * 64, "/assets/fold": "3" * 64}
    env = ENV | {"PROTRELAY_CONTAINER_BUNDLES": f"/assets/a=b={'5' * 64},/assets/fold={'3' * 64}"}
    seen = check_container({"source": {"container": IDENTITY | {"bundles": bundles}}}, env)
    assert seen["bundles"] == bundles


def _shard(tmp_path, monkeypatch, *, environ):
    """Write one colabfold member whose binding states IDENTITY, with a stand-in native run."""
    calls = []
    module = SimpleNamespace(
        prepare=tools.adapter("colabfold").prepare,
        collect=lambda inv, member: ToolResult(member, "colabfold", "complete"),
    )
    monkeypatch.setattr(tools, "adapter", lambda _: module)

    def resident(binding, invs, **kw):
        calls.append(invs)
        return [Run(0, "", "", {}) for _ in invs]

    monkeypatch.setattr(runtime, "run_resident", resident)
    for name in (*ENV, "PROTRELAY_CONTAINER_PROJECT"):
        monkeypatch.delenv(name, raising=False)
    for name, value in environ.items():
        monkeypatch.setenv(name, value)
    shard = {
        "schema_version": 2,
        "kind": "shard",
        "shard_id": "msa",
        "attempt": "a",
        "tool": "colabfold",
        "protocol": {"mode": "query-only"},
        "binding": {
            "kind": "executable",
            "entrypoint": sys.executable,
            "source": {"container": IDENTITY},
        },
        "members": [
            {
                "member_id": "m",
                "spec": {"mode": "query-only", "chains": [{"id": "E", "sequence": "AGT"}]},
            }
        ],
        "requirements": {"size": 3, "stageable_sites": ["local"]},
        "output_dir": str(tmp_path / "out"),
        "timeout": 20,
    }
    manifest = tmp_path / "shard.json"
    write_json(manifest, shard)
    return manifest, calls


def test_worker_refuses_before_any_member_runs(tmp_path, monkeypatch):
    manifest, calls = _shard(tmp_path, monkeypatch, environ={})
    with pytest.raises(ValueError, match="together"):
        run_worker(manifest)
    assert calls == []
    attempt = tmp_path / "out" / "a"
    assert not list(attempt.glob("members/*.json"))
    assert not (attempt / "prepared").exists()
    assert not (attempt / "results.json").exists()


def test_worker_records_the_observed_identity(tmp_path, monkeypatch):
    manifest, calls = _shard(tmp_path, monkeypatch, environ=ENV)
    (row,) = run_worker(manifest)["results"]
    assert len(calls) == 1
    assert row["state"] == "complete"
    execution = row["metadata"]["execution"]
    assert execution["container"]["node"] == "node1"
    assert execution["container"] == IDENTITY | {
        "label": "fold",
        "node": "node1",
        "gpu_model": None,
        "seed": None,
        "project": None,
    }
    assert "policy" in execution

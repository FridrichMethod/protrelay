"""The worker records the source policy it verified.

Fixture evidence: git runs on repositories created by the test, the native process is a
stand-in, and no vendor installation is involved.
"""

import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from protrelay import runtime, tools
from protrelay.contracts import ToolResult
from protrelay.execution import run_worker, settings_report
from protrelay.execution.protocol import input_evidence
from protrelay.execution.worker import write_json
from protrelay.runtime import Run


def git(root, *args):
    return subprocess.run(
        ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t", *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout


@pytest.fixture
def checkout(tmp_path):
    root = tmp_path / "vendor"
    root.mkdir()
    git(root, "init", "-q")
    (root / "tracked.py").write_text("x = 1\n")
    git(root, "add", ".")
    git(root, "commit", "-qm", "base")
    return root


def worker_row(tmp_path, monkeypatch, checkout, *, capabilities=None):
    """Run one colabfold member through the worker with a stand-in native process."""
    module = SimpleNamespace(
        prepare=tools.adapter("colabfold").prepare,
        collect=lambda inv, member: ToolResult(member, "colabfold", "complete"),
    )
    monkeypatch.setattr(tools, "adapter", lambda _: module)
    monkeypatch.setattr(
        runtime, "run_resident", lambda binding, invs, **kw: [Run(0, "", "", {}) for _ in invs]
    )
    source = {"checkout": str(checkout), "revision": git(checkout, "rev-parse", "HEAD").strip()}
    if capabilities is not None:
        source["capabilities"] = capabilities
    shard = {
        "schema_version": 2,
        "kind": "shard",
        "shard_id": "msa",
        "attempt": "a",
        "tool": "colabfold",
        "protocol": {"mode": "query-only"},
        "binding": {"kind": "executable", "entrypoint": sys.executable, "source": source},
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
    (row,) = run_worker(manifest)["results"]
    return row, shard


def read_result(tmp_path):
    from protrelay.pipeline import read_worker_results

    _, (result,) = read_worker_results(tmp_path / "out" / "a" / "results.json")
    return result


def test_a_clean_checkout_records_clean_verified(tmp_path, monkeypatch, checkout):
    row, _ = worker_row(tmp_path, monkeypatch, checkout, capabilities={"clean": "all"})
    assert row["state"] == "complete"
    assert row["metadata"]["execution"]["policy"]["clean"] == "verified"


def test_a_hidden_modified_file_records_clean_unverifiable(tmp_path, monkeypatch, checkout):
    git(checkout, "update-index", "--assume-unchanged", "tracked.py")
    (checkout / "tracked.py").write_text("x = 2\n")
    row, _ = worker_row(tmp_path, monkeypatch, checkout, capabilities={"clean": "tracked"})
    assert row["state"] == "complete"
    policy = row["metadata"]["execution"]["policy"]
    assert policy["clean"] == "unverifiable"
    assert policy["imports"] == "not declared"
    json.dumps(row)


def test_distinct_policy_evidence_is_kept_per_attempt_for_one_scientific_result(
    tmp_path, monkeypatch, checkout
):
    from protrelay.pipeline import ResultStore

    store = ResultStore(tmp_path / "returns.sqlite")
    result_ids = []
    for index, hidden in enumerate((False, True)):
        if hidden:
            git(checkout, "update-index", "--assume-unchanged", "tracked.py")
            (checkout / "tracked.py").write_text("x = 2\n")
        _, shard = worker_row(
            tmp_path / str(index),
            monkeypatch,
            checkout,
            capabilities={"clean": "tracked"},
        )
        result = read_result(tmp_path / str(index))
        if hidden:
            with pytest.raises(
                ValueError, match="Conflicting evidence for a recorded member attempt"
            ):
                store.ingest(result, protocol=shard["protocol"], attempt_id="attempt-0")
        result_ids.append(
            store.ingest(result, protocol=shard["protocol"], attempt_id=f"attempt-{index}")
        )
    assert result_ids[0] == result_ids[1]
    attempts = store.manifest(result_ids[0])["attempts"]
    assert [(a["attempt_id"], a["metadata"]["execution"]["policy"]["clean"]) for a in attempts] == [
        ("attempt-0", "verified"),
        ("attempt-1", "unverifiable"),
    ]


def test_read_time_views_show_the_recorded_policy(tmp_path, monkeypatch, checkout):
    git(checkout, "update-index", "--assume-unchanged", "tracked.py")
    (checkout / "tracked.py").write_text("x = 2\n")
    _, shard = worker_row(tmp_path, monkeypatch, checkout, capabilities={"clean": "tracked"})
    result = read_result(tmp_path)
    report = settings_report("colabfold", shard["protocol"], result=result)
    assert report["policy"] == {
        "state": "recorded",
        "report": result.metadata["execution"]["policy"],
    }
    assert report["policy"]["report"]["clean"] == "unverifiable"
    evidence = input_evidence(shard, result)
    assert evidence["policy"] == report["policy"]
    assert evidence["content_verification"].startswith("declared file slots")
    json.dumps([report, evidence])


def test_read_time_views_say_when_no_policy_was_recorded(tmp_path, monkeypatch, checkout):
    _, shard = worker_row(tmp_path, monkeypatch, checkout, capabilities={"clean": "all"})
    result = ToolResult("m", "colabfold", "failed", metadata={"error": "prepare failed"})
    expected = {"state": "unavailable", "reason": "not_recorded"}
    assert settings_report("colabfold", shard["protocol"], result=result)["policy"] == expected
    assert input_evidence(shard, result)["policy"] == expected
    none = {"state": "unavailable", "reason": "not_run"}
    assert settings_report("colabfold", shard["protocol"])["policy"] == none
    assert input_evidence(shard)["policy"] == none

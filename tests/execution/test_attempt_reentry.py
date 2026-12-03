"""Verify a restarted CPU worker reads only receipts owned by the frozen request."""

import json
import sys
from pathlib import Path

import pytest

from protrelay.contracts import wire
from protrelay.execution.worker import partial_return, run_shard


def request(directory):
    return wire.tag(
        {
            "shard_id": "queries",
            "attempt": "attempt-1",
            "tool": "colabfold",
            "binding": {"kind": "executable", "entrypoint": sys.executable},
            "protocol": {"mode": "query-only"},
            "members": [
                {
                    "member_id": member,
                    "spec": {"mode": "query-only", "chains": [{"id": "A", "sequence": sequence}]},
                    "lineage": {"sample": 1},
                }
                for member, sequence in [("m1", "AGT"), ("m2", "GGG")]
            ],
            "timeout": 30,
            "output_dir": str(directory),
        },
        "shard",
    )


@pytest.mark.parametrize("reader", ["partial", "replay"])
@pytest.mark.parametrize("field", ["member_id", "tool"])
def test_a_valid_receipt_for_another_member_or_tool_is_refused(tmp_path, field, reader):
    shard = request(tmp_path)
    first = run_shard(shard, tmp_path)
    assert [row["state"] for row in first["results"]] == ["complete", "complete"]
    attempt = tmp_path / "attempt-1"
    published = (attempt / "results.json").read_bytes()
    receipt = attempt / "members" / "m1.json"
    if field == "member_id":
        receipt.write_bytes((receipt.parent / "m2.json").read_bytes())
    else:
        row = json.loads(receipt.read_text())
        receipt.write_text(json.dumps(row | {"tool": "boltz"}))
    with pytest.raises(ValueError, match=field):
        if reader == "partial":
            partial_return(attempt)
        else:
            run_shard(shard, tmp_path)
    assert (attempt / "results.json").read_bytes() == published


def test_tuple_array_reentry_matches_the_serialized_request(tmp_path):
    shard = request(tmp_path)
    shard["members"] = tuple(shard["members"])
    first = run_shard(shard, tmp_path)
    replay = run_shard(shard, tmp_path)
    assert first == replay == json.loads((tmp_path / "attempt-1" / "results.json").read_bytes())
    assert [row["member_id"] for row in replay["results"]] == ["m1", "m2"]


@pytest.mark.parametrize("replacement", [True, 1.0])
def test_numeric_json_type_changes_cannot_reuse_a_frozen_attempt(tmp_path, replacement):
    shard = request(tmp_path)
    run_shard(shard, tmp_path)
    shard["members"][0]["lineage"]["sample"] = replacement
    with pytest.raises(ValueError, match="Attempt token reused"):
        run_shard(shard, tmp_path)


@pytest.mark.parametrize("reader", ["partial", "replay"])
@pytest.mark.parametrize("change", ["member", "attempt", "task", "invocation"])
def test_recovery_refuses_a_misassociated_prepared_invocation(tmp_path, change, reader):
    shard = request(tmp_path)
    first = run_shard(shard, tmp_path)
    assert [row["state"] for row in first["results"]] == ["complete", "complete"]
    directory = tmp_path / "attempt-1"
    (directory / "members" / "m1.json").unlink()
    journal = directory / "prepared" / "m1.json"
    own_bytes = journal.read_bytes()
    other = json.loads((journal.parent / "m2.json").read_bytes())
    own = json.loads(own_bytes)
    field = {
        "member": "member_id",
        "task": "task_id",
        "attempt": "attempt",
        "invocation": "digest",
    }[change]
    if change == "member":
        journal.write_text(json.dumps(other))
    elif change == "invocation":
        journal.write_text(json.dumps(own | {"invocation": other["invocation"]}))
    else:
        journal.write_text(json.dumps(own | {field: "another-owner"}))
    with pytest.raises(ValueError, match=field):
        if reader == "partial":
            partial_return(directory)
        else:
            run_shard(shard, tmp_path)
    assert not (directory / "members" / "m1.json").exists()
    journal.write_bytes(own_bytes)
    recovered = partial_return(directory)["results"][0]
    assert recovered["member_id"] == "m1" and recovered["state"] == "complete"
    msa = next(a for a in recovered["artifacts"] if a["role"] == "a3m_A")
    assert Path(msa["path"]).read_text() == ">query\nAGT\n"


def test_ordered_replay_binds_each_owner_to_the_shared_invocation(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import protrelay.runtime as runtime
    from protrelay import tools
    from protrelay.contracts import NativeInvocation, ToolResult

    members = [{"member_id": member} for member in ("second", "first")]
    unit = {"seed": 7, "batch_size": 1, "members": members}
    shard = request(tmp_path) | {
        "tool": "rfd4",
        "binding": {},
        "protocol": {"dtype": "bf16"},
        "unit_spec": unit,
        "members": members,
    }

    def prepare(spec, directory):
        return NativeInvocation(
            "rfd4",
            (),
            str(directory),
            settings={"order": spec["members"], "replay": {"requested_dtype": "bf16"}},
        )

    def collect(invocation, member):
        return ToolResult(
            member, "rfd4", "complete", metadata={"order": invocation.settings["order"]}
        )

    monkeypatch.setattr(
        tools, "adapter", lambda _: SimpleNamespace(prepare=prepare, collect=collect)
    )
    monkeypatch.setattr(
        runtime,
        "launch",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, provenance={}, stderr=""),
    )
    result = run_shard(shard, tmp_path)
    assert [r["state"] for r in result["results"]] == ["complete", "complete"]
    directory = tmp_path / "attempt-1"
    for row in members:
        (directory / "members" / (row["member_id"] + ".json")).unlink()
    recovered = partial_return(directory)
    assert [r["member_id"] for r in recovered["results"]] == ["second", "first"]
    assert all(r["metadata"]["order"] == members for r in recovered["results"])
    prepared = directory / "prepared"
    original = (prepared / "first.json").read_bytes()
    other = (prepared / "second.json").read_bytes()
    assert json.loads(original)["invocation"] == json.loads(other)["invocation"]
    (prepared / "first.json").write_bytes(other)
    with pytest.raises(ValueError, match="member_id"):
        partial_return(directory)
    (prepared / "first.json").write_bytes(original)
    assert run_shard(shard, tmp_path)["results"] == recovered["results"]


def test_refused_prepared_journal_preserves_the_last_published_checkpoint(tmp_path):
    shard = request(tmp_path) | {
        "return_checkpoint": {"directory": str(tmp_path / "checkpoint"), "roles": ["a3m_A"]}
    }
    run_shard(shard, tmp_path)
    checkpoint = tmp_path / "checkpoint"
    published = checkpoint.readlink()

    def members():
        rows = json.loads((checkpoint / "return.json").read_bytes())["results"]
        return [row["member_id"] for row in rows]

    assert members() == ["m1", "m2"]

    directory = tmp_path / "attempt-1"
    journal = directory / "prepared" / "m1.json"
    original = journal.read_bytes()
    (directory / "members" / "m1.json").unlink()
    journal.write_bytes((journal.parent / "m2.json").read_bytes())
    with pytest.raises(ValueError, match="member_id"):
        run_shard(shard, tmp_path)
    assert checkpoint.readlink() == published
    journal.write_bytes(original)
    run_shard(shard, tmp_path)
    assert members() == ["m1", "m2"]

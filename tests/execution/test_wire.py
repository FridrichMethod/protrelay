"""Versioned wire documents at the worker and the coordinator."""

import json
import sqlite3
import sys
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

import pytest

from protrelay.contracts import ToolResult, WireError, identity, wire
from protrelay.execution import Coordinator, Observation, Resource, run_worker
from protrelay.execution.worker import members_of, partial_return, task_identity, write_json
from protrelay.pipeline import read_worker_results

LEGACY = Path(__file__).resolve().parents[1] / "compat" / "legacy"


def request(tmp, *, tagged=False, attempt="w1", mode="bad"):
    shard = {
        "schema_version": 1,
        "shard_id": "msa",
        "tool": "colabfold",
        "protocol": {"dtype": "cpu"},
        "members": [
            {"member_id": "a", "spec": {"mode": mode, "chains": [{"id": "E", "sequence": "AGT"}]}}
        ],
        "requirements": {"size": 3, "stageable_sites": ["local"]},
        "output_dir": str(tmp),
        "timeout": 20,
        "attempt": attempt,
        "binding": {"kind": "executable", "entrypoint": sys.executable},
    }
    return wire.tag(shard, "shard") if tagged else shard


def test_shard_reader_checks_tag_version_and_types():
    shard = request(Path("/tmp"))
    assert members_of(shard) == ["a"]
    assert members_of(wire.tag(shard, "shard")) == ["a"]
    for change, field in (
        (lambda d: d.update(schema_version=True), "schema_version"),
        (lambda d: d.update(schema_version=2), "schema_version"),
        (lambda d: d.update(kind="worker_result"), "kind"),
        (lambda d: d.update(protocol=["dtype"]), "protocol"),
        (lambda d: d.update(members={"a": {}}), "members"),
        (lambda d: d.update(kind="shard", results=[]), "results"),
        (lambda d: d["members"][0].update(member_id=5), "members[0].member_id"),
    ):
        document = request(Path("/tmp"))
        change(document)
        with pytest.raises(WireError) as raised:
            members_of(document)
        assert raised.value.kind == "shard" and raised.value.field == field
    # Without a tag the reader's kind decides, so `results` is a consumer member.
    assert members_of(request(Path("/tmp")) | {"results": []}) == ["a"]
    refused = request(Path("/tmp")) | {"schema_version": 2}
    with pytest.raises(ValueError, match="Unsupported shard schema"):
        members_of(refused)


def test_task_identity_does_not_depend_on_the_tag():
    shard = request(Path("/tmp/x"))
    assert task_identity(wire.tag(shard, "shard")) == task_identity(shard)


def test_worker_follows_the_form_of_its_request(tmp_path):
    plain = tmp_path / "plain"
    explicit = tmp_path / "explicit"
    legacy_manifest = plain / "shard.json"
    tagged_manifest = explicit / "shard.json"
    write_json(legacy_manifest, request(plain))
    write_json(tagged_manifest, request(explicit, tagged=True))
    first = run_worker(legacy_manifest)
    second = run_worker(tagged_manifest)
    assert "kind" not in first and first["schema_version"] == 1
    assert second["kind"] == "worker_result" and second["schema_version"] == 1
    assert {k: v for k, v in second.items() if k != "kind"}["task_id"] == first["task_id"]
    assert [r["state"] for r in first["results"]] == ["failed"]
    for directory, document in ((plain, first), (explicit, second)):
        on_disk = json.loads((directory / "w1" / "results.json").read_text())
        assert on_disk == json.loads(json.dumps(document))
        assert partial_return(directory / "w1") == on_disk
        provenance, results = read_worker_results(directory / "w1" / "results.json")
        assert provenance["attempt"] == "w1" and results[0].state == "failed"
    # A restarted worker finds its member records and returns the same document.
    assert run_worker(legacy_manifest) == first
    assert run_worker(tagged_manifest) == second
    # The untagged form holds exactly the keys of untagged version 1.
    assert sorted(first) == [
        "attempt",
        "protocol_id",
        "results",
        "schema_version",
        "shard_id",
        "task_id",
    ]


def test_checkpoint_envelope_follows_the_request(tmp_path):
    from protrelay.pipeline import read_checkpoint

    for tagged in (False, True):
        root = tmp_path / str(tagged)
        shard = request(root, tagged=tagged) | {
            "return_checkpoint": {"directory": str(root / "ck"), "roles": ["a3m_E"]}
        }
        manifest = root / "shard.json"
        write_json(manifest, shard)
        run_worker(manifest)
        bundle = (root / "ck").resolve()
        document = json.loads((bundle / "return.json").read_text())
        assert ("kind" in document) is tagged
        provenance, results = read_checkpoint(bundle)
        assert provenance["attempt"] == "w1" and results[0].member_id == "a"


# -- coordinator ------------------------------------------------------------------------------


def shard(name, ids, **options):
    return {
        "schema_version": 1,
        "shard_id": name,
        "tool": "rfd4",
        "protocol": {"dtype": "bf16"},
        "requirements": {"stageable_sites": ["local"], "size": 4},
        "members": [{"member_id": m, "spec": {}} for m in ids],
        "unit_spec": {
            "members": [{"member_id": m, "requested_seed": i + 4} for i, m in enumerate(ids)],
            "seed": 4,
            "batch_size": 2,
        },
        **options,
    }


def resource():
    return Resource(
        "local",
        {"rfd4": {"kind": "executable", "entrypoint": "rfd4"}},
        frozenset([identity({"dtype": "bf16"})]),
        1,
        17,
    )


def returned(assignment, rows, **head):
    document = {
        "schema_version": 1,
        "shard_id": assignment.shard_id,
        "protocol_id": identity(assignment.shard["protocol"]),
        "task_id": assignment.task_id,
        "attempt": assignment.token,
        "results": rows,
    }
    return document | head


def claimed(tmp_path, *, tagged=False):
    coordinator = Coordinator(tmp_path / "owner.db")
    spec = shard("A", ["m1", "m2"])
    coordinator.register(wire.tag(spec, "shard") if tagged else spec)
    (assignment,) = coordinator.reserve([resource()])
    coordinator.observe(assignment.token, Observation("terminal", restartable=False))
    return coordinator, assignment


def rows(*members):
    return [asdict(ToolResult(m, "rfd4", "rejected")) for m in members]


def test_accept_return_reads_untagged_and_explicit_envelopes(tmp_path):
    for tagged in (False, True):
        directory = tmp_path / str(tagged)
        directory.mkdir()
        coordinator, assignment = claimed(directory, tagged=tagged)
        assert assignment.shard.get("kind") == ("shard" if tagged else None)
        document = returned(assignment, rows("m1", "m2"))
        if tagged:
            document = wire.tag(document, "worker_result")
        coordinator.accept_return(assignment.token, document, reconciled=True)
        coordinator.accept_return(assignment.token, document, reconciled=True)
        assert [r["member_id"] for r in coordinator.results("A")] == ["m1", "m2"]
        assert coordinator.population("A")["outstanding"] == []


def stored_digests(path):
    with closing(sqlite3.connect(path)) as db:
        return dict(db.execute("SELECT member, digest FROM returns").fetchall())


def test_the_return_digest_does_not_depend_on_the_envelope_tag(tmp_path):
    digests = {}
    for tagged in (False, True):
        directory = tmp_path / str(tagged)
        directory.mkdir()
        coordinator, assignment = claimed(directory)
        document = returned(assignment, rows("m1", "m2"))
        coordinator.accept_return(
            assignment.token, wire.tag(document, "worker_result") if tagged else document
        )
        digests[tagged] = stored_digests(directory / "owner.db")
    assert set(digests[False]) == {"m1", "m2"}
    assert digests[False] == digests[True]
    # The digest is the identity of the member row with the artifacts reduced to role and digest.
    assert digests[True] == {r["member_id"]: identity(r) for r in rows("m1", "m2")}
    # The same rows delivered again in the other form are the same evidence.
    again = tmp_path / "again"
    again.mkdir()
    coordinator, assignment = claimed(again)
    document = returned(assignment, rows("m1", "m2"))
    coordinator.accept_return(assignment.token, document)
    coordinator.accept_return(assignment.token, wire.tag(document, "worker_result"))
    assert stored_digests(again / "owner.db") == digests[False]


def corrupt_member_record(tmp_path, change):
    manifest = tmp_path / "shard.json"
    write_json(manifest, request(tmp_path))
    run_worker(manifest)
    record = tmp_path / "w1" / "members" / "a.json"
    row = json.loads(record.read_text())
    change(row)
    record.write_text(json.dumps(row))
    return manifest, tmp_path / "w1"


@pytest.mark.parametrize(
    "change,field",
    [
        (lambda row: row.update(metadata=["not", "a", "mapping"]), "metadata"),
        (lambda row: row.update(state=["failed"]), "state"),
        (lambda row: row.update(artifacts={"role": "x"}), "artifacts"),
    ],
)
def test_a_corrupted_member_record_is_a_wire_error_at_restart_and_snapshot(tmp_path, change, field):
    manifest, attempt = corrupt_member_record(tmp_path, change)
    with pytest.raises(WireError) as raised:
        run_worker(manifest)
    assert raised.value.kind == "tool_result" and raised.value.field == field
    with pytest.raises(WireError) as raised:
        partial_return(attempt)
    assert raised.value.kind == "tool_result" and raised.value.field == field


@pytest.mark.parametrize(
    "change,field",
    [
        (lambda d: d.update(schema_version=True), "schema_version"),
        (lambda d: d.update(schema_version=2), "schema_version"),
        (lambda d: d.update(kind="score_batch"), "kind"),
        (lambda d: d.update(kind="nothing"), "kind"),
        (lambda d: d.update(results={"m1": {}}), "results"),
        (lambda d: d.update(attempt=5), "attempt"),
        (lambda d: d.update(kind="worker_result", outcomes=[]), "outcomes"),
        (lambda d: d["results"][0].update(state=["rejected"]), "results[0].state"),
        (lambda d: d["results"][0].update(extra=1), "results[0].extra"),
        (lambda d: d["results"].append(dict(d["results"][0])), "results[2].member_id"),
    ],
)
def test_accept_return_refuses_malformed_envelopes_with_a_wire_error(tmp_path, change, field):
    coordinator, assignment = claimed(tmp_path)
    document = returned(assignment, rows("m1", "m2"))
    change(document)
    with pytest.raises(WireError) as raised:
        coordinator.accept_return(assignment.token, document)
    assert raised.value.kind == "worker_result" and raised.value.field == field
    assert coordinator.results("A") == []


def test_unknown_version_keeps_the_readers_sentence(tmp_path):
    coordinator, assignment = claimed(tmp_path)
    document = returned(assignment, rows("m1"), schema_version=2)
    with pytest.raises(ValueError, match="Unknown result manifest schema"):
        coordinator.accept_return(assignment.token, document)


def test_register_refuses_a_malformed_shard_and_is_idempotent_when_explicit(tmp_path):
    coordinator = Coordinator(tmp_path / "owner.db")
    spec = wire.tag(shard("A", ["m1"]), "shard")
    coordinator.register(spec)
    coordinator.register(spec)
    with pytest.raises(ValueError, match="Registered shard changed"):
        coordinator.register(shard("A", ["m1"]))
    with pytest.raises(WireError, match="field schema_version"):
        coordinator.register(shard("B", ["m2"]) | {"schema_version": True})
    with pytest.raises(WireError, match="field kind"):
        coordinator.register(shard("C", ["m3"]) | {"kind": "worker_result"})


def test_old_coordinator_database_replays_through_the_wire_reader(tmp_path):
    import shutil

    copy = tmp_path / "coordinator.sqlite"
    shutil.copy(LEGACY / "coordinator.sqlite", copy)
    coordinator = Coordinator(copy)
    manifest = json.loads((LEGACY / "manifest.json").read_text())
    shard_id = json.loads((LEGACY / "shard.json").read_text())["shard_id"]
    assert manifest["expected"]["attempts"]
    assert coordinator.results(shard_id)
    members_of(json.loads((LEGACY / "shard.json").read_text()))
    for attempt in coordinator.active():
        members_of(attempt.shard)
    with closing(sqlite3.connect(copy)) as db:
        for (record,) in db.execute("SELECT record FROM returns"):
            wire.check(json.loads(record), "tool_result")


OPTIONAL_SHARD_MEMBERS = (
    "unit_spec",
    "return_checkpoint",
    "output_dir",
    "admit",
    "attempt",
    "binding",
    "requirements",
    "inputs",
    "execution_mode",
)


@pytest.mark.parametrize("name", OPTIONAL_SHARD_MEMBERS)
def test_an_untagged_shard_with_an_explicit_null_optional_member_is_readable(name):
    assert members_of(request(Path("/tmp")) | {name: None}) == ["a"]


@pytest.mark.parametrize("name", ("unit_spec", "return_checkpoint", "output_dir", "binding"))
def test_a_null_optional_member_does_not_change_the_task_identity(name):
    absent = request(Path("/tmp"))
    absent.pop(name, None)
    assert task_identity(absent | {name: None}) == task_identity(absent)


@pytest.mark.parametrize("name", ("unit_spec", "return_checkpoint"))
def test_a_null_optional_member_registers_like_an_absent_one(tmp_path, name):
    spec = shard("A", ["m1"], tool="colabfold")
    del spec["unit_spec"]
    site = Resource(
        "local",
        {"colabfold": {"kind": "executable", "entrypoint": "colabfold"}},
        frozenset([identity({"dtype": "bf16"})]),
        1,
        17,
    )
    tasks = []
    for label, document in (("absent", spec), ("null", spec | {name: None})):
        coordinator = Coordinator(tmp_path / f"{label}.db")
        coordinator.register(document)
        (assignment,) = coordinator.reserve([site])
        tasks.append(assignment.task_id)
    assert tasks[0] == tasks[1]


CONSUMER_EXTRAS = {
    "site": "sherlock",
    "campaign": {"gen": 16, "ledger": "gen16.sqlite"},
    "notes": ["free text"],
    "tags": None,
    "x_consumer_version": 3,
}


@pytest.mark.parametrize("tagged", [False, True], ids=["untagged", "tagged"])
def test_a_consumer_shard_with_top_level_members_no_kind_declares_still_reads(tmp_path, tagged):
    document = request(tmp_path, tagged=tagged) | CONSUMER_EXTRAS
    assert members_of(document) == ["a"]
    assert wire.check(document, "shard").tagged is tagged
    coordinator = Coordinator(tmp_path / "coordinator.db")
    coordinator.register(shard("A", ["m1"], tool="colabfold") | CONSUMER_EXTRAS)


OWNED = ["metadata", "state", "artifacts", "results", "outcomes", "task_id", "attempts"]


@pytest.mark.parametrize("owned", OWNED)
def test_an_untagged_shard_carrying_a_member_another_kind_declares_is_read(owned):
    document = request(Path("/tmp")) | CONSUMER_EXTRAS | {owned: {}}
    assert members_of(document) == ["a"]
    assert task_identity(document) == task_identity(request(Path("/tmp")))


@pytest.mark.parametrize("owned", OWNED)
def test_a_tagged_shard_carrying_a_member_another_kind_declares_is_refused(owned):
    document = request(Path("/tmp"), tagged=True) | CONSUMER_EXTRAS | {owned: {}}
    with pytest.raises(WireError, match=f"field {owned}: member of .*, not of shard") as raised:
        members_of(document)
    assert raised.value.kind == "shard"
    # The same document without that member reads, so the extras alone are not the cause.
    del document[owned]
    assert members_of(document) == ["a"]

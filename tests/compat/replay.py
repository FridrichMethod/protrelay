"""Replay checks over a legacy sample set, run with the installed build.

Every check takes a ``Sample`` that lives in a scratch copy and a scratch directory. The
committed samples and a live rewrite by an old install are checked by the same functions.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

CHECKS = []
#: Checks of a sample whose shard carries members that another document kind also declares.
EXTENSION_CHECKS = []


def check(function):
    CHECKS.append(function)
    return function


def extension_check(function):
    EXTENSION_CHECKS.append(function)
    return function


def _molecule(sequence):
    from protrelay.contracts import Component, Molecule

    return Molecule((Component("A", "protein", sequence, "sample"),))


def _protocol(sample):
    return sample.shard()["protocol"]


# -- identities --------------------------------------------------------------------------------


@check
def worker_envelope_and_task_identity(sample, tmp):
    from protrelay.contracts import identity
    from protrelay.execution.worker import task_identity

    shard = sample.shard()
    assert task_identity(shard) == sample.expected["task_id"]
    assert identity(shard["protocol"]) == sample.expected["protocol_id"]
    for index in (0, 1):
        document = json.loads(sample.results_path(index).read_text())
        assert document["schema_version"] == 1
        assert document["task_id"] == sample.expected["task_id"]
        assert document["protocol_id"] == sample.expected["protocol_id"]
        assert document["attempt"] == sample.tokens[index]
        envelope = sample.envelope(index)
        assert {r["member_id"]: r["state"] for r in envelope["results"]} == (
            sample.expected["member_states"][str(index + 1)]
        )
    complete = sample.results(0)["ok"]
    assert [a.role for a in complete.artifacts] == ["a3m_A", "provenance"]
    for artifact in complete.artifacts:
        artifact.verify()


@check
def prediction_and_score_identities(sample, tmp):
    from protrelay.pipeline import prediction_id, read_scores

    expected = sample.expected
    protocol = _protocol(sample)
    assert prediction_id(_molecule("AGT"), protocol) == expected["prediction_ids"]["ok"]
    assert prediction_id(_molecule("AXT"), protocol) == expected["prediction_ids"]["bad"]
    assert (
        prediction_id(_molecule("AGT"), protocol | {"ghost": 1})
        == (expected["prediction_ids"]["ghost"])
    )
    outcomes = read_scores(sample.path("scores", "scores.json"))
    assert {o.parent_id: o.score_id for o in outcomes} == expected["score_ids"]
    receipt = sample.path("scores", "scores.json")
    assert sha256(receipt.read_bytes()).hexdigest() == expected["score_receipt_sha256"]


@check
def score_receipt_reemitted_at_the_same_path(sample, tmp):
    from protrelay.pipeline import read_scores, write_scores

    path = sample.path("scores", "scores.json")
    before = path.read_bytes()
    outcomes = read_scores(path)
    assert write_scores(outcomes, path).sha256 == sample.expected["score_receipt_sha256"]
    assert path.read_bytes() == before
    # A new path receives the same bytes, so the receipt digest is not tied to its location.
    elsewhere = write_scores(reversed(outcomes), tmp / "elsewhere" / "scores.json")
    assert elsewhere.sha256 == sample.expected["score_receipt_sha256"]
    changed = replace(outcomes[0], measurements={**outcomes[0].measurements, "fixture": 9.0})
    with pytest.raises(ValueError, match="Conflicting existing receipt"):
        write_scores([changed, *outcomes[1:]], path)


@check
def negative_and_missing_scores_survive(sample, tmp):
    from protrelay.pipeline import observation_summary, read_scores
    from protrelay.pipeline.lineage import Observation

    by_parent = {o.parent_id: o for o in read_scores(sample.path("scores", "scores.json"))}
    assert by_parent["p-negative"].disposition == "negative"
    assert by_parent["p-negative"].measurements == {"fixture": 0.0, "other": -1.0}
    assert by_parent["p-missing"].disposition == "missing"
    assert by_parent["p-missing"].measurements == {"fixture": None, "other": None}
    assert len(by_parent) == 3
    committed = json.loads(sample.path("scores", "observations.json").read_text())
    from protrelay.contracts import Molecule

    rebuilt = observation_summary(
        Molecule.from_dict(committed["molecule"]),
        [
            Observation(r["role"], tuple(r["instances"]), r["value"])
            for r in committed["observations"]
        ],
    )
    assert rebuilt == committed
    assert (committed["total"], committed["observed"]) == (3, 2)


@check
def score_identity_follows_the_evaluator(sample, tmp):
    from protrelay.pipeline import read_scores

    path = sample.path("scores", "scores.json")
    outcome = next(o for o in read_scores(path) if o.parent_id == "p-pass")
    for field, value in (
        ("evaluator", "another-evaluator"),
        ("parameters", {"cutoff": 0.6}),
        ("inputs", {"alignment": "0" * 64}),
        ("parent_id", "p-other"),
    ):
        assert replace(outcome, **{field: value}).score_id != outcome.score_id, field
    # Measurements and evidence are payload, not identity.
    assert replace(outcome, measurements={"fixture": 5.0}).score_id == outcome.score_id
    # A receipt edited behind its score_id is refused.
    document = json.loads(path.read_text())
    for row in document["outcomes"]:
        if row["parent_id"] == "p-pass":
            row["evaluator"] = "another-evaluator"
    forged = tmp / "forged-scores.json"
    forged.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="evaluator changed"):
        read_scores(forged)
    document["schema_version"] = 2
    forged.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="Unsupported score manifest schema"):
        read_scores(forged)


# -- bundles -----------------------------------------------------------------------------------


@check
def staged_parent_bundle(sample, tmp):
    from protrelay.pipeline import read_staged_parents, stage_parents

    staged = read_staged_parents(sample.path("staged"))
    assert {k: (a.role, a.sha256) for k, a in staged.items()} == {
        "p-pass": ("a3m_A", sample.expected["a3m_sha256"]),
        "p-negative": ("provenance", sample.expected["provenance_sha256"]),
    }
    assert sorted(p.name for p in sample.path("staged").iterdir()) == sorted(
        [
            "manifest.json",
            sample.expected["a3m_sha256"] + ".a3m",
            sample.expected["provenance_sha256"] + ".json",
        ]
    )
    # Staging the same parents into the existing directory is accepted and changes nothing.
    manifest = sample.path("staged", "manifest.json")
    before = manifest.read_bytes()
    again = stage_parents(staged, sample.path("staged"))
    assert {k: (a.role, a.sha256) for k, a in again.items()} == {
        k: (a.role, a.sha256) for k, a in staged.items()
    }
    assert manifest.read_bytes() == before
    fresh = stage_parents(staged, tmp / "fresh-stage")
    assert (tmp / "fresh-stage" / "manifest.json").read_bytes() == before
    assert fresh.keys() == staged.keys()
    # A bundle whose manifest differs is never silently adopted.
    with pytest.raises(ValueError, match="another bundle"):
        stage_parents({"p-pass": staged["p-pass"]}, sample.path("staged"))


def _bundle_client(bundle: Path):
    """A transport double that copies only the files named in SHA256SUMS."""

    def pull(address, destination):
        files = {}
        for line in (bundle / "SHA256SUMS").read_text().splitlines():
            digest, name = line.split("  ", 1)
            target = destination / name
            target.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(bundle / name, target)
            assert sha256(target.read_bytes()).hexdigest() == digest
            files[name] = digest
        shutil.copyfile(bundle / "SHA256SUMS", destination / "SHA256SUMS")
        return {"files": files}

    return SimpleNamespace(pull=pull)


@check
def checkpoint_objects_without_suffix(sample, tmp):
    from protrelay.contracts import identity
    from protrelay.execution.coordinator import Assignment
    from protrelay.integrations.sherlock_kit import ReturnLocation, collect_returns

    bundle = sample.path("checkpoint")
    document = json.loads((bundle / "return.json").read_text())
    names = set()
    for row in document["results"]:
        for artifact in row["artifacts"]:
            assert artifact["path"] == "objects/" + artifact["sha256"]
            names.add(artifact["path"])
    assert names == {p.relative_to(bundle).as_posix() for p in (bundle / "objects").iterdir()}
    sums = dict(
        line.split("  ", 1)[::-1] for line in (bundle / "SHA256SUMS").read_text().splitlines()
    )
    assert sums["return.json"] == sha256((bundle / "return.json").read_bytes()).hexdigest()
    assert all(sums[name] == name.split("/")[-1] for name in names)

    shard = sample.shard()
    assignment = Assignment(
        sample.tokens[1],
        "local",
        shard["shard_id"],
        sample.expected["task_id"],
        shard,
        ("bad", "late"),
    )
    location = ReturnLocation("/remote", tmp / "pulled")
    returned = collect_returns(_bundle_client(bundle), assignment, location)
    assert returned["protocol_id"] == identity(shard["protocol"])
    rows = {r["member_id"]: r for r in returned["results"]}
    assert {m: r["state"] for m, r in rows.items()} == {"bad": "failed", "late": "complete"}
    assert [a["role"] for a in rows["late"]["artifacts"]] == ["a3m_A", "scores"]
    assert not rows["bad"]["artifacts"]
    for row in returned["results"]:
        for artifact in row["artifacts"]:
            assert Path(artifact["path"]).read_bytes()
        assert row["metadata"]["native_files"] is not None
    assert [a["sha256"] for a in rows["late"]["artifacts"]][1] == sample.expected[
        "score_receipt_sha256"
    ]


@check
def checkpoint_reemission_matches_the_bundle(sample, tmp):
    from protrelay.contracts import Artifact
    from protrelay.execution.checkpoints import checkpoint_return

    envelope = sample.envelope(1)
    score = Artifact.from_path("scores", sample.path("scores", "scores.json"))
    destination = tmp / "export"
    checkpoint_return(
        envelope,
        {"directory": str(destination), "roles": ["a3m_A"], "requires_score": True},
        derived={"late": [score]},
    )
    bundle = destination.resolve()
    committed = sample.path("checkpoint")
    assert sorted(p.name for p in (bundle / "objects").iterdir()) == sorted(
        p.name for p in (committed / "objects").iterdir()
    )
    new = json.loads((bundle / "return.json").read_text())
    old = json.loads((committed / "return.json").read_text())

    def strip(value):
        """Host paths differ between the two runs; every other key and value must agree."""
        if isinstance(value, dict):
            return {k: strip(v) for k, v in value.items() if k not in {"native_files", "execution"}}
        if isinstance(value, list):
            return [strip(v) for v in value]
        return value

    assert strip(new) == strip(old)
    assert [r["state"] for r in new["results"]] == ["failed", "complete"]


# -- ResultStore ---------------------------------------------------------------------------------


def _ingest(store, sample, member, result, attempt, **overrides):
    expected = sample.expected
    arguments = {
        "protocol": _protocol(sample),
        "sequence_id": "AXT" if member == "bad" else "AGT",
        "prediction_id": expected["prediction_ids"][member],
        "parent_ids": [],
        "attempt_id": attempt,
    } | overrides
    return store.ingest(result, **arguments)


@check
def result_store_identities_and_attempts(sample, tmp):
    from protrelay.pipeline import ResultStore

    store = ResultStore(sample.path("store.sqlite"))
    expected = sample.expected
    states = {}
    for member, result_id in expected["result_ids"].items():
        manifest = store.manifest(result_id)
        states[member] = manifest["state"]
        assert manifest["schema_version"] == 1
        assert [a["attempt_id"] for a in manifest["attempts"]] == expected["result_attempts"][
            member
        ]
    assert (
        states
        == expected["store_states"]
        == {
            "ok": "complete",
            "bad": "failed",
            "late": "complete",
            "ghost": "missing",
        }
    )
    assert store.manifest(expected["result_ids"]["late"])["parent_ids"] == ["p-late", "p-pass"]
    assert len(set(expected["result_ids"].values())) == 4


@check
def result_store_reingest_and_relocation(sample, tmp):
    from protrelay.contracts import ToolResult
    from protrelay.pipeline import ResultStore, read_worker_results

    store = ResultStore(sample.path("store.sqlite"))
    expected = sample.expected
    first = sample.tokens[0]
    # Move every artifact to a new name; role and digest are what carry identity.
    moved = {}
    for digest, path in sample.by_digest().items():
        target = tmp / "moved" / f"{digest[:8]}.bin"
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(path, target)
        moved[digest] = target
    _, results = read_worker_results(sample.results_path(0), relocated=moved)
    ok = next(r for r in results if r.member_id == "ok")
    assert Path(ok.artifacts[0].path).parent == tmp / "moved"
    before = store.manifest(expected["result_ids"]["ok"])
    again = _ingest(store, sample, "ok", ok, first, parent_ids=["p-pass"])
    assert again == expected["result_ids"]["ok"]
    after = store.manifest(expected["result_ids"]["ok"])
    assert [a["attempt_id"] for a in after["attempts"]] == [
        a["attempt_id"] for a in before["attempts"]
    ]
    # A new attempt with the same evidence joins the same result.
    assert _ingest(store, sample, "ok", ok, "attempt-three") == expected["result_ids"]["ok"]
    assert [a["attempt_id"] for a in store.manifest(again)["attempts"]] == [first, "attempt-three"]
    # A late failure cannot displace a terminal result.
    failed = ToolResult("ok", "colabfold", "failed", metadata={"reason": "late"})
    _ingest(store, sample, "ok", failed, "attempt-four")
    assert store.manifest(again)["state"] == "complete"
    # Different execution diagnostics, which differ per host, are not scientific content.
    other_host = ToolResult(
        ok.member_id,
        ok.tool,
        ok.state,
        ok.artifacts,
        {**ok.metadata, "execution": {"host": "elsewhere"}},
    )
    assert _ingest(store, sample, "ok", other_host, "attempt-five") == again
    assert len(expected["result_ids"]) == 4


@check
def result_store_conflicts(sample, tmp):
    from protrelay.contracts import Artifact, ToolResult
    from protrelay.pipeline import ResultStore

    store = ResultStore(sample.path("store.sqlite"))
    expected = sample.expected
    ok = sample.results(0)["ok"]
    a3m, provenance = ok.artifacts

    def variant(*artifacts, **metadata):
        return ToolResult(
            ok.member_id, ok.tool, ok.state, tuple(artifacts), {**ok.metadata, **metadata}
        )

    changed_bytes = tmp / "changed.a3m"
    changed_bytes.write_text(">query\nAGT\n>other\nAGT\n")
    content = variant(Artifact.from_path("a3m_A", changed_bytes), provenance)
    with pytest.raises(ValueError, match="Conflicting terminal results"):
        _ingest(store, sample, "ok", content, "attempt-new")
    with pytest.raises(ValueError, match="Conflicting evidence for a recorded member attempt"):
        _ingest(store, sample, "ok", content, sample.tokens[0])
    role = variant(Artifact("a3m_B", a3m.path, a3m.sha256), provenance)
    with pytest.raises(ValueError, match="Conflicting terminal results"):
        _ingest(store, sample, "ok", role, "attempt-role")
    scientific = variant(a3m, provenance, depths=[99])
    with pytest.raises(ValueError, match="Conflicting terminal results"):
        _ingest(store, sample, "ok", scientific, "attempt-metadata")
    # The scientific key follows member, tool, protocol, sequence and prediction.
    original = expected["result_ids"]["ok"]
    assert (
        _ingest(store, sample, "ok", ok, "x", protocol=_protocol(sample) | {"seed": 1}) != original
    )
    assert _ingest(store, sample, "ok", ok, "x", sequence_id="AGTT") != original
    assert _ingest(store, sample, "ok", ok, "x", prediction_id="0" * 64) != original
    renamed = ToolResult("ok2", ok.tool, ok.state, ok.artifacts, ok.metadata)
    assert _ingest(store, sample, "ok", renamed, "x") != original
    assert store.manifest(original)["state"] == "complete"
    assert len(store.manifest(original)["attempts"]) == 1


# -- Coordinator ---------------------------------------------------------------------------------


def _coordinator(sample):
    from protrelay.execution.coordinator import Coordinator

    return Coordinator(sample.path("coordinator.sqlite"))


@check
def coordinator_state_reads_back(sample, tmp):
    coordinator = _coordinator(sample)
    expected = sample.expected
    shard_id = expected["shard_id"]
    assert coordinator.active() == []
    population = coordinator.population(shard_id)
    assert population["total"] == expected["population"]["total"]
    assert [r["member_id"] for r in population["accepted"]] == expected["population"]["accepted"]
    assert population["outstanding"] == expected["population"]["outstanding"]
    for index, token in enumerate(sample.tokens):
        assignment = coordinator.assignment(token)
        assert (assignment.shard_id, assignment.task_id) == (shard_id, expected["task_id"])
        assert assignment.shard["binding"]["kind"] == "executable"
        assert assignment.admit == (("ok", "bad", "late") if index == 0 else ("bad", "late"))
    rows = coordinator.results(shard_id)
    assert [(r["member_id"], r["state"]) for r in rows] == [
        ("ok", "complete"),
        ("bad", "failed"),
        ("bad", "failed"),
        ("late", "complete"),
    ]
    # Every attempt is spent for the member that never completed.
    from protrelay.execution.coordinator import Resource

    resource = Resource(
        "local",
        {"colabfold": {"kind": "executable", "entrypoint": "python"}},
        frozenset({expected["protocol_id"]}),
        slots=1,
        max_size=10,
    )
    assert coordinator.reserve([resource]) == []


@check
def coordinator_reaccepts_the_same_attempt(sample, tmp):
    coordinator = _coordinator(sample)
    expected = sample.expected
    shard_id = expected["shard_id"]
    for index, token in enumerate(sample.tokens):
        before = coordinator.results(shard_id)
        coordinator.accept_return(token, sample.envelope(index), reconciled=True)
        assert coordinator.results(shard_id) == before
    assert coordinator.population(shard_id)["outstanding"] == ["bad"]
    coordinator.register(sample.shard())
    with pytest.raises(ValueError, match="Registered shard changed"):
        coordinator.register(sample.shard() | {"timeout": 61})
    envelope = sample.envelope(0)
    other = sample.tokens[1]
    with pytest.raises(ValueError, match="different attempt"):
        coordinator.accept_return(other, envelope)
    contradictory = json.loads(json.dumps(envelope))
    contradictory["results"][0]["metadata"]["depths"] = [99]
    with pytest.raises(ValueError, match="Contradictory member return"):
        coordinator.accept_return(sample.tokens[0], contradictory, reconciled=True)
    unknown = json.loads(json.dumps(envelope))
    unknown["schema_version"] = 2
    with pytest.raises(ValueError, match="Unknown result manifest schema"):
        coordinator.accept_return(sample.tokens[0], unknown)


# -- relocation and identity ---------------------------------------------------------------------


@check
def task_identity_follows_role_and_digest(sample, tmp):
    from protrelay.execution.worker import task_identity

    shard = sample.shard()
    digest = sample.expected["a3m_sha256"]
    # Inputs are named in members through their locators.
    members = [
        {
            "member_id": "m",
            "spec": {"mode": "unpaired", "chains": [{"id": "A", "a3m": "/site-a/x.a3m"}]},
        }
    ]

    def identity_of(path, role, sha):
        item = {"role": role, "path": path, "sha256": sha}
        spec = {"mode": "unpaired", "chains": [{"id": "A", "a3m": path}]}
        return task_identity(
            shard | {"members": [{"member_id": "m", "spec": spec}], "inputs": [item]}
        )

    assert members
    base = identity_of("/site-a/x.a3m", "a3m_A", digest)
    assert identity_of("/site-b/renamed.a3m", "a3m_A", digest) == base
    assert identity_of("/site-a/x.a3m", "a3m_B", digest) != base
    assert identity_of("/site-a/x.a3m", "a3m_A", "0" * 64) != base
    assert (
        task_identity(shard | {"protocol": {**shard["protocol"], "dtype": "fp32"}})
        != (sample.expected["task_id"])
    )


# -- shards that carry members of another kind ---------------------------------------------------


def _states(envelope):
    return {row["member_id"]: row["state"] for row in envelope["results"]}


def _as_json(document):
    """The document as a reader of its file sees it: tuples of the worker become lists."""
    return json.loads(json.dumps(document))


@extension_check
def extension_shard_and_task_identity(sample, tmp):
    from protrelay.contracts import wire
    from protrelay.execution.worker import members_of, task_identity

    extension = sample.expected["shard_extension"]
    shard = sample.shard()
    assert extension.keys() <= shard.keys()
    assert wire.check(shard, "shard") == wire.Wire("shard", 1, False)
    assert members_of(shard) == ["ok", "bad", "late"]
    assert task_identity(shard) == sample.expected["task_id"]
    for token in sample.tokens:
        request = json.loads(sample.path("worker", token, "request.json").read_text())
        assert {k: request[k] for k in extension} == extension
        assert task_identity(request) == sample.expected["task_id"]


@extension_check
def extension_coordinator_population(sample, tmp):
    coordinator = _coordinator(sample)
    expected = sample.expected
    population = coordinator.population(expected["shard_id"])
    assert population["total"] == expected["population"]["total"]
    assert [r["member_id"] for r in population["accepted"]] == expected["population"]["accepted"]
    assert population["outstanding"] == expected["population"]["outstanding"]
    for token in sample.tokens:
        assignment = coordinator.assignment(token)
        assert assignment.task_id == expected["task_id"]
        assert expected["shard_extension"].items() <= assignment.shard.items()
    # The registered shard is the same document, and another one is not adopted.
    coordinator.register(sample.shard())
    with pytest.raises(ValueError, match="Registered shard changed"):
        coordinator.register(sample.shard() | {"state": "running"})


@extension_check
def extension_partial_return_of_finished_attempts(sample, tmp):
    from protrelay.execution import partial_return

    sample.relocate()
    for index, token in enumerate(sample.tokens):
        directory = sample.path("worker", token)
        snapshot = partial_return(directory)
        written = json.loads((directory / "results.json").read_text())
        assert snapshot["task_id"] == sample.expected["task_id"]
        assert snapshot["attempt"] == token
        assert _states(snapshot) == sample.expected["member_states"][str(index + 1)]
        assert _as_json(snapshot["results"]) == written["results"]


def _interrupt(sample, token, member):
    """Leave the worker as a kill after native work but before the receipt would leave it."""
    directory = sample.path("worker", token)
    (directory / "members" / f"{member}.json").unlink()
    (directory / "results.json").unlink()
    assert (directory / "prepared" / f"{member}.json").is_file()
    return directory


@extension_check
def extension_partial_return_of_an_interrupted_attempt(sample, tmp):
    from protrelay.execution import partial_return

    sample.relocate()
    directory = _interrupt(sample, sample.tokens[1], "late")
    snapshot = partial_return(directory)
    assert _states(snapshot) == {"bad": "failed", "late": "complete"}
    late = next(r for r in snapshot["results"] if r["member_id"] == "late")
    assert late["metadata"]["execution"]["recovered_after_interruption"] is True
    assert snapshot["task_id"] == sample.expected["task_id"]


@extension_check
def extension_worker_resume(sample, tmp):
    from protrelay.execution import run_worker

    sample.relocate()
    first = sample.path("worker", sample.tokens[0])
    before = json.loads((first / "results.json").read_text())
    # Every receipt exists: the worker republishes the same results without native work.
    assert _as_json(run_worker(first / "request.json")) == before
    assert json.loads((first / "results.json").read_text()) == before
    # A receipt that never left: the worker recovers it from the prepared invocation.
    second = _interrupt(sample, sample.tokens[1], "late")
    resumed = run_worker(second / "request.json")
    assert _states(resumed) == sample.expected["member_states"]["2"]
    assert resumed["task_id"] == sample.expected["task_id"]
    late = next(r for r in resumed["results"] if r["member_id"] == "late")
    assert late["metadata"]["execution"]["recovered_after_interruption"] is True
    assert (second / "members" / "late.json").is_file()
    assert json.loads((second / "results.json").read_text()) == _as_json(resumed)

"""Versioned wire documents at each pipeline reader: dual read and opt-in explicit writers."""

import json
import shutil
import sqlite3
from contextlib import closing
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import pytest

from protrelay.contracts import Artifact, Component, Molecule, ToolResult, WireError
from protrelay.execution.checkpoints import checkpoint_return
from protrelay.pipeline import (
    Observation,
    ParentOutcome,
    ResultStore,
    export_backbones,
    observation_summary,
    read_checkpoint,
    read_observation_summary,
    read_scores,
    read_staged_parents,
    read_worker_results,
    stage_parents,
    write_scores,
)

LEGACY = Path(__file__).resolve().parents[1] / "compat" / "legacy"
MOLECULE = Molecule((Component("A", "protein", "AGT", "enzyme"),))


def outcome(parent="p1", value=1.0):
    return ParentOutcome(
        parent,
        "fold-1",
        "pass",
        {"rmsd": value, "missing": None},
        "eval-v1",
        {"cutoff": 2},
        {"prediction": "0" * 64},
        {"note": "kept"},
    )


def payload(tmp_path):
    path = tmp_path / "native.cif"
    path.write_bytes(b"coordinates")
    return Artifact.from_path("structure", path)


def envelope_path(tmp_path, tagged=False):
    native = payload(tmp_path)
    document = {
        "schema_version": 1,
        "shard_id": "s",
        "attempt": "a1",
        "protocol_id": "p",
        "task_id": "t",
        "results": [asdict(ToolResult("m1", "x", "complete", (native,), {"k": 1}))],
    }
    if tagged:
        document = {"kind": "worker_result", **document}
    path = tmp_path / "results.json"
    path.write_text(json.dumps(document))
    return path


def scores_path(tmp_path, tagged=False):
    path = tmp_path / "scores.json"
    write_scores([outcome()], path, tagged=tagged)
    return path


def staged_path(tmp_path, tagged=False):
    destination = tmp_path / "bundle"
    stage_parents({"p1": payload(tmp_path)}, destination, tagged=tagged)
    return destination


def summary_path(tmp_path, tagged=False):
    path = tmp_path / "observations.json"
    document = observation_summary(
        MOLECULE,
        [Observation("site", ("A",), 3.2), Observation("gap", ("A",), None)],
        tagged=tagged,
    )
    path.write_text(json.dumps(document))
    return path


def edit(path, change, *, text=None):
    """Rewrite a document in place; ``path`` may be a bundle directory (its manifest)."""
    target = path / "manifest.json" if path.is_dir() else path
    document = json.loads(target.read_text())
    change(document)
    target.write_text(text(document) if text else json.dumps(document))


# kind -> (path builder, reader, where the document lives, member list holding rows)
READERS = {
    "score_batch": (scores_path, read_scores, "outcomes"),
    "staged_parents": (staged_path, read_staged_parents, "members"),
    "worker_result": (envelope_path, read_worker_results, "results"),
    "observation_summary": (summary_path, read_observation_summary, "observations"),
}


@pytest.fixture(params=sorted(READERS))
def reader(request, tmp_path):
    build, read, rows = READERS[request.param]
    return request.param, build, read, rows, tmp_path


def test_untagged_v1_and_explicit_documents_read_alike(reader):
    kind, build, read, _, tmp = reader
    legacy = build(tmp)
    assert "kind" not in json.loads(
        (legacy / "manifest.json" if legacy.is_dir() else legacy).read_text()
    )
    other = tmp / "other"
    other.mkdir()
    explicit = build(other, tagged=True)
    document = json.loads(
        (explicit / "manifest.json" if explicit.is_dir() else explicit).read_text()
    )
    assert document["kind"] == kind and document["schema_version"] == 1
    first, second = read(legacy), read(explicit)
    if kind == "worker_result":
        assert first[0] == second[0] and [r.member_id for r in first[1]] == ["m1"]
    elif kind == "observation_summary":
        assert first["observations"] == second["observations"]
    else:
        assert first == second or {k: v.sha256 for k, v in first.items()} == {
            k: v.sha256 for k, v in second.items()
        }


def test_explicit_wrong_tag_is_refused(reader):
    kind, build, read, _, tmp = reader
    path = build(tmp)
    other = next(k for k in sorted(READERS) if k != kind)
    edit(path, lambda d: d.update(kind=other))
    with pytest.raises(WireError, match="field kind") as raised:
        read(path)
    assert raised.value.kind == kind
    edit(path, lambda d: d.update(kind="nothing"))
    with pytest.raises(WireError, match="unknown kind"):
        read(path)


@pytest.mark.parametrize("version", [True, "1", 1.0, 2, None])
def test_true_and_other_versions_are_refused(reader, version):
    kind, build, read, _, tmp = reader
    path = build(tmp)
    edit(path, lambda d: d.update(schema_version=version))
    with pytest.raises(WireError, match="field schema_version") as raised:
        read(path)
    assert (raised.value.kind, raised.value.version) == (kind, version)


def test_wrong_field_type_names_the_field(reader):
    kind, build, read, rows, tmp = reader
    path = build(tmp)
    edit(path, lambda d: d.update({rows: "not-a-collection"}))
    with pytest.raises(WireError, match=f"field {rows}: expected") as raised:
        read(path)
    assert raised.value.kind == kind


def test_mixed_document_is_refused(reader):
    kind, build, read, _, tmp = reader
    path = build(tmp)
    foreign = {
        "score_batch": {"results": []},
        "staged_parents": {"outcomes": []},
        "worker_result": {"outcomes": []},
        "observation_summary": {"outcomes": []},
    }[kind]
    edit(path, lambda d: d.update(kind=kind, **foreign))
    with pytest.raises(WireError, match="member of") as raised:
        read(path)
    assert raised.value.kind == kind


def test_duplicate_member_is_refused(reader):
    kind, build, read, _, tmp = reader
    path = build(tmp)
    target = path / "manifest.json" if path.is_dir() else path
    text = target.read_text()
    target.write_text(
        text.replace('"schema_version": 1', '"schema_version": 1, "schema_version": 1')
    )
    with pytest.raises(WireError, match="duplicate member") as raised:
        read(path)
    assert raised.value.kind == kind


def test_a_document_of_another_kind_is_a_wire_error_not_a_key_error(tmp_path):
    scores = scores_path(tmp_path)
    bundle = staged_path(tmp_path)
    shutil.copy(scores, bundle / "manifest.json")
    with pytest.raises(WireError, match="field outcomes"):
        read_staged_parents(bundle)
    with pytest.raises(WireError, match="field members"):
        read_scores(LEGACY / "staged" / "manifest.json")
    with pytest.raises(WireError, match="field outcomes"):
        read_worker_results(scores)


def test_duplicate_rows_are_refused(tmp_path):
    path = scores_path(tmp_path)
    edit(path, lambda d: d["outcomes"].append(dict(d["outcomes"][0])))
    with pytest.raises(WireError, match=r"outcomes\[1\]\.score_id: duplicate"):
        read_scores(path)
    path = envelope_path(tmp_path)
    edit(path, lambda d: d["results"].append(dict(d["results"][0])))
    with pytest.raises(WireError, match=r"results\[1\]\.member_id: duplicate"):
        read_worker_results(path)


def test_row_member_types_are_checked_before_they_are_used(tmp_path):
    path = scores_path(tmp_path)
    edit(path, lambda d: d["outcomes"][0].update(inputs=["prediction"]))
    with pytest.raises(WireError, match=r"outcomes\[0\]\.inputs: expected dict, found list"):
        read_scores(path)
    path = envelope_path(tmp_path)
    edit(path, lambda d: d["results"][0]["artifacts"][0].update(sha256=7))
    with pytest.raises(WireError, match=r"results\[0\]\.artifacts\[0\]\.sha256: expected str"):
        read_worker_results(path)
    path = envelope_path(tmp_path)
    edit(path, lambda d: d["results"][0].update(state={"x": 1}))
    with pytest.raises(WireError, match=r"results\[0\]\.state: expected str"):
        read_worker_results(path)


@pytest.mark.parametrize("tagged", [False, True])
@pytest.mark.parametrize("field", ["parameters", "evidence"])
def test_a_score_with_a_null_parameters_or_evidence_member_reads_back(tmp_path, field, tagged):
    # ParentOutcome does not check these two members, so a receipt can hold an explicit null.
    free = asdict(outcome()) | {field: None}
    written = ParentOutcome(**free)
    path = tmp_path / "scores.json"
    write_scores([written], path, tagged=tagged)
    assert json.loads(path.read_text())["outcomes"][0][field] is None
    (read,) = read_scores(path)
    assert read == written and read.score_id == written.score_id


@pytest.mark.parametrize(
    "field", ["measurements", "inputs", "parent_id", "prediction_id", "disposition", "evaluator"]
)
def test_the_other_members_of_a_score_stay_non_null(tmp_path, field):
    path = tmp_path / "scores.json"
    write_scores([outcome()], path)
    document = json.loads(path.read_text())
    document["outcomes"][0][field] = None
    path.write_text(json.dumps(document))
    with pytest.raises(WireError, match=rf"outcomes\[0\]\.{field}: expected"):
        read_scores(path)


def test_frozen_writers_keep_the_untagged_version_1_bytes(tmp_path):
    legacy = LEGACY / "scores" / "scores.json"
    rows = read_scores(legacy)
    rewritten = tmp_path / "scores.json"
    write_scores(rows, rewritten)
    assert rewritten.read_bytes() == legacy.read_bytes()
    explicit = tmp_path / "explicit.json"
    write_scores(rows, explicit, tagged=True)
    document = json.loads(explicit.read_text())
    assert document.pop("kind") == "score_batch"
    assert json.loads(legacy.read_text()) == document
    assert read_scores(explicit) == rows
    # The same receipt at an existing path: untagged re-emits identically, tagged conflicts.
    write_scores(rows, rewritten)
    with pytest.raises(ValueError, match="Conflicting existing receipt"):
        write_scores(rows, rewritten, tagged=True)
    # Identities do not depend on the tag.
    assert [asdict(r) | {"score_id": r.score_id} for r in read_scores(explicit)] == [
        asdict(r) | {"score_id": r.score_id} for r in rows
    ]
    legacy_stage = LEGACY / "staged"
    staged = read_staged_parents(legacy_stage)
    again = stage_parents(staged, tmp_path / "again")
    assert (tmp_path / "again" / "manifest.json").read_bytes() == (
        legacy_stage / "manifest.json"
    ).read_bytes()
    tagged = stage_parents(staged, tmp_path / "tagged", tagged=True)
    assert {k: v.sha256 for k, v in tagged.items()} == {k: v.sha256 for k, v in again.items()}
    assert read_staged_parents(tmp_path / "tagged").keys() == staged.keys()
    with pytest.raises(ValueError, match="another bundle"):
        stage_parents(staged, tmp_path / "again", tagged=True)


def test_export_backbones_can_publish_an_explicit_bundle(tmp_path):
    native = payload(tmp_path)
    backbone = Artifact("backbone", native.path, native.sha256)
    rows = [outcome("p1")]
    export_backbones(rows, {"p1": backbone}, tmp_path / "plain")
    assert "kind" not in json.loads((tmp_path / "plain" / "manifest.json").read_text())
    export_backbones(rows, {"p1": backbone}, tmp_path / "explicit", tagged=True)
    document = json.loads((tmp_path / "explicit" / "manifest.json").read_text())
    assert document["kind"] == "staged_parents"
    assert read_staged_parents(tmp_path / "explicit").keys() == {"p1"}


def test_observation_summary_readback_checks_counts_and_instances(tmp_path):
    path = summary_path(tmp_path)
    document = read_observation_summary(path)
    assert (document["total"], document["observed"]) == (2, 1)
    assert read_observation_summary(json.loads(path.read_text())) == document
    for change, message in (
        (lambda d: d.update(total=3), "total"),
        (lambda d: d.update(observed=2), "observed"),
        (lambda d: d["observations"][0].update(instances=["Z"]), "known molecular instances"),
        (lambda d: d["observations"].append(dict(d["observations"][0])), "Duplicate observation"),
    ):
        edit(path, change)
        with pytest.raises(ValueError, match=message):
            read_observation_summary(path)
        path = summary_path(tmp_path)


def test_summary_of_untagged_writer_is_the_old_shape():
    summary = observation_summary(MOLECULE, [Observation("site", ("A",), 3.2)])
    assert sorted(summary) == ["molecule", "observations", "observed", "schema_version", "total"]
    assert sorted(observation_summary(MOLECULE, [], tagged=True)) == [
        "kind",
        "molecule",
        "observations",
        "observed",
        "schema_version",
        "total",
    ]


# -- checkpoints ------------------------------------------------------------------------------


def checkpoint(tmp_path, tagged):
    native = payload(tmp_path)
    envelope = {
        "schema_version": 1,
        "shard_id": "s",
        "attempt": "a",
        "task_id": "t",
        "protocol_id": "p",
        "results": [asdict(ToolResult("m", "x", "complete", (native,)))],
    }
    if tagged:
        envelope["kind"] = "worker_result"
    destination = tmp_path / "ck"
    checkpoint_return(envelope, {"directory": str(destination), "roles": ["structure"]})
    return destination.resolve()


def rewrite_return(bundle, change):
    """Edit return.json and keep SHA256SUMS consistent, as a different writer would."""
    document = json.loads((bundle / "return.json").read_text())
    change(document)
    (bundle / "return.json").write_text(json.dumps(document, sort_keys=True))
    lines = []
    for line in (bundle / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        if name == "return.json":
            digest = sha256((bundle / "return.json").read_bytes()).hexdigest()
        lines.append(f"{digest}  {name}")
    (bundle / "SHA256SUMS").write_text("\n".join(lines) + "\n")


@pytest.mark.parametrize("tagged", [False, True])
def test_checkpoint_reads_untagged_and_explicit_returns(tmp_path, tagged):
    bundle = checkpoint(tmp_path, tagged)
    provenance, results = read_checkpoint(bundle)
    assert provenance["attempt"] == "a" and [r.member_id for r in results] == ["m"]
    legacy = read_checkpoint(LEGACY / "checkpoint")
    assert legacy[1]


def test_checkpoint_refuses_other_documents_with_a_wire_error(tmp_path):
    for change, message in (
        (lambda d: d.update(kind="score_batch"), "field kind"),
        (lambda d: d.update(schema_version=True), "field schema_version"),
        (lambda d: d.pop("results") and None, "field results"),
        (lambda d: d.update(kind="worker_result", outcomes=[]), "member of"),
    ):
        directory = tmp_path / f"case-{sha256(message.encode()).hexdigest()[:8]}"
        directory.mkdir()
        bundle = checkpoint(directory, False)
        rewrite_return(bundle, change)
        with pytest.raises(WireError, match=message):
            read_checkpoint(bundle)


# -- result store -----------------------------------------------------------------------------


def stored(tmp_path):
    store = ResultStore(tmp_path / "returns.sqlite")
    native = payload(tmp_path)
    context = {"protocol": {"seed": 3}, "sequence_id": "q", "prediction_id": "f"}
    key = store.ingest(
        ToolResult("m", "x", "complete", (native,), {"v": 1}),
        attempt_id="a",
        parent_ids=["p"],
        **context,
    )
    return store, key, native, context


def rows(store):
    with closing(sqlite3.connect(store.path)) as db:
        return db.execute("SELECT id,state,content,manifest FROM result").fetchall(), db.execute(
            "SELECT id,attempt_id,content,manifest FROM attempt"
        ).fetchall()


def test_store_manifest_dual_read_and_read_time_view(tmp_path):
    store, key, *_ = stored(tmp_path)
    manifest = store.manifest(key)
    assert "kind" not in manifest and manifest["schema_version"] == 1
    view = store.view(key)
    assert view["kind"] == "result_manifest" and view["schema_version"] == 1
    assert {k: v for k, v in view.items() if k not in ("kind", "wire")} == manifest
    assert view["wire"] == {"kind": "result_manifest", "version": 1, "stored_tagged": False}
    assert rows(store)[0][0][3] == json.dumps(
        {k: v for k, v in manifest.items() if k not in ("parent_ids", "attempts")},
        allow_nan=False,
        sort_keys=True,
    )


def test_old_store_reads_through_the_wire_reader_and_view(tmp_path):
    copy = tmp_path / "store.sqlite"
    shutil.copy(LEGACY / "store.sqlite", copy)
    store = ResultStore(copy)
    before = rows(store)
    ids = [row[0] for row in before[0]]
    assert ids
    for key in ids:
        manifest = store.manifest(key)
        assert "kind" not in manifest and manifest["attempts"]
        assert store.view(key)["wire"]["stored_tagged"] is False
    assert rows(store) == before


def test_view_never_writes_back_and_changed_evidence_still_conflicts(tmp_path):
    store, key, native, context = stored(tmp_path)
    before = rows(store)
    store.view(key)
    store.manifest(key)
    assert rows(store) == before
    same = ToolResult("m", "x", "complete", (native,), {"v": 1})
    assert store.ingest(same, attempt_id="a", parent_ids=["p"], **context) == key
    assert rows(store) == before
    other = tmp_path / "other.cif"
    other.write_bytes(b"different coordinates")
    changed = ToolResult("m", "x", "complete", (Artifact.from_path("structure", other),), {"v": 1})
    with pytest.raises(ValueError, match="Conflicting terminal results"):
        store.ingest(changed, attempt_id="b", **context)
    with pytest.raises(ValueError, match="Conflicting terminal results"):
        store.ingest(
            ToolResult("m", "x", "complete", (native,), {"v": 2}), attempt_id="c", **context
        )
    store.view(key)
    assert rows(store) == before


def test_store_refuses_a_manifest_that_is_not_a_result_manifest(tmp_path):
    for change, message in (
        (lambda m: m.update(schema_version=True), "field schema_version"),
        (lambda m: m.update(kind="score_batch"), "field kind"),
        (lambda m: m.update(artifacts="x"), "field artifacts: expected list"),
        (lambda m: m.update(kind="result_manifest", outcomes=[]), "member of"),
    ):
        directory = tmp_path / f"case-{sha256(message.encode()).hexdigest()[:8]}"
        directory.mkdir()
        store, key, *_ = stored(directory)
        with closing(sqlite3.connect(store.path)) as db, db:
            (text,) = db.execute("SELECT manifest FROM result").fetchone()
            document = json.loads(text)
            change(document)
            db.execute("UPDATE result SET manifest=?", (json.dumps(document),))
        with pytest.raises(WireError, match=message):
            store.manifest(key)


def test_store_accepts_an_explicit_stored_manifest(tmp_path):
    store, key, *_ = stored(tmp_path)
    with closing(sqlite3.connect(store.path)) as db, db:
        (text,) = db.execute("SELECT manifest FROM result").fetchone()
        db.execute(
            "UPDATE result SET manifest=?",
            (json.dumps({"kind": "result_manifest", **json.loads(text)}),),
        )
    assert store.view(key)["wire"]["stored_tagged"] is True
    assert store.manifest(key)["kind"] == "result_manifest"

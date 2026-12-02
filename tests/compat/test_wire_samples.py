"""The committed legacy documents are untagged version 1 and the wire reader accepts each."""

import json
import sqlite3
from contextlib import closing

import pytest

from protrelay.contracts import WireError, wire


def documents(sample):
    """Each committed document with the kind its reader expects."""
    yield "shard", sample.shard()
    for token in sample.tokens:
        directory = sample.path("worker", token)
        yield "shard", json.loads((directory / "request.json").read_text())
        yield "worker_result", json.loads((directory / "results.json").read_text())
    yield "worker_result", json.loads(sample.path("checkpoint", "return.json").read_text())
    yield "score_batch", json.loads(sample.path("scores", "scores.json").read_text())
    yield "observation_summary", json.loads(sample.path("scores", "observations.json").read_text())
    yield "staged_parents", json.loads(sample.path("staged", "manifest.json").read_text())


def test_every_legacy_document_is_untagged_version_one_and_accepted(sample):
    seen = set()
    for kind, document in documents(sample):
        assert "kind" not in document and document["schema_version"] == 1
        assert wire.check(document, kind) == wire.Wire(kind, 1, False)
        seen.add(kind)
    assert seen == {
        "shard",
        "worker_result",
        "score_batch",
        "observation_summary",
        "staged_parents",
    }


def test_legacy_store_and_coordinator_rows_are_accepted(sample):
    with closing(sqlite3.connect(sample.path("store.sqlite"))) as db:
        manifests = [r[0] for r in db.execute("SELECT manifest FROM result")]
        manifests += [r[0] for r in db.execute("SELECT manifest FROM attempt")]
    assert manifests
    for text in manifests:
        assert wire.loads(text, "result_manifest")["schema_version"] == 1
    with closing(sqlite3.connect(sample.path("coordinator.sqlite"))) as db:
        for (spec,) in db.execute("SELECT spec FROM shards"):
            assert wire.check(json.loads(spec), "shard").tagged is False
        records = [json.loads(r[0]) for r in db.execute("SELECT record FROM returns")]
    assert records
    for record in records:
        wire.check(record, "tool_result")


def test_legacy_documents_are_refused_as_any_other_kind(sample):
    for kind, document in documents(sample):
        for other in wire.DOCUMENTS:
            if other == kind:
                continue
            with pytest.raises(WireError):
                wire.check(document, other)

"""Sweep: which legacy documents with an extra top-level member does the installed build read?

``extension_sweep.py`` adds each member name that another document kind declares, one at a time,
to a document the 75cc0f72 wheel wrote and reads it through the public reader of its kind. The
old readers took every one of these documents, so the installed build must too. A document that
holds the complete required members of two kinds is the one refusal, and the second test pins
which merged documents are refused and why. The ``kind`` member is swept separately: it is the
tag of an explicit document, so a string names a document kind and any other value is a member
of an untagged document.
"""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from protrelay.contracts import WireError, wire

HERE = Path(__file__).resolve().parent
SITE = os.environ.get("PROTRELAY_LEGACY_SITE")


def _load(name):
    qualified = f"protrelay_compat_{name}"
    if qualified not in sys.modules:
        spec = importlib.util.spec_from_file_location(qualified, HERE / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[qualified] = module
        spec.loader.exec_module(module)
    return sys.modules[qualified]


SWEEP = _load("extension_sweep")


def foreign_names():
    """Per kind, every member name that another document kind declares and this one does not."""
    every = {name for kind in wire.DOCUMENTS for name in wire.KINDS[kind].fields}
    return {
        kind: sorted(every - set(wire.KINDS[kind].fields) - {wire.TAG, wire.VERSION})
        for kind in SWEEP.KINDS
    }


def test_the_sweep_covers_every_legacy_kind_and_every_foreign_name():
    names = foreign_names()
    assert set(names) == set(SWEEP.KINDS)
    assert {"metadata", "state", "results", "outcomes", "task_id"} <= set(names["shard"])
    assert {"tool", "protocol", "metadata", "state"} <= set(names["score_batch"])
    assert sum(len(v) for v in names.values()) > 100


def test_every_legacy_document_with_one_foreign_member_reads_through_its_public_reader(
    sample, tmp_path
):
    outcome = SWEEP.sweep(sample.directory, tmp_path, foreign_names())
    refused = {k: v for k, v in outcome.items() if v != "ok"}
    assert not refused, json.dumps(refused, indent=1, sort_keys=True)[:3000]
    assert len(outcome) == sum(len(v) * len(SWEEP.VALUES) + 1 for v in foreign_names().values())


@pytest.mark.skipif(
    not SITE,
    reason="PROTRELAY_LEGACY_SITE is not set; point it at an old protrelay install to compare "
    "its readers with the installed build's",
)
def test_the_old_readers_took_every_case_that_the_installed_build_takes(sample, tmp_path):
    command = [
        sys.executable,
        str(HERE / "extension_sweep.py"),
        "--site",
        SITE,
        "--sample",
        str(sample.directory),
        "--names",
        json.dumps(foreign_names()),
    ]
    done = subprocess.run(command, capture_output=True, text=True, check=True)
    old = json.loads(done.stdout)
    new = SWEEP.sweep(sample.directory, tmp_path, foreign_names())
    assert old.keys() == new.keys()
    # The old install has no observation_summary reader; every other case it read.
    read_by_old = {k for k, v in old.items() if v == "ok"}
    assert {k for k, v in old.items() if v != "ok"} == {
        k for k in old if k.startswith("observation_summary|")
    }
    assert read_by_old <= {k for k, v in new.items() if v == "ok"}
    assert {k for k in old if not k.startswith("observation_summary|")} == read_by_old


def _kind_cases(*groups):
    return {f"{kind}|kind|{label}" for kind in SWEEP.KINDS for label in groups}


def test_every_legacy_document_with_a_kind_member_that_is_not_a_string_reads(sample, tmp_path):
    outcome = SWEEP.sweep_kind(sample.directory, tmp_path)
    taken = {k for k, v in outcome.items() if v == "ok"}
    assert taken == _kind_cases(*SWEEP.NOT_A_TAG), sorted(set(outcome) - taken)


def test_a_string_kind_member_is_a_tag_and_is_refused_where_it_is_found(sample, tmp_path):
    outcome = SWEEP.sweep_kind(sample.directory, tmp_path)
    refused = {k: v for k, v in outcome.items() if v != "ok"}
    assert set(refused) == _kind_cases(*SWEEP.A_TAG, "other_kind")
    for case, message in refused.items():
        name = case.split("|")[0]
        assert message.startswith(f"WireError: {name} (version 1): field kind: "), message
        if case.endswith(("unknown_text", "empty_text")):
            assert "unknown kind" in message and "not a string" in message, message
        else:
            assert "document is tagged" in message, message


@pytest.mark.skipif(
    not SITE,
    reason="PROTRELAY_LEGACY_SITE is not set; point it at an old protrelay install to compare "
    "its readers with the installed build's",
)
def test_the_old_readers_took_every_kind_member_and_the_installed_build_takes_the_non_tags(
    sample, tmp_path
):
    command = [
        sys.executable,
        str(HERE / "extension_sweep.py"),
        "--site",
        SITE,
        "--sample",
        str(sample.directory),
        "--kind-member",
    ]
    old = json.loads(subprocess.run(command, capture_output=True, text=True, check=True).stdout)
    new = SWEEP.sweep_kind(sample.directory, tmp_path)
    assert old.keys() == new.keys()
    # The old install has no observation_summary reader; every other case it read, strings too.
    assert {k for k, v in old.items() if v != "ok"} == {
        k for k in old if k.startswith("observation_summary|")
    }
    # The installed build reads every case that is not a tag. A string `kind` is the one
    # difference: an explicit tag that no reader knows is refused (see docs/compatibility.md).
    assert {k for k in old if old[k] != "no reader" and new[k] == "ok"} == {
        k for k in old if k.split("|")[2] in SWEEP.NOT_A_TAG and not k.startswith("observation")
    }
    assert {k for k, v in new.items() if v == "ok"} >= _kind_cases(*SWEEP.NOT_A_TAG)
    assert {k for k, v in new.items() if v != "ok"} == _kind_cases(*SWEEP.A_TAG, "other_kind")


def merged(base, other):
    """``base`` plus the members of ``other`` that its own kind does not declare."""
    kind, document = base
    foreign = {
        k: v
        for k, v in other[1].items()
        if k not in wire.KINDS[kind].fields and k not in (wire.TAG, wire.VERSION, "_result_id")
    }
    return {k: v for k, v in document.items() if k != "_result_id"} | foreign


def test_a_merged_legacy_document_is_refused_exactly_when_it_also_reads_as_the_other_kind(sample):
    documents = SWEEP.documents(sample.directory)
    refused, tolerated = [], []
    for kind in SWEEP.KINDS:
        for other in SWEEP.KINDS:
            if other == kind:
                continue
            document = merged((kind, documents[kind]), (other, documents[other]))
            only_here = set(wire.KINDS[kind].fields) - set(wire.KINDS[other].fields)
            twin = {k: v for k, v in document.items() if k not in only_here}
            try:
                wire.check(twin, other)
                also = True
            except WireError:
                also = False
            try:
                wire.check(document, kind)
                taken = True
            except WireError as exc:
                taken = False
                assert f"not of {kind}" in str(exc), (kind, other, str(exc))
                assert f"required members of {other}" in str(exc), (kind, other, str(exc))
            assert taken == (not also), (kind, other)
            (tolerated if taken else refused).append(f"{kind}+{other}")
    # Both outcomes occur, so the table is not vacuous.
    assert refused and tolerated, (refused, tolerated)
    assert "score_batch+staged_parents" in refused
    assert "worker_result+shard" in refused
    # A shard registered before an attempt names no `attempt`, so it lacks a worker return's
    # required members; `members` is a list there and a mapping in a staged bundle.
    assert "shard+worker_result" in tolerated
    assert "shard+staged_parents" in tolerated

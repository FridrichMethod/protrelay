"""Read-only semantic accessors of lock entries and their documented properties."""

import copy

import pytest

from protrelay import revisions, tools
from protrelay.revisions import DOCUMENTATION_KEYS, parse_lock

SHA = "a" * 40
SHA_B = "b" * 40


def document(**tool_keys):
    return {
        "schema_version": 2,
        **tool_keys,
        "revisions": [
            {
                "id": "v1",
                "adapter_api": 1,
                "source": {"sha": SHA, "url": "https://example.test/x.git", "branch": "main"},
                "python": "3.12",
                "models": [{"id": "m"}],
                "artifacts": [{"id": "w", "kind": "weights", "sha256": None}],
                "asset_policy": {"mode": ["a"]},
                "bundled_source_weights": [{"path": "p"}],
                "transitive_sources": ["x"],
                "metadata_overrides": {"k": 1},
                "source_snapshot_exceptions": {"f": "reason"},
            },
            {"id": "v2", "adapter_api": 1, "source": {"sha": SHA_B}},
        ],
    }


def parse(doc):
    import json

    return parse_lock(json.dumps(doc), "tool")


def test_revision_properties_are_read_through_accessors():
    first, second = parse(document()).revisions
    assert (first.python, first.source_url, first.source_branch) == (
        "3.12",
        "https://example.test/x.git",
        "main",
    )
    assert first.artifact_ids == ("w",)
    assert first.asset_policy == {"mode": ["a"]}
    assert first.bundled_source_weights == ({"path": "p"},)
    assert first.transitive_sources == ("x",)
    assert first.metadata_overrides == {"k": 1}
    assert first.source_snapshot_exceptions == {"f": "reason"}
    assert set(first.documentation) == DOCUMENTATION_KEYS
    assert (second.python, second.provenance_url, second.asset_policy) == (None, None, {})
    assert second.bundled_source_weights == () and second.documentation == {}


def test_accessors_return_copies():
    lock = parse(document())
    revision = lock.revisions[0]
    snapshot = copy.deepcopy(revision.raw)
    revision.asset_policy["mode"].append("tampered")
    revision.metadata_overrides["k"] = 2
    revision.documentation["asset_policy"].clear()
    revision.artifacts[0]["id"] = "other"
    revision.bundled_source_weights[0]["path"] = "q"
    revision.transitive_sources[0:1]
    assert revision.raw == snapshot


def test_entry_is_one_concept_under_two_spellings():
    assert parse(document(entrypoint="python")).entry == "python"
    assert parse(document(binding_entry="python")).entry == "python"
    assert parse(document(entrypoint="python", binding_entry="python")).entry == "python"
    assert parse(document()).entry is None
    with pytest.raises(ValueError, match="two different binding entries"):
        _ = parse(document(entrypoint="python", binding_entry="python3")).entry


def test_binding_kinds_default_to_none_stated():
    assert parse(document(binding_kinds=["venv", "sif"])).binding_kinds == ("venv", "sif")
    assert parse(document()).binding_kinds == ()


def test_every_shipped_lock_has_one_entry_and_documentation_keys_are_never_selectors():
    for label in tools.TOOLS:
        lock = revisions.lock(label)
        if lock is None:
            continue
        assert lock.entry in (None, "python")
        for revision in lock.revisions:
            assert set(revision.documentation) <= DOCUMENTATION_KEYS
            assert revisions.lock(label).select(revision.sha) is revision


def test_source_facts_are_still_selected_by_the_exact_sha():
    lock = parse(document())
    assert lock.select(SHA).id == "v1"
    for near in (SHA.upper(), SHA[:7], "v1"):
        with pytest.raises(revisions.UnregisteredRevision):
            lock.select(near)

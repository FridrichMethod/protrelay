"""Snapshot the emitted artifact roles, document key sets and states.

Later changes to a role name, a document key or a state must be deliberate: they change a
snapshot here in the same commit. ``vocabulary.json`` was observed with the 75cc0f72 wheel and
the 20672cd candidate, which agree on every entry. Roles are identity-bearing, so a changed
role list is a changed scientific identity.
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def test_emitted_roles_per_adapter_fixture(vocabulary, observation):
    assert observation["roles"] == vocabulary["roles"]


def test_roles_are_the_ordered_lists_that_identity_hashes(vocabulary):
    roles = vocabulary["roles"]
    assert roles["opendde-complex"]["roles"] == ["structure", "full_confidence", "confidence"]
    assert roles["colabfold-query-only"]["roles"] == ["a3m_A", "provenance"]
    assert roles["ligandmpnn-single"]["roles"] == ["sequences"]
    assert roles["ligandmpnn-draw-plan"]["roles"] == ["sequences_0", "sequences_1"]
    assert roles["boltz-draws"]["roles"][:4] == [
        "draw_0_structure",
        "draw_0_confidence",
        "draw_0_plddt",
        "draw_0_pae",
    ]
    assert roles["boltzgen-controls-collect"]["roles"] == [
        "protocol",
        "native_structure",
        "placeholder",
        "native_metadata",
        "backbone",
        "features",
        "projection",
    ]
    assert roles["pxdesign-placeholder"]["roles"] == ["native_structure", "backbone", "placeholder"]
    assert roles["esmfold2-invalid"]["roles"] == ["native_invalid"]
    assert roles["esm3dg-stability"]["roles"] == roles["saprotdg-stability"]["roles"] == ["score"]


def test_design_and_fold_collects_freeze_their_ordered_roles(vocabulary):
    """Complete-state fixtures of the labels whose probe collect starts as ``missing``.

    The lists were observed with the 75cc0f72 wheel and the 20672cd candidate, which agree.
    The ``missing`` fixtures stay as the empty-emission baseline.
    """
    roles = vocabulary["roles"]
    for missing in ("rfd4-missing", "bindcraft2-missing"):
        assert roles[missing]["state"] == "missing" and roles[missing]["roles"] == []
    rfd4 = ["backbone", "native_config", "batch_observation"]
    for member in ("rfd4-complete-first", "rfd4-complete-second"):
        assert roles[member]["state"] == "complete" and roles[member]["roles"] == rfd4
    assert roles["rfd4-contract-complete"]["roles"] == [
        *rfd4,
        "materialization",
        "chemistry",
    ]
    campaign = ["receipt", "trajectories", "state", "campaign_metadata", "backbone"]
    assert roles["bindcraft2-generation-complete"]["roles"] == campaign
    assert roles["bindcraft2-ranked-complete"]["roles"] == [
        *campaign,
        "ranking",
        "ranked_structure_0",
        "ranked_structure_1",
    ]
    assert roles["bindcraft2-rejected"]["state"] == "rejected"
    assert roles["bindcraft2-rejected"]["roles"] == campaign
    assert roles["bindcraft2-failed"]["state"] == "failed"
    assert roles["bindcraft2-failed"]["roles"] == ["receipt"]
    assert roles["boltz-complex"]["state"] == "complete"
    assert roles["boltz-complex"]["roles"] == ["structure", "confidence", "plddt", "pae"]
    arrays = ["structure", "confidence", "confidence_arrays"]
    for label in ("esmfold2-fast-complex", "esmfold2-full-complex"):
        assert roles[label]["state"] == "complete" and roles[label]["roles"] == arrays
    assert roles["esmfold2-full-draws"]["roles"] == [
        f"draw_{i}_{role}" for i in range(2) for role in arrays
    ]


def test_receipt_roles_differ_from_emitted_roles_as_a_frozen_fact(vocabulary, observation):
    """F-04: placeholder receipts declare roles that no adapter emits.

    The receipt text and the emitted roles both feed artifact digests, so neither side changes
    here; a later fix chooses a side deliberately and updates this snapshot with it.
    """
    facts = vocabulary["known_discrepancies"]["F-04"]
    assert set(facts) == {
        "boltzgen-plain-collect",
        "boltzgen-controls-collect",
        "pxdesign-placeholder",
    }
    for fact in facts.values():
        assert fact["declared"]["prepared_structure"] == "placeholder_structure"
        assert "placeholder" in fact["emitted"] and "placeholder_structure" not in fact["emitted"]
        assert "placeholder_structure" in fact["declared_not_emitted"]
    boltzgen = facts["boltzgen-plain-collect"]
    assert boltzgen["declared"]["native_metadata"] == "boltzgen_native_metadata"
    assert boltzgen["declared_not_emitted"] == ["boltzgen_native_metadata", "placeholder_structure"]
    assert "native_metadata" in boltzgen["emitted"]
    assert vocabulary["known_discrepancies"]["F-04"] == {
        name: {
            "declared": record["receipt_output_artifact_roles"],
            "emitted": record["roles"],
            "declared_not_emitted": sorted(
                set(record["receipt_output_artifact_roles"].values()) - set(record["roles"])
            ),
        }
        for name, record in sorted(observation["roles"].items())
        if "receipt_output_artifact_roles" in record
    }


def test_document_key_sets_and_schema_versions(vocabulary, observation):
    documents = vocabulary["documents"]
    assert observation["vocabulary"]["documents"] == documents
    for kind in (
        "worker_results",
        "checkpoint_return",
        "scores",
        "staged_manifest",
        "observation_summary",
        "store_manifest",
        "shard_request",
    ):
        assert documents[kind]["schema_version"] == 1, kind


def test_documents_written_by_the_old_wheel_have_the_snapshot_key_sets(vocabulary, support):
    """The committed 75cc0f72 samples carry the same shapes the snapshot records."""
    assert support.document_keysets(HERE / "legacy") == vocabulary["documents"]


def test_accepted_states(vocabulary, observation):
    assert observation["vocabulary"]["states"] == vocabulary["states"]
    assert vocabulary["states"] == {
        "attempt_observation_states": [
            "pending",
            "running",
            "terminal",
            "unknown",
            "not_submitted",
        ],
        "result_states": ["complete", "rejected", "failed", "missing"],
    }


def test_snapshot_records_that_both_wheels_agree(vocabulary):
    assert vocabulary["legacy_differences"] == {"roles": {}, "vocabulary": {}}
    assert (
        vocabulary["baselines"]["legacy"]["source_sha"]
        == (json.loads((HERE / "legacy" / "manifest.json").read_text())["writer"]["source_sha"])
    )

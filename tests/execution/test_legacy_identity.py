"""Legacy shards keep the task identities written by the 75cc0f72 distribution.

The expected digests were computed by that distribution for these exact documents. A
legacy shard has no content-verification evidence for a locator that no input declares, and
one path declared under two roles resolves by input order; both behaviors are part of the
frozen algorithm.
"""

import pytest

from protrelay.execution import task_identity
from protrelay.execution.protocol import NO_EVIDENCE, input_evidence

BACKBONE = [{"role": "backbone", "path": "/staged/a.pdb", "sha256": "a" * 64}]
SHARED = [
    {"role": "b", "path": "/s/x", "sha256": "b" * 64},
    {"role": "a", "path": "/s/x", "sha256": "b" * 64},
]
GOLDEN = {
    "locator": "014893d0cc92a0ade9e333aee4d95a6d84fc4fd5460ee72983bbb1fd47fec10f",
    "reference": "014893d0cc92a0ade9e333aee4d95a6d84fc4fd5460ee72983bbb1fd47fec10f",
    "no_inputs_bare": "549e70f6d41b4ffa2da1b5dbbb0d3b985196a52eba1c1aabd40d248b294f9542",
    "two_roles_ab": "07e657aaf46fab8bebf23311bbeb9ebad76c691ae425a1e6bbdafc9afa6376ee",
    "two_roles_ba": "1e8fddae2918118eda6fe89c235850d4905c0ce14309930d3adab5b4ca7613eb",
    "rfd4_unit": "d5a83a19bd225a95b83b6f3aa16447cc6334683c11852d9b03f2555b6a0fff32",
}


def shard(**override):
    document = {
        "schema_version": 1,
        "shard_id": "s",
        "tool": "ligandmpnn",
        "protocol": {"dtype": "fp32", "mode": "x"},
        "members": [
            {
                "member_id": "m",
                "spec": {"backbone": "/staged/a.pdb", "seed": 5, "chains_to_design": ["A"]},
            }
        ],
        "inputs": BACKBONE,
        "timeout": 1,
    }
    return document | override


def reference_spec(**spec):
    return [{"member_id": "m", "spec": spec}]


CASES = {
    "locator": shard(),
    "reference": shard(
        members=reference_spec(backbone={"$artifact": "backbone"}, seed=5, chains_to_design=["A"])
    ),
    "no_inputs_bare": shard(inputs=[], members=reference_spec(backbone="model.pdb", seed=5)),
    "two_roles_ab": shard(inputs=SHARED, members=reference_spec(backbone="/s/x")),
    "two_roles_ba": shard(inputs=SHARED[::-1], members=reference_spec(backbone="/s/x")),
    "rfd4_unit": shard(
        tool="rfd4",
        members=reference_spec(annotated_cif={"$artifact": "backbone"}),
        unit_spec={
            "seed": 5,
            "batch_size": 1,
            "members": [{"member_id": "m", "annotated_cif": "/staged/a.pdb"}],
        },
    ),
}


@pytest.mark.parametrize("name", sorted(GOLDEN))
def test_legacy_shards_hash_as_the_archived_distribution_did(name):
    assert task_identity(CASES[name]) == GOLDEN[name]
    # Naming the legacy mode, or naming nothing, is the same algorithm.
    assert task_identity(CASES[name] | {"execution_mode": "legacy"}) == GOLDEN[name]


def test_entering_validated_mode_is_a_new_identity_beside_the_legacy_one():
    legacy = task_identity(CASES["reference"])
    validated = task_identity(CASES["reference"] | {"execution_mode": "validated"})
    assert validated != legacy
    assert task_identity(CASES["reference"]) == legacy


def test_legacy_shards_carry_no_content_verification_evidence():
    for document in CASES.values():
        assert input_evidence(document)["content_verification"] == NO_EVIDENCE

"""The inspected input slots of a shard with the source policy recorded at its execution."""

from protrelay.execution.protocol import VERIFIED, bind_shard, recorded_policy
from protrelay.execution.worker import members_of


def input_evidence(shard, result=None):
    """Return the inspected slots and the source policy recorded at execution."""
    members_of(shard)
    _, evidence = bind_shard(shard)
    return {
        "content_verification": VERIFIED,
        "slots": evidence,
        "paths_named_inside_bound_documents_not_covered": [
            {"scope": row["scope"], "field": row["field"], "reason": row["reason"]}
            for row in evidence
            if row.get("inspection") == "declared_only"
        ],
        "policy": recorded_policy(result),
    }

import json
from dataclasses import asdict

import pytest

from protrelay.contracts import Artifact
from protrelay.contracts.roles import role_matches
from protrelay.execution.checkpoints import checkpoint_return, object_locator
from protrelay.pipeline import declared_roles


def test_role_entries_are_exact_names_or_dimension_templates():
    assert role_matches("structure", "structure")
    assert not role_matches("structure", "draw_0_structure")
    assert role_matches("draw_{draw}_structure", "draw_12_structure")
    assert not role_matches("draw_{draw}_structure", "draw_x_structure")
    assert not role_matches("draw_{draw}_structure", "structure")
    # A role that merely contains braces matches itself; malformed templates match nothing else.
    assert role_matches("draw_{draw}_x", "draw_{draw}_x")
    assert not role_matches("a_{nope}", "a_1") and role_matches("a_{nope}", "a_{nope}")
    assert not role_matches("a_{draw", "a_1") and not role_matches(3, "3")


def envelope(tmp_path, roles):
    files = []
    for role in roles:
        path = tmp_path / role
        path.write_text(role)
        files.append(asdict(Artifact.from_path(role, path)))
    row = {"member_id": "m", "tool": "boltz", "state": "complete", "metadata": {}}
    return {
        "schema_version": 2,
        "kind": "worker_result",
        "shard_id": "s",
        "attempt": "a",
        "task_id": "t",
        "protocol_id": "p",
        "results": [row | {"artifacts": files}],
    }


def returned(destination):
    document = json.loads((destination / "return.json").read_text())
    return [a["role"] for a in document["results"][0]["artifacts"]], document


def test_exact_role_lists_keep_their_behavior_and_templates_select_every_draw(tmp_path):
    emitted = [f"draw_{i}_{r}" for i in (0, 1) for r in ("structure", "confidence", "pae")]
    emitted.append("site_extra")
    made = envelope(tmp_path, emitted)
    exact = tmp_path / "exact"
    checkpoint_return(made, {"directory": str(exact), "roles": ["draw_1_pae", "site_extra"]})
    assert returned(exact)[0] == ["draw_1_pae", "site_extra"]
    templated = tmp_path / "templated"
    checkpoint_return(
        made, {"directory": str(templated), "roles": ["draw_{draw}_structure", "site_extra"]}
    )
    roles, document = returned(templated)
    assert roles == ["draw_0_structure", "draw_1_structure", "site_extra"]
    for artifact in document["results"][0]["artifacts"]:
        assert artifact["path"] == object_locator(artifact["sha256"], tmp_path / artifact["role"])
        assert (templated / artifact["path"]).read_text() == artifact["role"]
    nothing = tmp_path / "nothing"
    checkpoint_return(made, {"directory": str(nothing), "roles": []})
    assert returned(nothing)[0] == []


def test_declared_roles_select_a_whole_class_of_output(tmp_path):
    emitted = ["structure", "confidence", "plddt", "pae"]
    made = envelope(tmp_path, emitted)
    roles = declared_roles("boltz", kind="confidence")
    assert roles == [
        "confidence",
        "draw_{draw}_confidence",
        "plddt",
        "draw_{draw}_plddt",
        "pae",
        "draw_{draw}_pae",
    ]
    destination = tmp_path / "out"
    checkpoint_return(made, {"directory": str(destination), "roles": roles})
    assert returned(destination)[0] == ["confidence", "plddt", "pae"]
    with pytest.raises(ValueError, match="explicit output roles"):
        checkpoint_return(made, {"directory": str(destination), "roles": "structure"})

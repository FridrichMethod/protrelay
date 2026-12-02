"""An exact legacy role string selects only that role in ``checkpoint_return``.

Role lists of existing exports name roles verbatim. Template entries such as
``draw_{draw}_structure`` are additive: a brace-free string selects only the role it spells.
"""

import json
from dataclasses import asdict

import pytest

from protrelay.contracts import Artifact
from protrelay.execution.checkpoints import checkpoint_return

EMITTED = [
    "structure",
    "draw_0_structure",
    "draw_1_structure",
    "draw_0_pae",
    "draw_{draw}_note",
    "draw_0_note",
]


@pytest.fixture
def made(tmp_path):
    files = []
    for index, role in enumerate(EMITTED):
        path = tmp_path / f"file{index}"
        path.write_text(role)
        files.append(asdict(Artifact.from_path(role, path)))
    row = {"member_id": "m", "tool": "boltz", "state": "complete", "metadata": {}}
    return {
        "schema_version": 1,
        "shard_id": "s",
        "attempt": "a",
        "task_id": "t",
        "protocol_id": "p",
        "results": [row | {"artifacts": files}],
    }


def selected(made, tmp_path, roles):
    destination = tmp_path / "bundle"
    checkpoint_return(made, {"directory": str(destination), "roles": roles})
    document = json.loads((destination / "return.json").read_text())
    return [a["role"] for a in document["results"][0]["artifacts"]]


@pytest.mark.parametrize(
    ("roles", "expected"),
    [
        (["structure"], ["structure"]),
        (["draw_1_structure"], ["draw_1_structure"]),
        (["draw_0_pae", "structure"], ["structure", "draw_0_pae"]),
    ],
)
def test_exact_role_strings_select_only_those_roles(made, tmp_path, roles, expected):
    assert selected(made, tmp_path, roles) == expected


def test_a_role_that_contains_braces_still_selects_itself(made, tmp_path):
    """No adapter emits such a role; the entry is also a template, so it may select more."""
    assert "draw_{draw}_note" in selected(made, tmp_path, ["draw_{draw}_note"])


def test_template_entries_add_to_exact_strings_without_changing_them(made, tmp_path):
    roles = selected(made, tmp_path, ["structure", "draw_{draw}_structure"])
    assert roles == ["structure", "draw_0_structure", "draw_1_structure"]

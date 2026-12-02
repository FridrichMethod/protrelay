"""Coordinator refusals that keep one owner per member: foreign returns and slot accounting."""

from dataclasses import replace

import pytest

from protrelay.execution import Coordinator, Observation

from .test_ownership import envelope, resource, shard


def row(member, tool="rfd4", state="complete"):
    return {"member_id": member, "tool": tool, "state": state, "artifacts": [], "metadata": {}}


@pytest.mark.parametrize(
    "foreign",
    [row("zz"), row("m1", tool="boltz")],
    ids=["member outside the shard", "tool other than the shard's"],
)
def test_a_return_row_of_another_member_or_tool_is_refused(tmp_path, foreign):
    coordinator = Coordinator(tmp_path / "owner.db")
    coordinator.register(shard("A", ["m1", "m2"]))
    (a,) = coordinator.reserve([resource("local")])
    with pytest.raises(ValueError, match="Unexpected tool or member"):
        coordinator.accept_return(a.token, envelope(a, [foreign]))
    population = coordinator.population("A")
    assert population["accepted"] == []
    assert population["outstanding"] == ["m1", "m2"]


def test_a_return_row_outside_the_attempts_admit_list_is_refused(tmp_path):
    coordinator = Coordinator(tmp_path / "owner.db")
    coordinator.register(shard("A", ["m1", "m2"]))
    (first,) = coordinator.reserve([resource("local")])
    coordinator.observe(first.token, Observation("terminal", restartable=False))
    coordinator.accept_return(first.token, envelope(first, [row("m1")]), reconciled=True)
    (second,) = coordinator.reserve([resource("local")])
    assert second.admit == ("m2",)
    # m1 belongs to the shard but was accepted earlier, so this attempt did not admit it.
    with pytest.raises(ValueError, match="Unexpected tool or member"):
        coordinator.accept_return(second.token, envelope(second, [row("m1")]))
    assert coordinator.population("A")["outstanding"] == ["m2"]


def test_active_attempts_occupy_the_sites_slots(tmp_path):
    coordinator = Coordinator(tmp_path / "owner.db")
    for name, member in (("A", "m1"), ("B", "m2"), ("C", "m3")):
        coordinator.register(shard(name, [member]))
    one = resource("local")
    assert len(coordinator.reserve([one])) == 1
    # The only slot is held by the first attempt until it is reconciled.
    assert coordinator.reserve([one]) == []
    two = replace(one, slots=2)
    assert len(coordinator.reserve([two])) == 1
    assert coordinator.reserve([two]) == []


def test_registration_refuses_a_preassigned_attempt_or_binding(tmp_path):
    coordinator = Coordinator(tmp_path / "owner.db")
    for key, value in (("attempt", "pre"), ("binding", {}), ("admit", ["m3"])):
        with pytest.raises(ValueError, match="preassign"):
            coordinator.register(shard("C", ["m3"]) | {key: value})

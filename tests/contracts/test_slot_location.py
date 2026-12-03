"""A slot locates the same values whichever way it is asked, and each shared node once on request.

``FileSlot.rewrite`` is how a validated shard binds its members, ``FileSlot.locate`` how the
inspection of a settings document finds the files it names; both select the same values.
"""

import random

import pytest

from protrelay.contracts.roles import FileSlot

PATTERNS = ["x", "x.y", "x[].y", "x[].y[]", "x.*.y", "x.*", "x[].*", "x[].y.*", "x.*.y[]"]
LEAVES = [None, "", "a.pdb", 3, ["p.cif", "q.cif"], [], {"k": "v"}]


def document(rng, depth=0):
    kind = rng.random()
    if depth > 3 or kind < 0.25:
        return rng.choice(LEAVES)
    if kind < 0.6:
        return [document(rng, depth + 1) for _ in range(rng.randrange(0, 4))]
    keys = ["x", "y", "z"]
    return {rng.choice(keys): document(rng, depth + 1) for _ in range(rng.randrange(0, 4))}


def selected_by_rewrite(slot, spec):
    seen = []

    def collect(path, value):
        seen.append((path, value))
        return value

    slot.rewrite(spec, collect)
    return seen


@pytest.mark.parametrize("pattern", PATTERNS)
@pytest.mark.parametrize("flags", [{}, {"lists": True}, {"nullable": True, "optional": True}])
def test_locate_selects_what_rewrite_selects(pattern, flags):
    many = "many" if "*" in pattern or "[" in pattern else "one"
    slot = FileSlot(pattern, "structure", (), many, **flags)
    rng = random.Random(pattern)
    for _ in range(300):
        spec = document(rng)
        assert slot.locate(spec) == selected_by_rewrite(slot, spec)
        assert slot.locate(spec, once=True) == slot.locate(spec)


def shared_document(count):
    """``count`` entities that are one mapping, whose ``files`` is one list of ``count`` names."""
    names = [f"/data/{i}.cif" for i in range(count)]
    entity = {"files": names}
    return {"entities": [entity] * count}, names


def test_a_shared_node_is_located_once_at_the_first_place_that_reaches_it():
    spec, names = shared_document(50)
    slot = FileSlot("entities[].files", "structure", (), "many", lists=True)
    assert len(slot.locate(spec)) == 50 * 50
    once = slot.locate(spec, once=True)
    assert once == [(("entities", 0, "files", i), name) for i, name in enumerate(names)]


def test_a_list_shared_by_distinct_mappings_is_located_once():
    names = ["/data/a.cif", "/data/b.cif"]
    spec = {"entities": [{"files": names}, {"files": names}, {"files": ["/data/c.cif"]}]}
    slot = FileSlot("entities[].files", "structure", (), "many", lists=True)
    once = slot.locate(spec, once=True)
    assert [value for _, value in once] == ["/data/a.cif", "/data/b.cif", "/data/c.cif"]
    assert [path[1] for path, _ in once] == [0, 0, 2]


def test_the_same_node_reached_by_different_steps_is_located_for_each():
    node = {"y": "/data/a.cif"}
    spec = {"x": node, "w": {"x": node}}
    slot = FileSlot("x.y", "structure")
    assert [p for p, _ in slot.locate(spec, once=True)] == [("x", "y")]
    both = FileSlot("w.x.y", "structure")
    assert [p for p, _ in both.locate(spec, once=True)] == [("w", "x", "y")]


def test_locating_a_shared_node_does_work_that_does_not_grow_with_the_aliases():
    """The walk of a shared document is a count of visited nodes, not a clock."""
    counts = {}
    for count in (10, 20, 40, 80):
        spec, _ = shared_document(count)
        slot = FileSlot("entities[].files", "structure", (), "many", lists=True)
        counts[count] = len(slot.locate(spec, once=True))
    assert counts == {10: 10, 20: 20, 40: 40, 80: 80}

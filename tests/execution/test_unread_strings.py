"""The strings of a settings document that no slot reads are listed in document order, once.

The reference is the plain walk over every place with a mark on each list and mapping; the walk
of the inspection must list exactly what it lists, with a shortcut past what holds no string.
"""

import random

import pytest

from protrelay.execution import protocol as protocol_module

STRINGS = [
    "a",
    "x.pdb",
    "/abs/f.cif",
    "./r.txt",
    "note",
    "t.gz",
    "m.cif.gz",
    "a.b",
    "",
    "/declared",
]
KEYS = ["a", "b", "c", "$artifact", 1, "d"]


class Declared:
    """Two declared locators: the text ``/declared`` and the real path ``/abs/f.cif``."""

    def owners(self, value):
        return ["role"] if value in ("/declared", "/abs/f.cif") else []


def reference(content, declared, skip):
    listed, seen, pending = [], set(), [(content, ())]
    while pending:
        value, path = pending.pop()
        if path in skip:
            continue
        if isinstance(value, (list, dict)):
            if id(value) in seen:
                continue
            seen.add(id(value))
        if isinstance(value, list):
            pending.extend((item, (*path, i)) for i, item in reversed(list(enumerate(value))))
        elif isinstance(value, dict):
            if value.keys() == {"$artifact"}:
                listed.append((path, f"$artifact reference {value['$artifact']!r}"))
            else:
                pending.extend((v, (*path, k)) for k, v in reversed(list(value.items())))
        elif isinstance(value, str) and (
            declared.owners(value) or protocol_module._looks_like_path(value)
        ):
            listed.append((path, value))
    return listed


def build(rng, depth, shared):
    kind = rng.random()
    if depth == 0 or kind < 0.35:
        pick = rng.random()
        if pick < 0.4:
            return rng.choice(STRINGS)
        if pick < 0.6:
            return rng.random()
        return rng.choice([None, True, False, rng.randrange(10)])
    if shared and kind < 0.5:
        return rng.choice(shared)
    if kind < 0.8:
        node = [build(rng, depth - 1, shared) for _ in range(rng.randrange(0, 5))]
    elif rng.random() < 0.1:
        node = {"$artifact": rng.choice(["r", 5])}
    else:
        node = {rng.choice(KEYS): build(rng, depth - 1, shared) for _ in range(rng.randrange(0, 5))}
    shared.append(node)
    return node


def paths_of(value, path=()):
    yield path
    if isinstance(value, list):
        for i, item in enumerate(value[:6]):
            yield from paths_of(item, (*path, i))
    elif isinstance(value, dict):
        for key, item in list(value.items())[:6]:
            yield from paths_of(item, (*path, key))


@pytest.mark.parametrize("seed", range(8))
def test_the_unread_strings_are_what_the_plain_walk_lists(seed):
    rng = random.Random(seed)
    declared = Declared()
    for _ in range(400):
        content = build(rng, 5, [])
        if not isinstance(content, (list, dict)):
            content = [content]
        places = list(paths_of(content))[1:]
        skip = frozenset(rng.sample(places, min(len(places), rng.randrange(0, 3))))
        assert protocol_module._unread_strings(content, declared, skip) == reference(
            content, declared, skip
        )


def test_a_list_of_numbers_is_passed_by_and_a_nested_string_is_not():
    declared = Declared()
    numbers = [[0.5, 1.5, 2.5] for _ in range(100)]
    assert protocol_module._unread_strings({"x": numbers}, declared, frozenset()) == []
    numbers[60].append("w.pdb")
    assert protocol_module._unread_strings({"x": numbers}, declared, frozenset()) == [
        (("x", 60, 3), "w.pdb")
    ]
    deep = {"a": [{"b": [{"c": "x.pdb"}]}]}
    assert protocol_module._unread_strings(deep, declared, frozenset()) == [
        (("a", 0, "b", 0, "c"), "x.pdb")
    ]


def test_a_reference_is_listed_where_it_stands_even_among_numbers():
    declared = Declared()
    content = {"a": [{"$artifact": 5}], "b": {"c": [{"$artifact": "role"}]}}
    assert protocol_module._unread_strings(content, declared, frozenset()) == [
        (("a", 0), "$artifact reference 5"),
        (("b", "c", 0), "$artifact reference 'role'"),
    ]


def test_a_cycle_of_aliases_ends():
    node = ["x.pdb"]
    node.append(node)
    assert protocol_module._unread_strings(node, Declared(), frozenset()) == [((0,), "x.pdb")]

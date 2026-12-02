"""RFD4 ordered RNG stream and its complete replay unit, on CPU with synthetic outputs.

Fixture evidence only: the batch observation and the generated structures are written by
the test, no native process runs.
"""

import json
from pathlib import Path

import gemmi
import pytest

from protrelay.contracts import identity
from protrelay.runtime.native import contract
from protrelay.tools.design import rfd4

UNIT = contract.REPLAY["rfd4"]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return path


def structure(path):
    model = gemmi.Model(1)
    chain = gemmi.Chain("X")
    residue = gemmi.Residue()
    residue.name = "ALA"
    residue.seqid = gemmi.SeqId(1, " ")
    for i, label in enumerate(("N", "CA", "C", "O")):
        atom = gemmi.Atom()
        atom.name = label
        atom.element = gemmi.Element(label[0])
        atom.pos = gemmi.Position(i, i * 0.5, 0)
        residue.add_atom(atom)
    chain.add_residue(residue)
    model.add_chain(chain)
    coordinates = gemmi.Structure()
    coordinates.add_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    document = coordinates.make_mmcif_document()
    block = document.sole_block()
    category = block.get_mmcif_category("_atom_site.")
    category["annotation_src-component_1_atom"] = [False] * len(category["id"])
    block.set_mmcif_category("_atom_site.", category)
    document.write_file(str(path))
    return path


def unit_spec(tmp_path, ids=("a", "b", "c"), *, width=2, seed=11):
    source = structure(tmp_path / "in.cif")
    return {
        "seed": seed,
        "batch_size": width,
        "model_snapshot": str(tmp_path),
        "members": [
            {"member_id": name, "requested_seed": seed + i, "annotated_cif": str(source)}
            for i, name in enumerate(ids)
        ],
    }


def native_outputs(invocation, batches, *, seed=11, width=2, events=()):
    """Write the observation and every generated structure the batches name."""
    work = Path(invocation.cwd)
    write(work / "hydra/.hydra/config.yaml", {"seed": seed, "batch_size": width})
    write(
        work / "batches.json",
        {
            "checkpoint_loads": 1,
            "events": list(events),
            "native_batches": [
                {
                    "batch_index": i,
                    "example_ids": names,
                    "tokens_per_member": [3] * len(names),
                    "padded_tokens": 3,
                    "precision": "bf16",
                }
                for i, names in enumerate(batches)
            ],
        },
    )
    for names in batches:
        for name in names:
            stem = name + "_job0"
            structure(work / "native" / stem / (stem + "_generated.cif"))


def examples(invocation):
    return [m["example"] for m in invocation.settings["members"]]


def test_unit_keeps_registered_member_order_in_its_identity(tmp_path):
    forward = rfd4.prepare(unit_spec(tmp_path), tmp_path / "forward")
    again = rfd4.prepare(unit_spec(tmp_path), tmp_path / "again")
    unit = forward.settings[UNIT.unit]
    assert [m["member_id"] for m in unit[UNIT.members]] == ["a", "b", "c"]
    assert forward.settings[UNIT.identity] == identity(unit)
    assert again.settings[UNIT.identity] == forward.settings[UNIT.identity]
    # Swapping the two trailing members moves requested seeds: another stream, another unit.
    spec = unit_spec(tmp_path)
    spec["members"][1], spec["members"][2] = spec["members"][2], spec["members"][1]
    spec["members"][1]["requested_seed"], spec["members"][2]["requested_seed"] = (
        spec["members"][2]["requested_seed"],
        spec["members"][1]["requested_seed"],
    )
    swapped = rfd4.prepare(spec, tmp_path / "swapped")
    assert swapped.settings[UNIT.identity] != forward.settings[UNIT.identity]
    for field, value in (("seed", 12), ("width", 3)):
        changed = rfd4.prepare(unit_spec(tmp_path, **{field: value}), tmp_path / f"changed-{field}")
        assert changed.settings[UNIT.identity] != forward.settings[UNIT.identity]


def test_every_member_of_a_complete_observation_is_collected_in_native_order(tmp_path):
    inv = rfd4.prepare(unit_spec(tmp_path), tmp_path / "run")
    names = examples(inv)
    native_outputs(inv, [names[:2], names[2:]])
    results = {m: rfd4.collect(inv, m) for m in ("a", "b", "c")}
    assert {m: r.state for m, r in results.items()} == dict.fromkeys("abc", "complete")
    assert [(r.metadata["batch_index"], r.metadata["position"]) for r in results.values()] == [
        (0, 0),
        (0, 1),
        (1, 0),
    ]
    assert {r.metadata["replay_id"] for r in results.values()} == {inv.settings[UNIT.identity]}


def test_a_prefix_of_the_registered_order_leaves_the_rest_missing(tmp_path):
    inv = rfd4.prepare(unit_spec(tmp_path), tmp_path / "run")
    names = examples(inv)
    native_outputs(inv, [names[:2]])
    assert rfd4.collect(inv, "a").state == "complete"
    assert rfd4.collect(inv, "b").state == "complete"
    assert rfd4.collect(inv, "c").state == "missing"


@pytest.mark.parametrize("order", [[2, 0, 1], [1, 0, 2], [0, 2]])
def test_native_order_other_than_the_registered_prefix_fails_every_member(tmp_path, order):
    inv = rfd4.prepare(unit_spec(tmp_path), tmp_path / "run")
    names = examples(inv)
    native_outputs(inv, [[names[i] for i in order]])
    for member in ("a", "b", "c"):
        assert rfd4.collect(inv, member).state == "failed"


def test_member_outside_the_unit_is_refused(tmp_path):
    inv = rfd4.prepare(unit_spec(tmp_path), tmp_path / "run")
    native_outputs(inv, [examples(inv)[:2]])
    result = rfd4.collect(inv, "outsider")
    assert result.state == "failed"
    assert "outside" in result.metadata["reason"]


@pytest.mark.parametrize("resolved", [{"seed": 12, "width": 2}, {"seed": 11, "width": 3}])
def test_native_config_that_differs_from_the_unit_fails(tmp_path, resolved):
    inv = rfd4.prepare(unit_spec(tmp_path), tmp_path / "run")
    native_outputs(inv, [examples(inv)[:2]], seed=resolved["seed"], width=resolved["width"])
    assert rfd4.collect(inv, "a").state == "failed"


def test_insertion_event_of_an_unobserved_example_fails_the_unit(tmp_path):
    inv = rfd4.prepare(unit_spec(tmp_path), tmp_path / "run")
    names = examples(inv)
    native_outputs(inv, [names[:2]], events=[{"example_id": names[2]}])
    assert rfd4.collect(inv, "a").state == "failed"


def test_unit_survives_a_json_round_trip_of_the_invocation(tmp_path):
    from protrelay.contracts import NativeInvocation

    inv = rfd4.prepare(unit_spec(tmp_path), tmp_path / "run")
    native_outputs(inv, [examples(inv)[:2]])
    stored = NativeInvocation(**json.loads(json.dumps(inv.__dict__ | {"argv": list(inv.argv)})))
    assert [rfd4.collect(stored, m) for m in ("a", "b")] == [
        rfd4.collect(inv, m) for m in ("a", "b")
    ]

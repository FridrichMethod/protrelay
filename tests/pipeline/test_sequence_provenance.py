"""Draw temperature and seed provenance through prepare, collect and the sequence view.

The calls are the real `ligandmpnn.prepare`, `ligandmpnn.collect` and `sequence_view` on CPU;
the native FASTA files are stand-ins written to the paths the call expects. Fixture evidence
for the readers only: no native tool ran.
"""

import dataclasses
from pathlib import Path

import pytest

from protrelay.pipeline import sequence_view
from protrelay.tools.sequence import ligandmpnn

NATIVE = "AGS:AGS"
DRAWS = ["GGS:AGS", "AAS:AGS"]
PDB = {"chain_order": ["A", "B"], "designed_chains": ["A"]}
ONE = [{"count": 1, "temperature": 0.1, "seed_offset": 0}]


def view_of(result, **kwargs):
    return sequence_view(result, **PDB, **kwargs)


def test_the_view_reports_declared_and_observed_temperature_separately(tmp_path, selection):
    plan = [
        {"count": 2, "temperature": 0.1, "seed_offset": 0},
        {"count": 1, "temperature": 0.5, "seed_offset": 1},
    ]
    invocation = selection.prepare(tmp_path, "design_clean.pdb", plan=plan)
    result = selection.collect(invocation, NATIVE, [DRAWS, DRAWS[:1]])
    assert result.state == "complete", result.metadata
    view = view_of(result)
    assert [(g.temperature, g.seed) for g in view.groups] == [(0.1, 111), (0.5, 112)]
    assert [(d.temperature, d.observed_temperature) for d in view.draws] == [
        (0.1, 0.1),
        (0.1, 0.1),
        (0.5, 0.5),
    ]


def test_a_header_without_a_temperature_states_none_and_is_not_a_conflict(tmp_path, selection):
    invocation = selection.prepare(tmp_path, "design_clean.pdb", plan=ONE)
    result = selection.collect(invocation, NATIVE, [DRAWS[:1]], temperature=selection.OMIT)
    assert result.state == "complete", result.metadata
    (draw,) = view_of(result).draws
    assert (draw.temperature, draw.observed_temperature) == (0.1, None)


@pytest.mark.parametrize("observed", [0.8, 0.1000001])
def test_a_header_temperature_that_contradicts_the_request_fails_collect(
    tmp_path, selection, observed
):
    invocation = selection.prepare(tmp_path, "design_clean.pdb", plan=ONE)
    result = selection.collect(invocation, NATIVE, [DRAWS[:1]], temperature=observed)
    assert result.state == "failed"
    assert (
        f"header temperature {observed} differs from the declared 0.1"
        in (result.metadata["reason"])
    )


def test_a_header_temperature_that_contradicts_the_request_is_refused_by_the_view(
    tmp_path, selection
):
    invocation = selection.prepare(tmp_path, "design_clean.pdb", plan=ONE)
    result = selection.collect(invocation, NATIVE, [DRAWS[:1]])
    assert view_of(result).draws[0].observed_temperature == 0.1
    for texts, where in (
        (selection.fasta_text(NATIVE, DRAWS[:1], temperature=0.8, seed=111), "id=1"),
        (selection.fasta_text(NATIVE, DRAWS[:1], temperature="hot", seed=111), "id=1"),
    ):
        changed = selection.reregister(result, tmp_path, {"sequences": texts})
        with pytest.raises(
            ValueError, match=r"temperature .*(differs from the declared 0\.1|not a)"
        ):
            view_of(changed)
        assert where in texts
    native_only = selection.fasta_text(NATIVE, DRAWS[:1], temperature=0.1, seed=111).replace(
        "design, T=0.1, seed=111, num_res", "design, T=0.9, seed=111, num_res"
    )
    with pytest.raises(ValueError, match="native record: header temperature 0.9 differs"):
        view_of(selection.reregister(result, tmp_path, {"sequences": native_only}))


def test_a_declared_temperature_the_native_tool_cannot_use_is_refused_at_prepare(
    tmp_path, selection
):
    for bad in (0, -0.1, float("nan"), float("inf"), True, "0.1"):
        plan = [{"count": 1, "temperature": bad, "seed_offset": 0}]
        with pytest.raises(ValueError, match="Invalid LigandMPNN native draw schedule"):
            selection.prepare(tmp_path, "design_clean.pdb", plan=plan)


def test_a_negative_seed_offset_is_one_rule_for_prepare_collect_and_view(tmp_path, selection):
    plan = [{"count": 1, "temperature": 0.1, "seed_offset": -1}]
    invocation = selection.prepare(tmp_path, "design_clean.pdb", seed=51, plan=plan)
    assert invocation.argv[invocation.argv.index("--seed") + 1] == "50"
    result = selection.collect(invocation, NATIVE, [DRAWS[:1]])
    assert result.state == "complete", result.metadata
    for kwargs in ({}, {"seed": 51}):
        view = view_of(result, **kwargs)
        assert view.seed == 51
        assert [(g.seed, d.seed) for g in view.groups for d in g.draws] == [(50, 50)]
    with pytest.raises(ValueError, match="seed 52 differs from prepared seed 51"):
        view_of(result, seed=52)
    wrong = selection.collect(invocation, NATIVE, [DRAWS[:1]], seeds={0: 51})
    assert wrong.state == "failed"
    assert "seed 51 differs from native seed 50" in wrong.metadata["reason"]


@pytest.mark.parametrize(
    ("seed", "offset"),
    [(1, 0), (5, -4), (2**31 - 1, 0), (2**31 - 2, 1), (2, -1), (51, -50)],
)
def test_every_native_seed_in_range_runs_the_whole_chain(tmp_path, selection, seed, offset):
    plan = [{"count": 1, "temperature": 0.1, "seed_offset": offset}]
    invocation = selection.prepare(tmp_path, "design_clean.pdb", seed=seed, plan=plan)
    result = selection.collect(invocation, NATIVE, [DRAWS[:1]])
    assert result.state == "complete", result.metadata
    view = view_of(result)
    assert (view.seed, view.draws[0].seed) == (seed, seed + offset)


@pytest.mark.parametrize(
    ("seed", "offset"),
    [(1, -1), (5, -5), (2**31 - 1, 1), (3, -10), (2**31 - 1, 2**31), (1, True), (1, 1.0)],
)
def test_a_native_seed_outside_one_to_two_to_the_31_minus_1_is_refused_at_prepare(
    tmp_path, selection, seed, offset
):
    plan = [{"count": 1, "temperature": 0.1, "seed_offset": offset}]
    with pytest.raises(ValueError, match="Invalid LigandMPNN native draw schedule"):
        selection.prepare(tmp_path, "design_clean.pdb", seed=seed, plan=plan)


@pytest.mark.parametrize("seed", [0, -3, 2**31, True, 1.5])
def test_the_base_seed_is_a_positive_31_bit_integer(tmp_path, selection, seed):
    with pytest.raises(ValueError, match="explicit positive 31-bit seed"):
        selection.prepare(tmp_path, "design_clean.pdb", seed=seed, plan=ONE)


@pytest.mark.parametrize("offset", [-111, 2**31, -(10**12)])
def test_the_view_refuses_a_recorded_plan_whose_native_seed_is_out_of_range(
    tmp_path, selection, offset
):
    invocation = selection.prepare(tmp_path, "design_clean.pdb", plan=ONE)
    result = selection.collect(invocation, NATIVE, [DRAWS[:1]])
    plan = [{**ONE[0], "seed_offset": offset}]
    changed = dataclasses.replace(result, metadata={**result.metadata, "groups": plan})
    with pytest.raises(ValueError, match="native seed of a draw group"):
        view_of(changed, seed=111)


def test_native_record_seed_agrees_with_prepare_at_collect_and_view(tmp_path, selection):
    invocation = selection.prepare(tmp_path, "design_clean.pdb", plan=ONE)
    good = selection.collect(invocation, NATIVE, [DRAWS[:1]])
    artifact = good.artifacts[0]
    path = Path(artifact.path)
    altered = path.read_text().replace("seed=111", "seed=100", 1)
    path.write_text(altered)
    invalid = ligandmpnn.collect(invocation, "m")
    assert invalid.state == "failed" and "native record seed" in invalid.metadata["reason"]
    with pytest.raises(ValueError, match="native record seed"):
        sequence_view(selection.reregister(good, tmp_path, {"sequences": altered}))


def test_group_order_survives_lexical_sort_of_serialized_roles(tmp_path, selection):
    groups = [dict(ONE[0], seed_offset=i) for i in range(12)]
    invocation = selection.prepare(tmp_path, "design_clean.pdb", plan=groups)
    selection.write_fasta(invocation, NATIVE, [DRAWS[:1]] * len(groups))
    stored = dataclasses.replace(invocation, expected=dict(sorted(invocation.expected.items())))
    result = ligandmpnn.collect(stored, "m")
    assert result.state == "complete", result.metadata
    assert [draw.seed for draw in sequence_view(result).draws] == list(range(111, 123))

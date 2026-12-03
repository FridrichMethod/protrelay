import tracemalloc
from pathlib import Path

import pytest

from protrelay.tools.sequence.ligandmpnn._fasta import (
    FastaError,
    native_seed,
    plan_entry,
    read_fasta,
    read_groups,
)

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "handoff" / "fasta"
PLAN = [
    {"count": 2, "batches": 1, "temperature": 0.1, "seed_offset": 0},
    {"count": 3, "batches": 1, "temperature": 0.5, "seed_offset": 1},
]
COMMON = {"chain_order": ["P", "Q"], "designed_chains": ["P"]}


def header(draw=None, seed=111):
    ident = "" if draw is None else f" id={draw},"
    return f">design,{ident} T=0.1, seed={seed}, x=1\n"


def write(tmp_path, *records, name="x.fa"):
    path = tmp_path / name
    path.write_text("".join(records))
    return path


def test_groups_separate_designed_and_fixed_chains_by_draw_id():
    groups = read_groups(
        [FIXTURES / "group0.fa", FIXTURES / "group1.fa"],
        PLAN,
        seed=111,
        native_sequences={"P": "AGS", "Q": "VL"},
        **COMMON,
    )
    assert [g.group for g in groups] == [0, 1]
    assert [d.draw_id for d in groups[0].draws] == [1, 2]
    assert [d.draw_id for d in groups[1].draws] == [1, 2, 3]
    assert groups[0].native == (("P", "AGS"), ("Q", "VL"))
    first = groups[0].draws[0]
    assert first.designed == (("P", "AAT"),) and first.fixed == (("Q", "VL"),)
    assert first.sequences == {"P": "AAT", "Q": "VL"} and first.seed == 111
    assert groups[1].draws[2].designed == (("P", "AGD"),) and groups[1].draws[2].seed == 112
    assert groups[1].draws[0].group == 1


def test_one_shot_chain_arguments_serve_every_group():
    """Each group reads the chain order and designed chains: an iterator is not used up by one."""
    kwargs = {"seed": 111, "native_sequences": {"P": "AGS", "Q": "VL"}}
    paths = [FIXTURES / "group0.fa", FIXTURES / "group1.fa"]
    listed = read_groups(paths, PLAN, **COMMON, **kwargs)
    once = read_groups(
        paths, PLAN, chain_order=iter(["P", "Q"]), designed_chains=(c for c in "P"), **kwargs
    )
    assert once == listed


def test_expected_draws_are_batch_size_times_batches(tmp_path):
    plan = [{"count": 2, "batches": 3, "temperature": 0.1, "seed_offset": 0}]
    records = [header() + "AG:VL\n"] + [header(i) + "SG:VL\n" for i in range(1, 7)]
    complete = write(tmp_path, *records, name="complete.fa")
    (group,) = read_groups([complete], plan, seed=111, **COMMON)
    assert [d.draw_id for d in group.draws] == [1, 2, 3, 4, 5, 6]
    short = write(tmp_path, *records[:-1], name="short.fa")
    with pytest.raises(FastaError, match="draw ids differ from 1..6"):
        read_groups([short], plan, seed=111, **COMMON)
    surplus = write(tmp_path, *records, header(7) + "SG:VL\n", name="surplus.fa")
    with pytest.raises(FastaError, match="draw ids differ from 1..6"):
        read_groups([surplus], plan, seed=111, **COMMON)


@pytest.mark.parametrize("count", [10**7, 2 * 10**9])
def test_an_absurd_draw_count_is_compared_without_building_the_range(tmp_path, count):
    path = write(tmp_path, header() + "AG:VL\n", header(1) + "SG:VL\n", header(2) + "SG:VL\n")
    tracemalloc.start()
    try:
        with pytest.raises(FastaError) as error:
            read_fasta(path, expected_draws=count, seed=111, **COMMON)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 1 << 20
    message = str(error.value)
    assert f"1..{count}" in message and len(message) < 400
    assert f"missing [3, 4, 5, 6, 7, 8, 9, 10, 11, 12] and {count - 12} more" in message


def test_the_draw_id_check_lists_a_bounded_number_of_ids(tmp_path):
    ids = (*range(1, 4), *range(100, 130))
    path = write(tmp_path, header() + "AG:VL\n", *(header(i) + "SG:VL\n" for i in ids))
    with pytest.raises(FastaError) as error:
        read_fasta(path, expected_draws=5, seed=111, **COMMON)
    message = str(error.value)
    assert "missing [4, 5], unexpected [100, 101, 102, 103, 104, 105, 106, 107, 108, 109]" in (
        message
    )
    assert "and 20 more" in message
    ok = write(tmp_path, header() + "AG:VL\n", *(header(i) + "SG:VL\n" for i in (3, 1, 2)))
    assert [d.draw_id for d in read_fasta(ok, expected_draws=3, seed=111, **COMMON).draws] == [
        3,
        1,
        2,
    ]
    shifted = write(tmp_path, header() + "AG:VL\n", *(header(i) + "SG:VL\n" for i in (2, 3)))
    assert len(read_fasta(shifted, expected_draws=2, first_id=2, seed=111, **COMMON).draws) == 2


def test_wrong_chain_order_is_caught_by_the_input_sequences():
    with pytest.raises(FastaError, match="native chain Q differs"):
        read_fasta(
            FIXTURES / "group0.fa",
            chain_order=["Q", "P"],
            designed_chains=["Q"],
            native_sequences={"P": "AGS", "Q": "VL"},
        )


def test_identical_chains_remain_separate_entries(tmp_path):
    path = write(tmp_path, header() + "AG:AG\n", header(1) + "SG:AG\n", header(2) + "GG:AG\n")
    result = read_fasta(path, chain_order=["A", "B"], designed_chains=["A"], expected_draws=2)
    assert result.draws[1].chains == (("A", "GG"), ("B", "AG"))
    assert result.native == (("A", "AG"), ("B", "AG"))


def test_all_chains_can_be_designed(tmp_path):
    path = write(tmp_path, header() + "AG:AG\n", header(1) + "SG:TT\n")
    result = read_fasta(path, chain_order=["A", "B"], designed_chains=["A", "B"])
    assert result.draws[0].fixed == () and result.draws[0].designed == (("A", "SG"), ("B", "TT"))


@pytest.mark.parametrize(
    ("records", "message"),
    [
        (
            (header() + "AG:AG\n", header(1) + "SG:AG\n", header(1) + "SG:AG\n"),
            "duplicate draw id 1",
        ),
        ((header() + "AG:AG\n", header(1) + "SG:AG\n"), "missing \\[2\\]"),
        (
            (header() + "AG:AG\n", header(1) + "SG:AG\n", header(3) + "SG:AG\n"),
            "unexpected \\[3\\]",
        ),
        ((header() + "AG:AG\n", header(1) + "SG\n", header(2) + "SG:AG\n"), "1 chain\\(s\\) but 2"),
        ((header() + "AG:AG:AG\n", header(1) + "SG:AG\n"), "3 chain\\(s\\) but 2"),
        ((header() + "AG:AG\n", header(1) + "SG:TT\n", header(2) + "SG:AG\n"), "fixed chain B"),
        ((header() + "AG:AG\n", header(1) + "SGG:AG\n", header(2) + "SG:AG\n"), "length differs"),
        ((header() + "AG::AG\n", header(1) + "SG:AG\n"), "invalid sequence"),
        ((header(1) + "SG:AG\n", header(2) + "SG:AG\n"), "native record is missing"),
        ((header() + "AG:AG\n", ">design, T=0.1\nSG:AG\n", header(2) + "SG:AG\n"), "no id"),
        ((header() + "AG:AG\n", header(1, seed=9) + "SG:AG\n", header(2) + "SG:AG\n"), "seed 9"),
        ((header() + "AG:AG\n",), "missing \\[1, 2\\]"),
        ((), "no FASTA records"),
    ],
)
def test_incomplete_or_inconsistent_outputs_are_errors(tmp_path, records, message):
    path = write(tmp_path, *records)
    with pytest.raises(FastaError, match=message):
        read_fasta(
            path,
            chain_order=["A", "B"],
            designed_chains=["A"],
            expected_draws=2,
            seed=111,
        )


def test_native_sequence_and_group_count_mismatches_are_errors(tmp_path):
    with pytest.raises(FastaError, match="differs from the input structure"):
        read_fasta(FIXTURES / "group0.fa", native_sequences={"P": "AGT", "Q": "VL"}, **COMMON)
    with pytest.raises(FastaError, match="1 FASTA file"):
        read_groups([FIXTURES / "group0.fa"], PLAN, seed=111, **COMMON)
    with pytest.raises(FastaError, match="designed chains"):
        read_fasta(FIXTURES / "group0.fa", chain_order=["P", "Q"], designed_chains=["Z"])
    with pytest.raises(FastaError, match="seed 111 differs from native seed 110"):
        read_groups([FIXTURES / "group0.fa", FIXTURES / "group1.fa"], PLAN, seed=110, **COMMON)


def test_zero_indexed_draw_ids(tmp_path):
    path = write(tmp_path, header() + "AG:AG\n", header(0) + "SG:AG\n", header(1) + "GG:AG\n")
    result = read_fasta(
        path, chain_order=["A", "B"], designed_chains=["A"], expected_draws=2, first_id=0
    )
    assert [d.draw_id for d in result.draws] == [0, 1]
    with pytest.raises(FastaError, match="missing \\[2\\]"):
        read_fasta(path, chain_order=["A", "B"], designed_chains=["A"], expected_draws=2)


def test_a_file_with_only_the_native_record_has_no_draws_when_the_count_is_open(tmp_path):
    with pytest.raises(FastaError, match="no draw records"):
        read_fasta(
            write(tmp_path, header() + "AG:AG\n"), chain_order=["A", "B"], designed_chains=["A"]
        )


def test_native_seed_is_the_base_plus_the_offset_inside_one_to_two_to_the_31_minus_1():
    assert native_seed(111, 0) == 111 and native_seed(51, -1) == 50 and native_seed(5, -4) == 1
    assert native_seed(2**31 - 1, 0) == 2**31 - 1
    for base, offset in ((0, 1), (-1, 3), (2**31, 0), (1, -1), (5, -5), (2**31 - 1, 1)):
        with pytest.raises(ValueError, match="31-bit|native seed of a draw group"):
            native_seed(base, offset)
    for base, offset in ((True, 0), (1.0, 0), (5, True), (5, 1.0), (5, None), ("5", 0)):
        with pytest.raises(ValueError, match="must be an integer"):
            native_seed(base, offset)


@pytest.mark.parametrize(
    "entry",
    [
        {"count": 1, "temperature": 0.1, "seed_offset": 0},
        {"count": 2, "batches": 3, "temperature": 1, "seed_offset": -4},
    ],
)
def test_a_plan_entry_takes_an_offset_of_either_sign(entry):
    checked = plan_entry(entry)
    assert checked["batches"] == entry.get("batches", 1) and checked["seed_offset"] <= 0


@pytest.mark.parametrize(
    "entry",
    [None, "plan", {}, {"count": 1}, {"count": 0, "temperature": 0.1, "seed_offset": 0}]
    + [{"count": 1, "temperature": t, "seed_offset": 0} for t in (0, -1.0, True, "0.1", None)]
    + [{"count": 1, "temperature": float("inf"), "seed_offset": 0}]
    + [{"count": 1, "temperature": 0.1, "seed_offset": o} for o in (None, 0.0, True, "0")],
)
def test_a_plan_entry_that_is_not_a_native_schedule_names_the_draw_plan_entry(entry):
    with pytest.raises(ValueError, match="draw plan entry"):
        plan_entry(entry)


def test_a_header_states_its_temperature_and_a_declared_one_must_agree(tmp_path):
    texts = [header() + "AG:VL\n", header(1) + "SG:VL\n"]
    path = write(tmp_path, *texts)
    group = read_fasta(path, temperature=0.1, seed=111, **COMMON)
    assert group.temperature == 0.1 and group.draws[0].temperature == 0.1
    plain = write(
        tmp_path, ">design, seed=111\nAG:VL\n", ">design, id=1, seed=111\nSG:VL\n", name="n.fa"
    )
    bare = read_fasta(plain, temperature=0.1, seed=111, **COMMON)
    assert bare.temperature is None and bare.draws[0].temperature is None
    for declared in (0.2, 0.1000001):
        with pytest.raises(FastaError, match="header temperature 0.1 differs from the declared"):
            read_fasta(path, temperature=declared, seed=111, **COMMON)
    odd = write(
        tmp_path,
        header().replace("T=0.1", "T=warm") + "AG:VL\n",
        header(1) + "SG:VL\n",
        name="o.fa",
    )
    with pytest.raises(FastaError, match="not a finite positive number"):
        read_fasta(odd, **COMMON)

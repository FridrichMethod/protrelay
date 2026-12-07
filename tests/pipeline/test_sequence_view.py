"""Read-time view of LigandMPNN FASTA artifacts by group, native draw ID and chain.

The calls are real `ligandmpnn.prepare` and `collect` on CPU; the native FASTA files are the
hand-written fixtures of `tests/fixtures/handoff`. Fixture evidence only: no native tool ran.
"""

import dataclasses
from pathlib import Path

import pytest

from protrelay.contracts import Artifact
from protrelay.contracts.sequences import DrawView, SequenceView
from protrelay.pipeline import declared_roles
from protrelay.pipeline.sequences import sequence_view
from protrelay.tools.sequence import ligandmpnn

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "handoff"
PLAN = [
    {"count": 2, "temperature": 0.1, "seed_offset": 0},
    {"count": 3, "temperature": 0.5, "seed_offset": 1},
]
FASTA = (FIXTURES / "fasta" / "group0.fa", FIXTURES / "fasta" / "group1.fa")


def header(draw=None, seed=111):
    ident = "" if draw is None else f" id={draw},"
    return f">design,{ident} T=0.1, seed={seed}, x=1\n"


def prepare(tmp_path, backbone="label_auth.cif", plan=PLAN, **extra):
    return ligandmpnn.prepare(
        {
            "backbone": str(FIXTURES / backbone),
            "seed": 111,
            "chains_to_design": ["P"],
            "draw_plan": plan,
            "runtime": {
                "source_dir": str(tmp_path / "source"),
                "assets": {"checkpoint": {"path": "w"}},
            },
            **extra,
        },
        tmp_path / "lm",
    )


def collected(tmp_path, texts=None, **kwargs):
    """A collected LigandMPNN result whose FASTA files hold `texts` (default: the fixtures)."""
    invocation = prepare(tmp_path, **kwargs)
    texts = texts or [path.read_text() for path in FASTA]
    for name, text in zip(invocation.expected.values(), texts, strict=True):
        Path(name).parent.mkdir(parents=True, exist_ok=True)
        Path(name).write_text(text)
    result = ligandmpnn.collect(invocation, "m")
    assert result.state == "complete", result.metadata
    return invocation, result


def altered(result, tmp_path, **texts):
    """The result with some FASTA files replaced by other text and re-hashed.

    The metadata stays as collect wrote it, so these results model files that changed after
    collection and were re-registered, or results assembled elsewhere.
    """
    artifacts = []
    for artifact in result.artifacts:
        if artifact.role in texts:
            path = tmp_path / "altered" / f"{artifact.role}.fa"
            path.parent.mkdir(exist_ok=True)
            path.write_text(texts[artifact.role])
            artifact = Artifact.from_path(artifact.role, path)
        artifacts.append(artifact)
    return dataclasses.replace(result, artifacts=tuple(artifacts))


def test_view_lists_groups_draws_and_chains_as_the_fasta_files_read(tmp_path):
    _, result = collected(tmp_path)
    view = sequence_view(result)
    assert isinstance(view, SequenceView)
    assert view.chain_order == ("P", "Q")
    assert view.designed_chains == ("P",) and view.fixed_chains == ("Q",)
    assert view.seed == 111 and view.tool == "ligandmpnn" and view.member_id == "m"
    assert [g.group for g in view.groups] == [0, 1]
    assert [g.role for g in view.groups] == ["sequences_0", "sequences_1"]
    assert [g.expected_draws for g in view.groups] == [2, 3]
    assert [[d.draw_id for d in g.draws] for g in view.groups] == [[1, 2], [1, 2, 3]]
    assert [d.index for d in view.draws] == [0, 1, 2, 3, 4]
    assert [g.sha256 for g in view.groups] == [
        a.sha256 for a in result.artifacts if a.role.startswith("sequences_")
    ]
    assert view.groups[0].native == (("P", "AGS"), ("Q", "VL"))
    first = view.draw(0, 1)
    assert first.sequences == {"P": "AAT", "Q": "VL"}
    assert first.designed == (("P", "AAT"),) and first.fixed == (("Q", "VL"),)
    assert (first.seed, first.temperature, first.group) == (111, 0.1, 0)
    last = view.draw(1, 3)
    assert last.sequences == {"P": "AGD", "Q": "VL"} and last.index == 4
    assert (last.seed, last.temperature) == (112, 0.5)
    assert "draws" not in result.metadata
    assert [view.source_chain(c) for c in view.chain_order] == ["P", "Q"]


def test_the_native_draw_id_is_the_key_and_a_missing_one_is_refused(tmp_path):
    _, result = collected(tmp_path)
    view = sequence_view(result)
    assert view.draw(1, 1).sequences["P"] == "SGK"
    for group, draw_id in ((0, 3), (2, 1), (1, 0)):
        with pytest.raises(ValueError, match="no draw"):
            view.draw(group, draw_id)


def test_the_view_is_immutable_and_does_not_read_the_files_again(tmp_path):
    invocation, result = collected(tmp_path)
    view = sequence_view(result)
    draw = view.draw(0, 2)
    with pytest.raises(dataclasses.FrozenInstanceError):
        view.seed = 1
    with pytest.raises(dataclasses.FrozenInstanceError):
        draw.draw_id = 7
    assert isinstance(view.groups, tuple) and isinstance(draw.chains, tuple)
    draw.sequences["P"] = "WWW"  # a copy: the view does not change
    assert draw.sequences["P"] == "GGS"
    for name in invocation.expected.values():
        Path(name).write_text("changed")
    assert view.draw(0, 2).sequences["P"] == "GGS"
    assert isinstance(draw, DrawView)


def test_the_view_stores_nothing_into_the_result_or_its_files(tmp_path):
    invocation, result = collected(tmp_path)
    before = (result, {p: Path(p).read_bytes() for p in invocation.expected.values()})
    files = sorted(p.name for p in tmp_path.rglob("*"))
    sequence_view(result)
    assert (result, {p: Path(p).read_bytes() for p in invocation.expected.values()}) == before
    assert sorted(p.name for p in tmp_path.rglob("*")) == files


def test_converted_chains_keep_their_author_names(tmp_path):
    chain_map = {"AA": "B", "BB": "C"}
    native = header() + "VL:AGS:KD\n"
    drawn = [header(i) + f"VL:{seq}:KD\n" for i, seq in ((1, "GGG"), (2, "AAA"))]
    invocation = prepare(
        tmp_path,
        "multichar_chains.cif",
        plan=PLAN[:1],
        chains_to_design=["AA"],
        structure={"chain_map": chain_map},
    )
    Path(invocation.expected["sequences"]).parent.mkdir(parents=True)
    Path(invocation.expected["sequences"]).write_text(native + "".join(drawn))
    result = ligandmpnn.collect(invocation, "m")
    view = sequence_view(result)
    assert view.chain_order == ("A", "B", "C")
    assert view.designed_chains == ("B",) and view.fixed_chains == ("A", "C")
    assert [view.source_chain(c) for c in view.chain_order] == ["A", "AA", "BB"]
    assert [g.role for g in view.groups] == ["sequences"]
    draw = view.draw(0, 2)
    assert draw.designed == (("B", "AAA"),) and draw.fixed == (("A", "VL"), ("C", "KD"))
    with pytest.raises(ValueError, match="source chain"):
        view.source_chain("Z")


def test_a_pdb_call_carries_its_own_layout_and_refuses_contradictions(tmp_path):
    invocation = prepare(
        tmp_path, "design_clean.pdb", plan=PLAN[:1], chains_to_design=["A"], seed=111
    )
    text = header() + "AGS:AGS\n" + header(1) + "GGS:AGS\n" + header(2) + "SGS:AGS\n"
    Path(invocation.expected["sequences"]).parent.mkdir(parents=True)
    Path(invocation.expected["sequences"]).write_text(text)
    result = ligandmpnn.collect(invocation, "m")
    with pytest.raises(ValueError, match="chain_order"):
        sequence_view(result, chain_order=["B", "A"])
    with pytest.raises(ValueError, match="designed_chains"):
        sequence_view(result, designed_chains=["B"])
    assert sequence_view(result).chain_order == ("A", "B")
    view = sequence_view(result, chain_order=["A", "B"], designed_chains=["A"])
    assert view.record_sha256 is None
    assert view.draw(0, 2).sequences == {"A": "SGS", "B": "AGS"}
    assert [view.source_chain(c) for c in view.chain_order] == ["A", "B"]


def test_a_stated_chain_order_may_not_contradict_the_record(tmp_path):
    _, result = collected(tmp_path)
    with pytest.raises(ValueError, match="differs from the prepared layout"):
        sequence_view(result, chain_order=["Q", "P"])
    with pytest.raises(ValueError, match="differs from the prepared layout"):
        sequence_view(result, designed_chains=["Q"])
    assert sequence_view(result, chain_order=["P", "Q"], designed_chains=["P"]).chain_order == (
        "P",
        "Q",
    )


def test_a_one_shot_chain_order_or_designed_chains_is_read_once(tmp_path):
    """An iterator or generator is compared and named as stated, not as the comparison left it."""
    _, result = collected(tmp_path)
    with pytest.raises(ValueError, match=r"chain_order \['Q', 'P'\] differs.*\['P', 'Q'\]"):
        sequence_view(result, chain_order=(c for c in ["Q", "P"]))
    with pytest.raises(ValueError, match=r"designed_chains \['Q'\] differs.*\['P'\]"):
        sequence_view(result, designed_chains=iter(["Q"]))
    one_shot = sequence_view(result, chain_order=iter(["P", "Q"]), designed_chains=iter(["P"]))
    assert one_shot == sequence_view(result, chain_order=["P", "Q"], designed_chains=["P"])
    # a PDB call states both, and reads each once as well
    plain = tmp_path / "plain"
    plain.mkdir()
    invocation, pdb_result = collected(
        plain,
        backbone="design_clean.pdb",
        chains_to_design=["A"],
        texts=[path.read_text().replace(":VL", ":AGS") for path in FASTA],
    )
    del invocation
    stated = sequence_view(pdb_result, chain_order=["A", "B"], designed_chains=["A"])
    assert stated == sequence_view(
        pdb_result, chain_order=iter(["A", "B"]), designed_chains=(c for c in "A")
    )


def test_the_base_seed_may_be_stated_and_must_match(tmp_path):
    _, result = collected(tmp_path)
    assert sequence_view(result, seed=111).seed == 111
    with pytest.raises(ValueError, match="seed"):
        sequence_view(result, seed=5)


# -- errors ----------------------------------------------------------------------------------


def first_group():
    return FASTA[0].read_text()


def test_a_changed_fasta_file_is_refused_by_its_digest(tmp_path):
    invocation, result = collected(tmp_path)
    Path(invocation.expected["sequences_1"]).write_text(FASTA[1].read_text().replace("SGK", "SGM"))
    with pytest.raises(ValueError, match="Content changed for sequences_1"):
        sequence_view(result)


def test_a_duplicate_draw_id_is_refused(tmp_path):
    _, result = collected(tmp_path)
    text = header() + "AGS:VL\n" + header(1) + "AAT:VL\n" + header(1) + "GGS:VL\n"
    with pytest.raises(ValueError, match="duplicate draw id 1"):
        sequence_view(altered(result, tmp_path, sequences_0=text))


def test_a_missing_draw_is_refused(tmp_path):
    _, result = collected(tmp_path)
    text = header() + "AGS:VL\n" + header(1) + "AAT:VL\n"
    with pytest.raises(ValueError, match="draw ids differ from 1..2"):
        sequence_view(altered(result, tmp_path, sequences_0=text))
    skipped = header() + "AGS:VL\n" + header(1) + "AAT:VL\n" + header(3) + "GGS:VL\n"
    with pytest.raises(ValueError, match="draw ids differ from 1..2"):
        sequence_view(altered(result, tmp_path, sequences_0=skipped))


def test_a_surplus_draw_is_refused(tmp_path):
    _, result = collected(tmp_path)
    text = first_group() + header(3) + "GGA:VL\n"
    with pytest.raises(ValueError, match="draw ids differ from 1..2"):
        sequence_view(altered(result, tmp_path, sequences_0=text))


def test_the_draw_plan_decides_how_many_fasta_files_a_result_holds(tmp_path):
    _, result = collected(tmp_path)
    one = dataclasses.replace(
        result, artifacts=tuple(a for a in result.artifacts if a.role != "sequences_1")
    )
    with pytest.raises(ValueError, match="draw plan has 2 groups"):
        sequence_view(one)
    zero = next(a for a in result.artifacts if a.role == "sequences_0")
    third = dataclasses.replace(zero, role="sequences_2")
    extra = dataclasses.replace(result, artifacts=(*result.artifacts, third))
    with pytest.raises(ValueError, match="draw plan has 2 groups"):
        sequence_view(extra)
    plain = dataclasses.replace(zero, role="sequences")
    renamed = dataclasses.replace(result, artifacts=(plain, *result.artifacts[1:]))
    with pytest.raises(ValueError, match="draw plan has 2 groups"):
        sequence_view(renamed)


def test_a_wrong_chain_count_is_refused(tmp_path):
    _, result = collected(tmp_path)
    three = header() + "AGS:VL:KD\n" + header(1) + "AAT:VL:KD\n" + header(2) + "GGS:VL:KD\n"
    with pytest.raises(ValueError, match="3 chain\\(s\\) but 2 were expected"):
        sequence_view(altered(result, tmp_path, sequences_0=three))
    one = header() + "AGS\n" + header(1) + "AAT\n" + header(2) + "GGS\n"
    with pytest.raises(ValueError, match="1 chain\\(s\\) but 2 were expected"):
        sequence_view(altered(result, tmp_path, sequences_0=one))


def test_a_changed_fixed_chain_is_refused(tmp_path):
    _, result = collected(tmp_path)
    text = first_group().replace("GGS:VL", "GGS:VI")
    with pytest.raises(ValueError, match="fixed chain Q differs"):
        sequence_view(altered(result, tmp_path, sequences_0=text))


def test_a_changed_length_of_a_designed_chain_is_refused(tmp_path):
    _, result = collected(tmp_path)
    text = first_group().replace("AAT:VL", "AATT:VL")
    with pytest.raises(ValueError, match="chain P length differs"):
        sequence_view(altered(result, tmp_path, sequences_0=text))


def test_the_native_record_must_be_the_structure_sequence(tmp_path):
    _, result = collected(tmp_path)
    swapped = first_group().replace("AGS:VL\n", "VL:AGS\n", 1)
    with pytest.raises(ValueError, match="native"):
        sequence_view(altered(result, tmp_path, sequences_0=swapped))


@pytest.mark.parametrize("letter", ["X", "B", "U"])
def test_an_unknown_residue_is_refused_and_named(tmp_path, letter):
    _, result = collected(tmp_path)
    text = first_group().replace("AAT:VL", f"A{letter}T:VL")
    with pytest.raises(ValueError, match=f"unknown residue {letter!r}.*chain P.*position 2"):
        sequence_view(altered(result, tmp_path, sequences_0=text))


def test_a_changed_fixed_chain_is_refused_before_its_residues_are_read(tmp_path):
    _, result = collected(tmp_path)
    text = first_group().replace("GGS:VL", "GGS:VX")
    with pytest.raises(ValueError, match="fixed chain Q differs from the native record"):
        sequence_view(altered(result, tmp_path, sequences_0=text))


def test_an_unknown_residue_of_a_fixed_native_chain_is_refused_at_collect(tmp_path):
    pdb = tmp_path / "fixed.pdb"
    source = (FIXTURES / "design_clean.pdb").read_text()
    pdb.write_text(source.replace("GLY B", "MSE B"))
    invocation = prepare(tmp_path, pdb, plan=PLAN[:1], chains_to_design=["A"])
    text = header() + "AGS:AXS\n" + header(1) + "GGS:AXS\n" + header(2) + "SGS:AXS\n"
    Path(invocation.expected["sequences"]).parent.mkdir(parents=True)
    Path(invocation.expected["sequences"]).write_text(text)
    result = ligandmpnn.collect(invocation, "m")
    assert (
        result.state == "failed"
        and "unknown residue 'X' in chain B at position 2" in result.metadata["reason"]
    )


def test_groups_must_share_one_base_seed(tmp_path):
    _, result = collected(tmp_path)
    shifted = FASTA[1].read_text().replace("seed=112", "seed=130")
    with pytest.raises(ValueError, match="seed"):
        sequence_view(altered(result, tmp_path, sequences_1=shifted))


def test_a_reregistered_valid_fasta_is_the_only_source_of_draw_sequences(tmp_path):
    _, result = collected(tmp_path)
    text = first_group().replace("AAT:VL", "AAA:VL")
    assert (
        sequence_view(altered(result, tmp_path, sequences_0=text)).draw(0, 1).sequences["P"]
        == "AAA"
    )


def test_only_a_complete_ligandmpnn_result_has_a_view(tmp_path):
    _, result = collected(tmp_path)
    for tool in ("rfd4", "esmfold2-fast"):
        with pytest.raises(ValueError, match=f"{tool} produces no designed sequences"):
            sequence_view(dataclasses.replace(result, tool=tool))
    with pytest.raises(ValueError, match="Unknown tool"):
        sequence_view(dataclasses.replace(result, tool="other"))
    with pytest.raises(ValueError, match="complete"):
        sequence_view(dataclasses.replace(result, state="failed"))
    with pytest.raises(ValueError, match="groups"):
        sequence_view(dataclasses.replace(result, metadata={}))


def test_the_record_must_describe_the_pdb_that_ligandmpnn_read(tmp_path):
    _, result = collected(tmp_path)
    metadata = dict(result.metadata, backbone_sha256="0" * 64)
    with pytest.raises(ValueError, match="backbone"):
        sequence_view(dataclasses.replace(result, metadata=metadata))


def test_a_converted_result_without_its_record_artifact_is_refused(tmp_path):
    chain_map = {"AA": "B", "BB": "C"}
    invocation = prepare(
        tmp_path,
        "multichar_chains.cif",
        plan=PLAN[:1],
        chains_to_design=["AA"],
        structure={"chain_map": chain_map},
    )
    Path(invocation.expected["sequences"]).parent.mkdir(parents=True)
    Path(invocation.expected["sequences"]).write_text(
        header() + "VL:AGS:KD\n" + header(1) + "VL:GGG:KD\n" + header(2) + "VL:AAA:KD\n"
    )
    result = ligandmpnn.collect(invocation, "m")
    assert "structure_conversion" in result.metadata
    stripped = dataclasses.replace(
        result,
        artifacts=tuple(a for a in result.artifacts if a.role != "structure_conversion"),
    )
    # Reading it as a PDB call would report the chains B and C as author chains B and C.
    with pytest.raises(ValueError, match="carries no structure_conversion record"):
        sequence_view(stripped)
    with pytest.raises(ValueError, match="carries no structure_conversion record"):
        sequence_view(stripped, chain_order=["A", "B", "C"], designed_chains=["B"])
    # The refusal says which role is missing and how a return checkpoint requests it.
    with pytest.raises(ValueError) as error:
        sequence_view(stripped)
    message = str(error.value)
    assert "'structure_conversion'" in message and "return_checkpoint" in message
    assert 'declared_roles("ligandmpnn", kind="document")' in message and "record=" in message
    assert declared_roles("ligandmpnn", kind="document") == ["structure_conversion"]
    # The record may be passed on instead of the artifact.
    record = ligandmpnn.read_conversion(result)
    view = sequence_view(stripped, record=record)
    assert [view.source_chain(c) for c in view.chain_order] == ["A", "AA", "BB"]
    assert view.record_sha256 == record.sha256


def test_the_record_must_be_the_one_the_result_names(tmp_path):
    _, result = collected(tmp_path)
    summary = dict(result.metadata["structure_conversion"], record_sha256="0" * 64)
    metadata = dict(result.metadata, structure_conversion=summary)
    with pytest.raises(ValueError, match="differs from the one the result names"):
        sequence_view(dataclasses.replace(result, metadata=metadata))


def with_plan(result, plan):
    return dataclasses.replace(result, metadata={**result.metadata, "groups": plan})


GOOD_ENTRY = {"count": 2, "batches": 1, "temperature": 0.1, "seed_offset": 0}


@pytest.mark.parametrize(
    "entry",
    [
        {**GOOD_ENTRY, "count": 0},
        {**GOOD_ENTRY, "count": -1},
        {**GOOD_ENTRY, "batches": 0},
        {**GOOD_ENTRY, "batches": -1},
        {**GOOD_ENTRY, "seed_offset": 1.0},
        {**GOOD_ENTRY, "seed_offset": True},
        {**GOOD_ENTRY, "temperature": 0},
        {**GOOD_ENTRY, "temperature": -0.1},
        {**GOOD_ENTRY, "temperature": float("nan")},
        {**GOOD_ENTRY, "temperature": True},
        {**GOOD_ENTRY, "temperature": "0.1"},
        {**GOOD_ENTRY, "count": True},
        {**GOOD_ENTRY, "count": 2.0},
        {**GOOD_ENTRY, "batches": "1"},
        {k: v for k, v in GOOD_ENTRY.items() if k != "count"},
        {k: v for k, v in GOOD_ENTRY.items() if k != "temperature"},
        {k: v for k, v in GOOD_ENTRY.items() if k != "seed_offset"},
        "not a mapping",
        None,
    ],
)
def test_a_draw_plan_entry_that_cannot_be_a_native_schedule_is_refused(tmp_path, entry):
    _, result = collected(tmp_path)
    with pytest.raises(ValueError, match="draw plan entry"):
        sequence_view(with_plan(result, [entry, PLAN[1]]))
    sequence_view(with_plan(result, [{**GOOD_ENTRY}, {**PLAN[1], "batches": 1}]))


@pytest.mark.parametrize("plan", [[], None, "plan", {"count": 1}])
def test_a_result_without_a_usable_draw_plan_is_refused(tmp_path, plan):
    _, result = collected(tmp_path)
    with pytest.raises(ValueError, match="carries no draw plan"):
        sequence_view(with_plan(result, plan))

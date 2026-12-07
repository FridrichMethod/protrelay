"""One A3M rule set serves every tool that takes an alignment."""

import subprocess
import sys
from importlib.resources import files

import pytest

from protrelay.tools import a3m
from protrelay.tools.a3m import (
    a3m_records,
    read_a3m,
    validate_a3m,
    validate_paired_a3ms,
    validate_paired_alignments,
)


def written(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text)
    return path


def test_the_public_names_are_the_five_readers_and_validators():
    assert sorted(a3m.__all__) == [
        "a3m_records",
        "read_a3m",
        "validate_a3m",
        "validate_paired_a3ms",
        "validate_paired_alignments",
    ]


def test_records_drop_trailing_whitespace_blank_lines_and_leading_hash_lines():
    text = "#2\t1 \r\n\r\n>query  \r\nAC \r\n\n>hit key=1\t\nA\n-b.\n"
    assert a3m_records(text) == [("query", "AC"), ("hit key=1", "A-b.")]
    assert a3m_records("") == []


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (">q\nAC\n#late\n>h\nAC\n", "# line after the first record"),
        (">q\nAC\n\x00>h\nAC\n", "query separator"),
        (">\nAC\n", "empty sequence identifier"),
        ("> \t\nAC\n", "empty sequence identifier"),
        ("AC\n>q\nAC\n", "malformed sequence data"),
        (">q\nA C\n", "malformed sequence data"),
        (">q\nAC*\n", "malformed sequence data"),
        (">q\n AC\n", "malformed sequence data"),
        (" >q\nAC\n", "malformed sequence data"),
    ],
)
def test_records_refuse_text_outside_the_rule_set(text, message):
    with pytest.raises(ValueError, match=message):
        a3m_records(text)


def test_an_empty_identifier_is_read_only_as_an_anonymous_record():
    assert a3m_records(">\nAC\n>\nA-\n", anonymous=True) == [("", "AC"), ("", "A-")]


def test_validation_returns_one_identifier_line_and_one_sequence_line_per_record():
    text = "#1\n>query\r\nA\nC\n>hit\nAb\n-..\n"
    assert validate_a3m(text, "AC") == ">query\nAC\n>hit\nAb-..\n"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "query does not exactly match"),
        (">x\nGG\n", "query does not exactly match"),
        (">x\nAa\n", "query does not exactly match"),
        (">x\nA.A\n", "query does not exactly match"),
        (">x\nAA\n>h\nA\n", "column count differs"),
        (">x\nAA\n>h\nAAA\n", "column count differs"),
        (">x\nAA\n>h\n", "column count differs"),
        (">\nAA\n", "empty sequence identifier"),
    ],
)
def test_validation_refuses_another_query_or_column_count(text, message):
    with pytest.raises(ValueError, match=message):
        validate_a3m(text, "AA")


def test_a_file_is_read_as_identifiers_and_rows_with_its_insertions(tmp_path):
    path = written(tmp_path, "a.a3m", "#1\n>query\nAC\n>hit key=4\nAb-.\n")
    assert read_a3m(path, "AC") == (["query", "hit key=4"], ["AC", "Ab-."])
    with pytest.raises(ValueError, match="query does not exactly match"):
        read_a3m(path, "AG")


def test_sequence_only_reading_admits_anonymous_records_and_drops_dots(tmp_path):
    path = written(tmp_path, "a.a3m", ">\nA.C\n>\nAb-.\n")
    assert read_a3m(path, "AC", sequence_only=True) == (["", ""], ["AC", "Ab-"])
    with pytest.raises(ValueError, match="empty sequence identifier"):
        read_a3m(path, "AC")


def test_a_hash_line_after_the_first_record_is_refused_in_a_file(tmp_path):
    path = written(tmp_path, "a.a3m", ">query\nAC\n#note\n>hit\nAC\n")
    for sequence_only in (False, True):
        with pytest.raises(ValueError, match="# line after the first record"):
            read_a3m(path, "AC", sequence_only=sequence_only)


def test_paired_texts_share_one_token_key_order():
    left = "#2\t1\n>query\nAA\n>l1 key=u7\nA-\n>l2 key=u9 \nAA\n"
    right = ">query key=-1\nGGG\n>r1 taxon key=u7\nG-G\n>r2 key=u9\nGGG\n"
    assert validate_paired_a3ms([left, right], ["AA", "GGG"]) == [
        ">query\nAA\n>l1 key=u7\nA-\n>l2 key=u9\nAA\n",
        ">query key=-1\nGGG\n>r1 taxon key=u7\nG-G\n>r2 key=u9\nGGG\n",
    ]


@pytest.mark.parametrize(
    ("right", "message"),
    [
        (">q\nG\n>r1 key=2\nG\n>r2 key=1\nG\n", "Mismatch in per-chain pair keys"),
        (">q\nG\n>r1 key=1\nG\n", "Mismatch in per-chain pair keys"),
        (">q\nG\n>r1 key=1\nG\n>r2\nG\n", "explicit pair keys"),
        (">q\nG\n>r1 key=1\nG\n>r2 monkey=2\nG\n", "explicit pair keys"),
        (">q\nC\n>r1 key=1\nG\n>r2 key=2\nG\n", "query does not exactly match"),
    ],
)
def test_paired_texts_refuse_other_keys_orders_and_queries(right, message):
    left = ">q\nA\n>l1 key=1\nA\n>l2 key=2\nA\n"
    with pytest.raises(ValueError, match=message):
        validate_paired_a3ms([left, right], ["A", "G"])


def test_paired_texts_refuse_a_repeated_key_and_a_single_alignment():
    repeated = ">q\nA\n>l1 key=1\nA\n>l2 key=1\nA\n"
    with pytest.raises(ValueError, match="Mismatch in per-chain pair keys"):
        validate_paired_a3ms([repeated, repeated], ["A", "A"])
    with pytest.raises(ValueError, match="at least two paired A3Ms"):
        validate_paired_a3ms([repeated], ["A"])


def test_paired_files_return_keyed_rows_with_the_query_first(tmp_path):
    left = written(tmp_path, "l.a3m", "#2\t1\n>query\nAA\n>l1 key=7\nA-\n>l2 x key=3 y\nAa.A\n")
    right = written(tmp_path, "r.A3M", ">query\nGGG\n>r1 key=7\nG-G\n>r2 key=3\nGGG\n")
    assert validate_paired_alignments({"L": left, "R": right}, {"L": "AA", "R": "GGG"}) == {
        "L": [(-1, "AA"), (7, "A-"), (3, "Aa.A")],
        "R": [(-1, "GGG"), (7, "G-G"), (3, "GGG")],
    }


@pytest.mark.parametrize(
    ("right", "message"),
    [
        (">q\nG\n>r1 key=2\nG\n>r2 key=1\nG\n", "keys and row order must agree"),
        (">q\nG\n>r1 key=1\nG\n", "keys and row order must agree"),
        (">q\nG\n>r1 key=1\nG\n>r2\nG\n", "exactly one key=N"),
        (">q\nG\n>r1 key=1\nG\n>r2 key=2 key=3\nG\n", "exactly one key=N"),
        (">q\nG\n>r1 key=1\nG\n>r2 key=u2\nG\n", "exactly one key=N"),
        (">q\nG\n>r1 key=1\nG\n>r2 key=0\nG\n", "unique positive integers"),
        (">q\nG\n>r1 key=1\nG\n>r2 key=-2\nG\n", "unique positive integers"),
        (">q\nG\n>r1 key=1\nG\n>r2 key=1\nG\n", "unique positive integers"),
        (">q\nG\n>r1 key=1\nG\n>r2 key=2\ng-\n", "missing chain as a homolog pair"),
        (">q\nG\n>r1 key=1\nG\n#late\n>r2 key=2\nG\n", "# line after the first record"),
        (">q\nC\n>r1 key=1\nG\n>r2 key=2\nG\n", "query does not exactly match"),
    ],
)
def test_paired_files_refuse_other_keys_orders_and_rows(tmp_path, right, message):
    sources = {
        "L": written(tmp_path, "l.a3m", ">q\nA\n>l1 key=1\nA\n>l2 key=2\nA\n"),
        "R": written(tmp_path, "r.a3m", right),
    }
    with pytest.raises(ValueError, match=message):
        validate_paired_alignments(sources, {"L": "A", "R": "G"})


def test_paired_files_need_two_named_a3m_sources(tmp_path):
    text = ">q\nA\n>h key=1\nA\n"
    left, right = written(tmp_path, "l.a3m", text), written(tmp_path, "r.a3m", text)
    with pytest.raises(ValueError, match="at least two explicitly identified proteins"):
        validate_paired_alignments({"L": left}, {"L": "A"})
    with pytest.raises(ValueError, match="at least two explicitly identified proteins"):
        validate_paired_alignments({"L": left, "R": right}, {"L": "A", "X": "A"})
    with pytest.raises(ValueError, match="must be an A3M artifact"):
        validate_paired_alignments(
            {"L": left, "R": written(tmp_path, "r.sto", text)}, {"L": "A", "R": "A"}
        )


def test_the_module_loads_by_path_without_the_root_package():
    code = (
        "import runpy, sys\n"
        "loaded = runpy.run_path(sys.argv[1])\n"
        "assert loaded['validate_a3m']('>q\\nAC\\n>h\\nA-\\n', 'AC') == '>q\\nAC\\n>h\\nA-\\n'\n"
        "assert not any(name.split('.')[0] == 'protrelay' for name in sys.modules)\n"
    )
    path = str(files("protrelay").joinpath("tools", "a3m.py"))
    subprocess.run([sys.executable, "-I", "-c", code, path], check=True)


def test_the_colabfold_adapter_carries_no_validator_of_its_own():
    from protrelay.tools.msa import colabfold

    assert not hasattr(colabfold, "validate_a3m")
    assert not hasattr(colabfold, "validate_paired_a3ms")

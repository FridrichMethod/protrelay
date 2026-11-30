from pathlib import Path

import pytest

from protrelay.analysis.diversity import (
    _tmalign_output,
    cluster_foldseek,
    single_linkage,
    tmalign,
)

ALIGNMENT = """TM-align (Version 20220412)
Length of Chain_1: 2 residues
Length of Chain_2: 4 residues
Aligned length= 2, RMSD= 0.6
TM-score= 0.40000 (if normalized by length of Chain_2)
TM-score= 0.80000 (if normalized by length of Chain_1)
"""


def _complex(path: Path):
    path.write_text(
        "".join(
            f"ATOM  {i:5}  CA  ALA {chain}{number:4}    {x:8.3f}{y:8.3f}{0.0:8.3f}  1.00 20.00           C\n"
            for i, (chain, number, x, y) in enumerate(
                (
                    ("U", 7, 1, 0),
                    ("U", 8, 2, 0),
                    ("V", 11, 0, 2),
                    ("V", 12, 2, 7),
                    ("V", 13, 3, 8),
                    ("V", 14, 2, 2),
                ),
                1,
            )
        )
        + "END\n"
    )


def test_two_normalizations_native_chain_export_and_order(tmp_path):
    source = tmp_path / "test.pdb"
    _complex(source)
    executable = tmp_path / "mock-TMalign"
    executable.write_text(
        "#!/bin/sh\n"
        'test "$(grep -c \'^ATOM\' "$1")" = 2 || exit 3\n'
        'test "$(grep -c \'^ATOM\' "$2")" = 4 || exit 4\n'
        "cat <<'END'\n" + ALIGNMENT + "END\n"
    )
    executable.chmod(0o755)
    row = tmalign(
        source, source, left_chain="U", right_chain="V", executable=executable
    )
    assert row["tm_scores"] == [0.8, 0.4]
    assert row["coverage"] == [1, 0.5]
    assert row["aligned_length"] == 2
    assert row["inputs"][0]["author_residues"] == ["7", "8"]
    assert row["software_version"] == "20220412"
    with pytest.raises(ValueError, match="lengths"):
        _tmalign_output(ALIGNMENT, [4, 2])


def test_complete_graph_uses_both_normalizations_and_single_linkage():
    passing = {"tm_scores": [0.7, 0.9], "coverage": [0.9, 0.8]}
    edges = {
        ("A", "B"): passing,
        ("B", "C"): passing,
        ("C", "A"): {"tm_scores": [0.75, 0.69], "coverage": [1, 1]},
        **{(x, "D"): {"tm_scores": [0.8, 0.8], "coverage": [1, 0.6]} for x in "ABC"},
    }
    assert single_linkage("DCBA", edges, minimum_tm=0.7, minimum_coverage=0.8) == {
        "D": "D",
        "C": "A",
        "B": "A",
        "A": "A",
    }
    del edges["B", "C"]
    with pytest.raises(ValueError, match="one comparison"):
        single_linkage("ABCD", edges, minimum_tm=0.7, minimum_coverage=0.8)


def test_foldseek_validates_member_coverage(tmp_path):
    source = tmp_path / "test.pdb"
    _complex(source)
    binary = tmp_path / "mock-foldseek"
    binary.write_text(
        "#!/bin/sh\n"
        'test "$1" = easy-cluster || exit 3\n'
        "printf 'chain000000000\\tchain000000000\\n' > \"${3}_cluster.tsv\"\n"
    )
    binary.chmod(0o755)
    with pytest.raises(ValueError, match="Incomplete"):
        cluster_foldseek(
            {"first": (source, "U"), "second": (source, "V")},
            executable=binary,
            minimum_tm=0.5,
            minimum_coverage=0.8,
        )

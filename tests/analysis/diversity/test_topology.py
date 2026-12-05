from pathlib import Path

import pytest

from protrelay.analysis.diversity import (
    _tmalign_output,
    _write_chain,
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


def test_a_missing_b_factor_stays_blank_in_the_exported_chain(tmp_path):
    tags = (
        "group_PDB id type_symbol label_atom_id label_alt_id label_comp_id label_asym_id "
        "label_entity_id label_seq_id pdbx_PDB_ins_code Cartn_x Cartn_y Cartn_z occupancy "
        "B_iso_or_equiv auth_seq_id auth_asym_id pdbx_PDB_model_num"
    ).split()
    atoms = [
        f"ATOM {i} C CA . ALA A 1 {i} ? {i}.0 0 0 1.00 {b} {i} A 1"
        for i, b in enumerate((".", "12.50"), 1)
    ]
    source = tmp_path / "design.cif"
    source.write_text(
        "\n".join(["data_x", "loop_", *(f"_atom_site.{t}" for t in tags), *atoms]) + "\n"
    )

    _write_chain(source, "A", tmp_path / "chain.pdb", ca_only=True)

    records = [x for x in (tmp_path / "chain.pdb").read_text().split("\n") if x.startswith("ATOM")]
    assert [line[60:66] for line in records] == [" " * 6, " 12.50"]

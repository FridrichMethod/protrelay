"""Foldseek clustering with its executable, parameters and selected inputs on record."""

import json

import pytest

from protrelay.analysis.diversity import cluster_foldseek, cluster_foldseek_report
from protrelay.contracts import file_digest, identity

ATOM = (
    "ATOM  {i:5}  CA  ALA {chain}{number:4}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00"
    + " " * 11
    + "C\n"
)
STRUCTURE = "".join(
    ATOM.format(i=i, chain=chain, number=number, x=x, y=y, z=0.0)
    for i, (chain, number, x, y) in enumerate(
        (("U", 7, 1, 0), ("U", 8, 2, 0), ("V", 11, 0, 2), ("V", 12, 2, 7)), 1
    )
)
SCRIPT = """#!/bin/sh
echo "$@" >> "{log}"
if test "$1" = version; then
  {version}
fi
test "$1" = easy-cluster || exit 3
for f in "$2"/*.pdb; do n=$(basename "$f" .pdb); printf '%s\\t%s\\n' "$n" "$n"; done \\
  > "${{3}}_cluster.tsv"
"""


@pytest.fixture
def setup(tmp_path):
    source = tmp_path / "test.pdb"
    source.write_text(STRUCTURE + "END\n")
    other = tmp_path / "other.pdb"
    other.write_text(STRUCTURE.replace("ALA", "GLY") + "END\n")
    log = tmp_path / "calls.log"

    def binary(version='echo "10-941cd33"; exit 0'):
        path = tmp_path / "mock-foldseek"
        path.write_text(SCRIPT.format(log=log, version=version))
        path.chmod(0o755)
        return path

    def calls():
        return log.read_text().splitlines() if log.exists() else []

    return source, other, binary, calls


KEYS = {"minimum_tm": 0.5, "minimum_coverage": 0.8}


def test_the_plain_call_keeps_its_return_type_and_runs_only_the_clustering(setup):
    source, _, binary, calls = setup
    inputs = {"first": (source, "U"), "second": (source, "V")}
    result = cluster_foldseek(inputs, executable=binary(), **KEYS)
    assert type(result) is dict
    assert result == {"first": "first", "second": "second"}
    assert [line.split()[0] for line in calls()] == ["easy-cluster"]


def test_the_report_holds_the_same_assignments_and_the_provenance(setup):
    source, other, binary, calls = setup
    path = binary()
    inputs = {"first": (source, "U"), "second": (other, "V")}
    report = cluster_foldseek_report(inputs, executable=path, threads=2, timeout=90, **KEYS)
    assert report["assignments"] == cluster_foldseek(inputs, executable=path, threads=2, **KEYS)
    assert report["evaluator"] == "foldseek-easy-cluster-v1"
    assert report["executed"] is True
    assert report["executable_sha256"] == file_digest(path)
    assert report["software_version"] == "10-941cd33"
    assert report["parameters"] == {
        "minimum_tm": 0.5,
        "minimum_coverage": 0.8,
        "alignment_type": 1,
        "coverage_mode": 0,
        "threads": 2,
        "timeout_s": 90,
    }
    assert report["inputs"] == [
        {
            "member": "first",
            "sha256": file_digest(source),
            "chain": "U",
            "author_residues": ["7", "8"],
        },
        {
            "member": "second",
            "sha256": file_digest(other),
            "chain": "V",
            "author_residues": ["11", "12"],
        },
    ]
    assert report["input_set_digest"] == identity(report["inputs"])
    assert [line.split()[0] for line in calls()][:2] == ["version", "easy-cluster"]
    json.dumps(report, allow_nan=False)


def test_the_selected_input_set_is_identified_independently_of_order_and_by_content(setup):
    source, other, binary, _ = setup
    path = binary()
    forward = {"first": (source, "U"), "second": (source, "V")}
    backward = dict(reversed(list(forward.items())))
    one = cluster_foldseek_report(forward, executable=path, **KEYS)
    two = cluster_foldseek_report(backward, executable=path, **KEYS)
    assert one["input_set_digest"] == two["input_set_digest"]
    for changed in (
        {"first": (other, "U"), "second": (source, "V")},
        {"first": (source, "V"), "second": (source, "U")},
        {"first": (source, "U"), "renamed": (source, "V")},
        {"first": (source, "U")},
    ):
        report = cluster_foldseek_report(changed, executable=path, **KEYS)
        assert report["input_set_digest"] != one["input_set_digest"], changed


def test_a_different_executable_or_threshold_changes_the_record(setup, tmp_path):
    source, _, binary, _ = setup
    inputs = {"first": (source, "U")}
    path = binary()
    base = cluster_foldseek_report(inputs, executable=path, **KEYS)
    changed = binary(version='echo "11-aaaaaaa"; exit 0')
    again = cluster_foldseek_report(inputs, executable=changed, **KEYS)
    assert again["executable_sha256"] != base["executable_sha256"]
    assert again["software_version"] == "11-aaaaaaa"
    looser = cluster_foldseek_report(
        inputs, executable=changed, minimum_tm=0.4, minimum_coverage=0.8
    )
    assert looser["parameters"]["minimum_tm"] == 0.4
    assert looser["assignments"] == again["assignments"]


def test_an_executable_that_does_not_report_a_version_leaves_it_unknown(setup):
    source, _, binary, _ = setup
    report = cluster_foldseek_report(
        {"first": (source, "U")}, executable=binary(version="exit 3"), **KEYS
    )
    assert report["software_version"] is None
    assert report["assignments"] == {"first": "first"}
    assert report["executable_sha256"] is not None


def test_no_inputs_run_nothing_and_name_no_executable(setup):
    _, _, _, calls = setup
    report = cluster_foldseek_report({}, executable="no-such-foldseek", **KEYS)
    assert report["assignments"] == {} and report["inputs"] == []
    assert report["executed"] is False
    assert report["executable_sha256"] is None and report["software_version"] is None
    assert report["input_set_digest"] == identity([])
    assert cluster_foldseek({}, executable="no-such-foldseek", **KEYS) == {}
    assert calls() == []


def test_validation_and_failures_are_those_of_the_plain_call(setup):
    source, _, binary, _ = setup
    inputs = {"first": (source, "U")}
    with pytest.raises(FileNotFoundError, match="Foldseek executable unavailable"):
        cluster_foldseek_report(inputs, executable="no-such-foldseek", **KEYS)
    for bad in (
        {"minimum_tm": 0.0, "minimum_coverage": 0.8},
        {"minimum_tm": 0.5, "minimum_coverage": 1.5},
    ):
        with pytest.raises(ValueError, match="thresholds"):
            cluster_foldseek_report(inputs, executable=binary(), **bad)
    for bad in ({"threads": 0}, {"threads": True}, {"timeout": 0}, {"timeout": float("inf")}):
        with pytest.raises(ValueError, match="threads or timeout"):
            cluster_foldseek_report(inputs, executable=binary(), **KEYS, **bad)
    with pytest.raises(ValueError, match="Missing selected protein chain"):
        cluster_foldseek_report({"first": (source, "Z")}, executable=binary(), **KEYS)


def test_the_native_options_are_the_recorded_parameters(setup):
    source, _, binary, calls = setup
    cluster_foldseek(
        {"first": (source, "U")},
        executable=binary(),
        minimum_tm=0.5,
        minimum_coverage=0.8,
        threads=3,
    )
    (line,) = [c for c in calls() if c.startswith("easy-cluster")]
    assert line.split()[4:] == [
        "--alignment-type",
        "1",
        "--tmscore-threshold",
        "0.5",
        "-c",
        "0.8",
        "--cov-mode",
        "0",
        "--threads",
        "3",
    ]

import json
from dataclasses import asdict

import pytest

from protrelay.contracts import Artifact, Component, Molecule, WireError
from protrelay.pipeline import (
    Observation,
    observation_summary,
    prediction_id,
    read_observation_summary,
    stage_inputs,
)


def test_identical_instances_and_missing_observation_survive_json_readback():
    system = Molecule(
        (
            Component("A", "protein", "FTDE", "enzyme"),
            Component("B", "protein", "FTDE", "enzyme"),
            Component("L", "ligand", "BAM", "cofactor"),
            Component("M", "ligand", "BAM", "cofactor"),
        )
    )
    rows = [Observation("site", ("A", "L"), 3.2), Observation("site", ("B", "M"), None)]
    result = json.loads(json.dumps(observation_summary(system, rows)))
    recovered = Molecule.from_dict(result["molecule"])
    assert [asdict(c) for c in recovered.components] == [asdict(c) for c in system.components]
    assert [r["instances"] for r in result["observations"]] == [["A", "L"], ["B", "M"]]
    assert [r["role"] for r in result["observations"]] == ["site", "site"]
    assert (result["observed"], result["total"]) == (1, 2)
    assert result["observations"][1]["value"] is None
    with pytest.raises(ValueError, match="known molecular instances"):
        observation_summary(system, [Observation("site", ("A", "Z"), 0.0)])


def test_effective_fold_inputs_roles_content_and_dtype(tmp_path):
    alignment = tmp_path / "sample.a3m"
    alignment.write_text(">a\nACD\n")
    apo = Molecule((Component("A", "protein", "ACD", "enzyme"),))
    bound = Molecule(apo.components + (Component("B", "ligand", "ATP", "cofactor"),))
    protocol = {"model": "fixture", "model_sha256": "0" * 64, "dtype": "bf16", "seed": 18}
    file = Artifact.from_path("msa:A", alignment)
    expected = prediction_id(apo, protocol, [file])
    assert stage_inputs([file], ["msa:A"]) == {"msa:A": alignment}
    with pytest.raises(ValueError, match="one msa:A"):
        stage_inputs([file, file], ["msa:A"])
    assert expected != prediction_id(bound, protocol, [file])
    assert expected != prediction_id(apo, {**protocol, "dtype": "fp32"}, [file])
    renamed = alignment.rename(tmp_path / "other.a3m")
    assert prediction_id(apo, protocol, [Artifact.from_path("msa:A", renamed)]) == expected
    alignment.write_text(">a\nACD\n>b\nAC-\n")
    with pytest.raises(ValueError, match="Content changed"):
        prediction_id(apo, protocol, [file])
    assert prediction_id(apo, protocol, [Artifact.from_path("msa:A", alignment)]) != expected


def test_prediction_id_does_not_depend_on_the_order_of_its_inputs(tmp_path):
    protocol = {"model": "fixture", "seed": 1}
    molecule = Molecule((Component("A", "protein", "ACD", "enzyme"),))
    files = []
    for name, role in (("one", "msa:A"), ("two", "template:A"), ("three", "msa:B")):
        path = tmp_path / f"{name}.a3m"
        path.write_text(f">{name}\nACD\n")
        files.append(Artifact.from_path(role, path))
    expected = prediction_id(molecule, protocol, files)
    for order in ([2, 0, 1], [1, 2, 0], [2, 1, 0]):
        assert prediction_id(molecule, protocol, [files[i] for i in order]) == expected
    assert prediction_id(molecule, protocol, iter(reversed(files))) == expected
    # The roles and digests are the identity: dropping or repeating an input changes it.
    assert prediction_id(molecule, protocol, files[:2]) != expected
    assert prediction_id(molecule, protocol, files + files[:1]) != expected


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_an_observation_summary_refuses_a_non_finite_value_on_write(value):
    system = Molecule((Component("A", "protein", "ACD", "enzyme"),))
    with pytest.raises(ValueError, match="Use None for missing observations"):
        observation_summary(system, [Observation("site", ("A",), value)])
    summary = observation_summary(system, [Observation("site", ("A",), 0.0)])
    assert json.dumps(summary, allow_nan=False)


def _system():
    return Molecule((Component("A", "protein", "ACD", "enzyme"),))


@pytest.mark.parametrize("tagged", [False, True], ids=["untagged", "tagged"])
@pytest.mark.parametrize("value", [True, False, "0.5", [1.0], {"v": 1}])
def test_an_observation_summary_refuses_a_value_the_reader_would_refuse(value, tagged):
    with pytest.raises(ValueError, match="finite number or None"):
        observation_summary(_system(), [Observation("site", ("A",), value)], tagged=tagged)


@pytest.mark.parametrize("tagged", [False, True], ids=["untagged", "tagged"])
def test_what_the_summary_writer_returns_the_reader_reads(tmp_path, tagged):
    values = [None, 0, 3, -1.5, 0.0, 1e308, 10**300, float("nan"), float("inf"), True, "x", [1]]
    written = 0
    for value in values:
        try:
            summary = observation_summary(
                _system(), [Observation("site", ("A",), value)], tagged=tagged
            )
        except ValueError:
            continue
        written += 1
        # In memory and through a file the reader takes exactly what the writer produced.
        assert read_observation_summary(summary) == summary
        path = tmp_path / f"summary-{written}.json"
        path.write_text(json.dumps(summary, allow_nan=False))
        assert read_observation_summary(path)["observed"] == (0 if value is None else 1)
    assert written == 7  # None, 0, 3, -1.5, 0.0, 1e308 and 10**300; the rest is refused


def test_the_reader_still_refuses_a_boolean_value_in_a_document_it_did_not_write(tmp_path):
    summary = observation_summary(_system(), [Observation("site", ("A",), 1.0)], tagged=True)
    summary["observations"][0]["value"] = True
    with pytest.raises(WireError, match=r"observations\[0\]\.value: expected number, found bool"):
        read_observation_summary(summary)

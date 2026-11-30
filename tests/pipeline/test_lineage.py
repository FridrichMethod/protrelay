import json
from dataclasses import asdict

import pytest

from protrelay.contracts import Artifact, Component, Molecule
from protrelay.pipeline import Observation, observation_summary, prediction_id, stage_inputs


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

import json
from dataclasses import asdict
from decimal import Decimal
from fractions import Fraction

import numpy as np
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


def _two():
    return Molecule(
        (
            Component("A", "protein", "ACD", "enzyme"),
            Component("B", "protein", "ACD", "enzyme"),
        )
    )


@pytest.mark.parametrize("tagged", [False, True], ids=["untagged", "tagged"])
@pytest.mark.parametrize("role", [5, True, 1.5, None, b"site", ("site",), ["site"]], ids=repr)
def test_an_observation_summary_refuses_a_role_the_reader_would_refuse(role, tagged):
    with pytest.raises(ValueError, match="role is a string, not"):
        observation_summary(_system(), [Observation(role, ("A",), 1.0)], tagged=tagged)
    with pytest.raises(ValueError, match="known molecular instances"):
        observation_summary(_system(), [Observation("", ("A",), 1.0)], tagged=tagged)


@pytest.mark.parametrize("tagged", [False, True], ids=["untagged", "tagged"])
def test_a_role_that_is_a_string_is_written_and_read(tagged):
    for role in ("site", "ipsae", "r\u00e9", np.str_("site")):
        summary = observation_summary(_system(), [Observation(role, ("A",), 1.0)], tagged=tagged)
        assert read_observation_summary(summary) == summary
        assert type(summary["observations"][0]["role"]) in (str, np.str_)
        assert json.loads(json.dumps(summary))["observations"][0]["role"] == role


@pytest.mark.parametrize("tagged", [False, True], ids=["untagged", "tagged"])
@pytest.mark.parametrize(
    "make",
    [
        lambda names: iter(names),
        lambda names: (n for n in names),
        lambda names: map(str, names),
        lambda names: list(names),
        lambda names: tuple(names),
    ],
    ids=["iterator", "generator", "map", "list", "tuple"],
)
def test_instances_given_as_a_one_shot_iterable_are_read_once(make, tagged):
    # The written instances are what the check counted: a generator is not emptied by the
    # membership test and written as an empty list.
    summary = observation_summary(
        _two(),
        [Observation("site", make(("A", "B")), 0.5), Observation("site", make(("B",)), None)],
        tagged=tagged,
    )
    assert [row["instances"] for row in summary["observations"]] == [["A", "B"], ["B"]]
    assert (summary["total"], summary["observed"]) == (2, 1)
    assert read_observation_summary(summary) == summary
    expected = observation_summary(
        _two(),
        [Observation("site", ("A", "B"), 0.5), Observation("site", ("B",), None)],
        tagged=tagged,
    )
    assert summary == expected


@pytest.mark.parametrize("make", [iter, lambda names: (n for n in names)], ids=["iterator", "gen"])
def test_a_one_shot_instances_iterable_that_names_nothing_known_is_refused_with_its_content(make):
    with pytest.raises(ValueError, match="known molecular instances"):
        observation_summary(_two(), [Observation("site", make(("A", "Z")), 1.0)])
    with pytest.raises(ValueError, match="known molecular instances"):
        observation_summary(_two(), [Observation("site", make(()), 1.0)])
    # The same instances twice in one call are a duplicate observation, not two rows.
    with pytest.raises(ValueError, match="Duplicate observation"):
        observation_summary(
            _two(),
            [Observation("site", make(("A",)), 1.0), Observation("site", make(("A",)), 2.0)],
        )


def test_instances_that_are_not_strings_are_refused_as_unknown_instances():
    for names in ((1,), (None,), (["A"],), ({"A": 1},), (b"A",)):
        with pytest.raises(ValueError, match="known molecular instances"):
            observation_summary(_system(), [Observation("site", names, 1.0)])


def test_the_observations_themselves_may_be_a_generator():
    rows = [Observation("site", ("A",), 0.5), Observation("ipsae", ("A",), None)]
    summary = observation_summary(_two(), (r for r in rows))
    assert (summary["total"], summary["observed"]) == (2, 1)
    assert read_observation_summary(summary) == summary


@pytest.mark.parametrize(
    ("value", "named"),
    [
        (np.float32(0.5), "numpy.float32"),
        (np.int64(3), "numpy.int64"),
        (np.bool_(True), "numpy.bool"),
        (Decimal("0.5"), "decimal.Decimal"),
        (Fraction(1, 2), "fractions.Fraction"),
        (1 + 2j, "complex"),
        (True, "bool"),
        ("0.5", "str"),
    ],
    ids=repr,
)
def test_a_value_of_another_numeric_type_is_refused_with_its_type_and_the_remedy(value, named):
    with pytest.raises(ValueError, match="finite number or None") as raised:
        observation_summary(_system(), [Observation("site", ("A",), value)])
    message = str(raised.value)
    assert named in message, message
    assert "float()" in message, message
    # The remedy works: the same number as a float is written and read.
    if not isinstance(value, (str, complex)) and not isinstance(value, np.bool_ | bool):
        summary = observation_summary(_system(), [Observation("site", ("A",), float(value))])
        assert read_observation_summary(summary) == summary


def test_a_float_subclass_of_numpy_is_a_number_and_is_written_as_one():
    summary = observation_summary(_system(), [Observation("site", ("A",), np.float64(0.25))])
    assert json.loads(json.dumps(summary))["observations"][0]["value"] == 0.25
    assert read_observation_summary(summary) == summary


def test_the_messages_tell_a_missing_value_from_an_out_of_range_one():
    with pytest.raises(ValueError, match="Use None for missing observations"):
        observation_summary(_system(), [Observation("site", ("A",), float("nan"))])
    with pytest.raises(ValueError, match="Use None for missing observations"):
        observation_summary(_system(), [Observation("site", ("A",), float("-inf"))])
    with pytest.raises(ValueError, match="float range") as raised:
        observation_summary(_system(), [Observation("site", ("A",), 10**400)])
    assert "Use None" not in str(raised.value)


ROLES = ["site", "r\u00e9", "", 5, True, b"r", ("r",), None]
INSTANCES = [("A",), ("B", "A"), ("A", "A"), ("Z",), (), "A", [1], (1,), None, 5]
VALUES = [None, 0, 0.5, -1e300, 10**300, 10**400, float("nan"), True, "1", np.float32(1), []]


@pytest.mark.parametrize("tagged", [False, True], ids=["untagged", "tagged"])
def test_whatever_the_summary_writer_returns_the_reader_reads(tagged, tmp_path):
    """Every combination is either refused on write or read back, from memory and from JSON."""
    written = refused = 0
    for role in ROLES:
        for instances in INSTANCES:
            for value in VALUES:
                for shape in ("as_given", "one_shot"):
                    names = instances
                    if shape == "one_shot" and isinstance(instances, (tuple, list)):
                        names = (n for n in instances)
                    try:
                        summary = observation_summary(
                            _two(), [Observation(role, names, value)], tagged=tagged
                        )
                    except ValueError:
                        refused += 1
                        continue
                    written += 1
                    assert read_observation_summary(summary) == summary
                    path = tmp_path / f"s{written}.json"
                    path.write_text(json.dumps(summary, allow_nan=False))
                    assert read_observation_summary(path) == json.loads(path.read_text())
    assert written > 40 and refused > 400, (written, refused)

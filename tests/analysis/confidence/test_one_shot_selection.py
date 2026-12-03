"""A residue selection given as a one-shot iterable is read once and recorded as it was read."""

from dataclasses import replace

import numpy as np
import pytest

from protrelay.analysis.confidence import confidence_metrics, confidence_metrics_from_reading
from protrelay.analysis.measurement import confidence_measurements
from protrelay.tools.fold import NativeConfidence, describe_confidence

N = 8
PAE = np.array([[((5 * i + 3 * j) % 23) / 2 for j in range(N)] for i in range(N)])
PLDDT = [0.5, 0.75, 0.25, 0.5, 0.125, 0.875, 0.625, 0.375]
INSTANCES = {"B": "b", "L": "l", "T": "t"}
ARGUMENTS = {"binder_role": "b", "target_role": "t", "pae_cutoff": 10.0}
THRESHOLD = {"low_confidence_threshold": 50.0}


def tokens():
    rows = [("B", "b", "protein", i) for i in (1, 2, 3)] + [("L", "l", "ligand", "1")]
    rows += [("T", "t", "protein", i) for i in (1, 2, 3, 4)]
    return [
        {"chain": chain, "role": role, "polymer": polymer, "residue": residue}
        for chain, role, polymer, residue in rows
    ]


def reading():
    native = NativeConfidence(
        tokens=tokens(),
        pae=PAE,
        plddt=np.asarray(PLDDT),
        pair_iptm={},
        summary={},
        schema="boltz-native-v1",
    )
    return replace(
        describe_confidence(native, producer="boltz", variant="boltz"),
        plddt_scale="0-1",
        addressing="role",
        instances=INSTANCES,
        draw=0,
        group_digest="d" * 64,
        result_state="complete",
    )


# Each maker builds a fresh selection of the residues 1 and 3 of the binder.
MAKERS = {
    "list": lambda: [1, 3],
    "tuple": lambda: (1, 3),
    "iterator": lambda: iter([1, 3]),
    "generator": lambda: (r for r in (1, 3)),
    "map": lambda: map(str, (1, 3)),
    "filter": lambda: filter(None, (1, 3)),
    "set": lambda: {1, 3},
    "dict keys": lambda: {1: "a", 3: "b"}.keys(),
    "numpy array": lambda: np.array([1, 3]),
}


def selected_by_reading(selection):
    return confidence_metrics_from_reading(
        reading(), interface_residues=selection, **ARGUMENTS, **THRESHOLD
    )


@pytest.mark.parametrize("maker", MAKERS)
def test_the_computation_and_the_recorded_selection_use_the_same_residues(maker):
    result = selected_by_reading(MAKERS[maker]())
    assert result["binder_interface_residue_count"] == 2
    # Residues 1 and 3 hold pLDDT 0.5 and 0.25, which is 37.5 on the 0-100 scale.
    assert result["binder_interface_plddt"] == pytest.approx(37.5)
    recorded = result["parameters"]["interface_residues"]
    # A set has no order; every other maker records the order it was given.
    assert (sorted(recorded) if maker == "set" else recorded) == ["1", "3"]


def test_a_one_residue_iterator_is_not_recorded_as_empty():
    result = selected_by_reading(iter(["1"]))
    assert result["binder_interface_residue_count"] == 1
    assert result["parameters"]["interface_residues"] == ["1"]


def test_an_empty_iterator_is_an_empty_selection_not_a_missing_one():
    empty = selected_by_reading(iter([]))
    assert empty["binder_interface_residue_count"] == 0
    assert empty["parameters"]["interface_residues"] == []
    none = selected_by_reading(None)
    assert none["binder_interface_residue_count"] is None
    assert none["parameters"]["interface_residues"] is None


@pytest.mark.parametrize("maker", ["iterator", "generator", "map"])
def test_the_measurement_records_the_selection_that_was_measured(maker):
    rows = {
        row.name: row
        for row in confidence_measurements(
            reading(), interface_residues=MAKERS[maker](), **ARGUMENTS, **THRESHOLD
        )
    }
    assert rows["binder_interface_residue_count"].value == 2
    for name in ("binder_interface_plddt", "binder_interface_residue_count"):
        assert rows[name].parameters["interface_residues"] == ["1", "3"], name


@pytest.mark.parametrize("maker", ["iterator", "generator", "map"])
def test_the_array_entry_reads_a_one_shot_selection_once(maker):
    keywords = {"binder_role": "b", "target_role": "t", "plddt_scale": "0-1"}
    once = confidence_metrics(PAE, PLDDT, tokens(), interface_residues=MAKERS[maker](), **keywords)
    listed = confidence_metrics(PAE, PLDDT, tokens(), interface_residues=[1, 3], **keywords)
    assert once == listed
    assert once["binder_interface_residue_count"] == 2


def test_the_array_entry_reads_a_token_stream_once():
    keywords = {"binder_role": "b", "target_role": "t", "plddt_scale": "0-1"}
    streamed = confidence_metrics(PAE, PLDDT, (t for t in tokens()), **keywords)
    assert streamed == confidence_metrics(PAE, PLDDT, tokens(), **keywords)


def test_a_selection_that_names_an_absent_residue_is_still_refused():
    for selection in (iter([1, 99]), (r for r in (99,)), [99]):
        with pytest.raises(ValueError, match="absent protein residue"):
            selected_by_reading(selection)

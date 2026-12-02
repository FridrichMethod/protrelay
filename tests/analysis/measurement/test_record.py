"""The Measurement record: availability states, validation and legacy construction."""

import dataclasses
import math

import pytest

from protrelay.contracts import Measurement


def make(value=1.5, **change):
    fields = {
        "name": "ipsae_forward",
        "value": value,
        "units": "dimensionless",
        "evaluator": "e-v1",
        "parameters": {"cutoff_A": 10.0},
        "inputs": ("group=abc",),
    }
    return Measurement(**{**fields, **change})


def test_the_six_field_construction_reads_as_measured_or_unavailable():
    measured = make(0.0)
    assert (measured.value, measured.availability, measured.reason) == (0.0, "measured", "")
    missing = make(None)
    assert (missing.value, missing.availability) == (None, "unavailable")
    assert [f.name for f in dataclasses.fields(Measurement)][:6] == [
        "name",
        "value",
        "units",
        "evaluator",
        "parameters",
        "inputs",
    ]


def test_zero_and_negative_values_are_measured():
    assert make(0.0).availability == "measured"
    assert make(-3.25).value == -3.25
    assert make(0).value == 0


@pytest.mark.parametrize("state", ["not_applicable", "unavailable"])
def test_an_unmeasured_state_carries_no_value_and_keeps_its_reason(state):
    row = make(None, availability=state, reason="no_interface_selection")
    assert row.value is None and row.availability == state
    assert row.reason == "no_interface_selection"
    with pytest.raises(ValueError, match="no value"):
        make(1.0, availability=state)


@pytest.mark.parametrize("bad", [True, False, math.nan, math.inf, -math.inf, "1.0"])
def test_a_value_must_be_a_finite_number_not_a_bool(bad):
    with pytest.raises(ValueError, match="finite number"):
        make(bad)


@pytest.mark.parametrize("huge", [10**400, -(10**400)], ids=["positive", "negative"])
def test_an_integer_beyond_the_float_range_is_refused_not_an_overflow(huge):
    with pytest.raises(ValueError, match="finite number"):
        make(huge)


def test_measured_requires_a_value_and_the_states_are_closed():
    with pytest.raises(ValueError, match="measured"):
        make(None, availability="measured")
    with pytest.raises(ValueError, match="availability"):
        make(1.0, availability="present")

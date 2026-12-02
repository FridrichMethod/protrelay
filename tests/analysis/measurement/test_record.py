"""The Measurement record: availability states, validation and legacy construction."""

import base64
import dataclasses
import decimal
import fractions
import json
import math
import pickle

import numpy as np
import pytest

from protrelay.analysis.measurement import measurement_document
from protrelay.contracts import Measurement, identity

# Two records, pickled by the six-field dataclass (protocols 2 and 4): "ipsae_min" = 0.25 and
# "pae" = None, both with evaluator "eval-v1".
SIX_FIELD_PICKLES = {
    2: (
        "gAJdcQAoY3Byb3RyZWxheS5jb250cmFjdHMKTWVhc3VyZW1lbnQKcQEpgXECfXEDKFgEAAAAbmFtZXEEWAkAAABpcHNhZV9t"
        "aW5xBVgFAAAAdmFsdWVxBkc/0AAAAAAAAFgFAAAAdW5pdHNxB1gNAAAAZGltZW5zaW9ubGVzc3EIWAkAAABldmFsdWF0b3Jx"
        "CVgHAAAAZXZhbC12MXEKWAoAAABwYXJhbWV0ZXJzcQt9cQxYBgAAAGN1dG9mZnENR0AkAAAAAAAAc1gGAAAAaW5wdXRzcQ5Y"
        "AwAAAGE9YnEPhXEQdWJoASmBcRF9cRIoaARYAwAAAHBhZXETaAZOaAdYCAAAAGFuZ3N0cm9tcRRoCWgKaAt9cRVoDil1YmUu"
    ),
    4: (
        "gASV5QAAAAAAAABdlCiME3Byb3RyZWxheS5jb250cmFjdHOUjAtNZWFzdXJlbWVudJSTlCmBlH2UKIwEbmFtZZSMCWlwc2Fl"
        "X21pbpSMBXZhbHVllEc/0AAAAAAAAIwFdW5pdHOUjA1kaW1lbnNpb25sZXNzlIwJZXZhbHVhdG9ylIwHZXZhbC12MZSMCnBh"
        "cmFtZXRlcnOUfZSMBmN1dG9mZpRHQCQAAAAAAABzjAZpbnB1dHOUjANhPWKUhZR1YmgDKYGUfZQoaAaMA3BhZZRoCE5oCYwI"
        "YW5nc3Ryb22UaAtoDGgNfZRoECl1YmUu"
    ),
}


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


@pytest.mark.parametrize(
    "scalar, expected, kind",
    [
        (np.float32(0.5), 0.5, float),
        (np.float64(0.25), 0.25, float),
        (np.float16(2.0), 2.0, float),
        (np.int64(3), 3, int),
        (np.int8(-4), -4, int),
        (np.uint32(7), 7, int),
    ],
)
def test_numpy_scalars_are_accepted_and_stored_as_python_numbers(scalar, expected, kind):
    row = make(scalar)
    assert type(row.value) is kind and row.value == expected
    assert row.availability == "measured"
    assert row == make(expected)
    assert json.dumps(dataclasses.asdict(row), allow_nan=False)


@pytest.mark.parametrize(
    "bad",
    [np.bool_(True), np.bool_(False), np.float32("nan"), np.float64("inf"), np.float32("-inf")],
    ids=["np-true", "np-false", "f32-nan", "f64-inf", "f32-minus-inf"],
)
def test_numpy_booleans_nan_and_infinity_are_not_values(bad):
    with pytest.raises(ValueError, match="finite number"):
        make(bad)


@pytest.mark.parametrize(
    "bad",
    [
        np.timedelta64(1, "s"),
        np.timedelta64(5, "ns"),
        np.timedelta64("NaT", "s"),
        np.datetime64("2020-01-01"),
        np.datetime64("NaT", "s"),
        1 + 2j,
        np.complex128(1.0),
        np.complex64(2.0),
        b"1.0",
        bytearray(b"1"),
        np.bytes_(b"1"),
        np.str_("1.0"),
        decimal.Decimal("1.5"),
        fractions.Fraction(10**400),
        np.array(1.0),
        np.array([1.0]),
        [1.0],
        object(),
    ],
    ids=lambda bad: type(bad).__name__ + "-" + repr(bad)[:12],
)
def test_every_coercion_failure_of_the_value_is_a_value_error_naming_the_field(bad):
    with pytest.raises(ValueError, match="ipsae_forward.*finite number"):
        make(bad)


@pytest.mark.parametrize("protocol", [2, 4])
def test_a_six_field_pickle_reads_as_a_valid_record(protocol):
    measured, missing = pickle.loads(base64.b64decode(SIX_FIELD_PICKLES[protocol]))
    assert isinstance(measured, Measurement)
    expected = Measurement(
        "ipsae_min", 0.25, "dimensionless", "eval-v1", {"cutoff": 10.0}, ("a=b",)
    )
    assert measured == expected
    assert (measured.availability, measured.reason) == ("measured", "")
    assert (missing.value, missing.availability, missing.reason) == (None, "unavailable", "")
    assert missing == Measurement("pae", None, "angstrom", "eval-v1", {}, ())
    # The read record is as usable as a new one: it replaces, pickles and projects.
    assert dataclasses.replace(measured, value=0.5).value == 0.5
    assert pickle.loads(pickle.dumps(measured)) == measured
    assert (
        measurement_document([measured, missing])["measurements"][1]["availability"]
        == "unavailable"
    )


def test_a_pickle_state_that_is_not_a_valid_record_is_refused():
    row = make(1.0)
    for change in ({"value": math.nan}, {"value": True}, {"availability": "bogus"}):
        state = {**row.__dict__, **change}
        blank = object.__new__(Measurement)
        with pytest.raises(ValueError):
            blank.__setstate__(state)
    legacy = {k: v for k, v in row.__dict__.items() if k not in ("availability", "reason")}
    blank = object.__new__(Measurement)
    blank.__setstate__({**legacy, "value": np.float32(0.5)})
    assert (blank.value, blank.availability) == (0.5, "measured")


def test_replacing_the_value_of_a_measured_record_with_none_is_refused():
    measured = make(1.0)
    with pytest.raises(ValueError, match="must have a value"):
        dataclasses.replace(measured, value=None)
    with pytest.raises(ValueError, match="no value"):
        dataclasses.replace(make(None), value=1.0, availability="unavailable")
    # The state moves together with the value.
    gone = dataclasses.replace(measured, value=None, availability="unavailable", reason="lost")
    assert (gone.value, gone.availability, gone.reason) == (None, "unavailable", "lost")
    assert (
        dataclasses.replace(
            make(None, availability="unavailable"), value=2.0, availability="measured"
        ).value
        == 2.0
    )
    assert dataclasses.replace(measured, value=2.5).availability == "measured"


def test_asdict_has_eight_members_and_the_document_form_carries_the_same_eight():
    row = make(0.5, availability="measured")
    members = list(dataclasses.asdict(row))
    assert members == [
        "name",
        "value",
        "units",
        "evaluator",
        "parameters",
        "inputs",
        "availability",
        "reason",
    ]
    (written,) = measurement_document([row])["measurements"]
    assert list(written) == members
    # A numpy scalar and the Python number it stands for give one document and one identity.
    same = make(np.float64(0.5))
    assert identity(measurement_document([row])) == identity(measurement_document([same]))

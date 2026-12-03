"""The sidecar document of Measurement records and its reader."""

import copy
import json

import pytest

from protrelay.analysis.measurement import measurement_document, read_measurement_document
from protrelay.contracts import Measurement, wire

ROWS = (
    Measurement(
        "ipsae_forward", 0.5, "dimensionless", "e-v1", {"cutoff_A": 10.0}, ("g=" + "d" * 8,)
    ),
    Measurement("ipsae_reverse", 0.0, "dimensionless", "e-v1", {"cutoff_A": 10.0}, ()),
    Measurement("delta_G", -3.5, "kcal_per_mol", "s-v1", {}, ("a=b",)),
    Measurement(
        "binder_interface_plddt",
        None,
        "plddt_0_100",
        "e-v1",
        {},
        (),
        availability="not_applicable",
        reason="no_interface_selection",
    ),
    Measurement("rmsd_A", None, "angstrom", "k-v1", {}, ()),
)


def test_the_document_is_explicit_version_two_and_round_trips_every_record():
    document = measurement_document(ROWS)
    assert document["kind"] == "measurement_set" and document["schema_version"] == 2
    wire.check(document, "measurement_set")
    text = json.dumps(document, sort_keys=True, allow_nan=False)
    assert read_measurement_document(json.loads(text)) == list(ROWS)
    assert [m.availability for m in read_measurement_document(document)] == [
        "measured",
        "measured",
        "measured",
        "not_applicable",
        "unavailable",
    ]
    assert document["measurements"][1]["value"] == 0.0
    assert document["measurements"][3]["value"] is None


def test_the_document_keeps_the_source_and_reads_from_a_file(tmp_path):
    document = measurement_document(ROWS[:1], source={"result": "r1", "tool": "boltz"})
    assert document["source"] == {"result": "r1", "tool": "boltz"}
    path = tmp_path / "measurements.json"
    path.write_text(json.dumps(document))
    assert read_measurement_document(path) == [ROWS[0]]


def test_building_a_document_does_not_change_its_records_or_alias_them():
    parameters = {"nested": {"x": 1}}
    row = Measurement("a", 1.0, "count", "e", parameters, ())
    document = measurement_document([row])
    document["measurements"][0]["parameters"]["nested"]["x"] = 2
    assert row.parameters == {"nested": {"x": 1}}


def test_readers_refuse_a_wrong_document():
    good = measurement_document(ROWS)
    untagged = {k: v for k, v in good.items() if k != "kind"}
    with pytest.raises(wire.WireError, match="kind"):
        read_measurement_document(untagged)
    for change, match in (
        ({"kind": "score_batch"}, "kind"),
        ({"schema_version": True}, "schema_version"),
        ({"schema_version": 1}, "schema_version"),
        ({"measurements": "none"}, "measurements"),
        ({"outcomes": []}, "outcomes"),
    ):
        with pytest.raises(wire.WireError, match=match):
            read_measurement_document({**good, **change})
    bad = copy.deepcopy(good)
    bad["measurements"][0]["extra"] = 1
    with pytest.raises(wire.WireError, match="extra"):
        read_measurement_document(bad)
    bad = copy.deepcopy(good)
    bad["measurements"][0]["value"] = True
    with pytest.raises(wire.WireError, match="value"):
        read_measurement_document(bad)
    duplicate = '{"kind":"measurement_set","schema_version":1,"schema_version":1,"measurements":[]}'
    with pytest.raises(wire.WireError, match="duplicate"):
        read_measurement_document(duplicate)


def test_writer_reports_invalid_measurement_fields_before_emitting_a_document():
    row = Measurement("rmsd", 1.0, "angstrom", 123, {}, ())
    with pytest.raises(wire.WireError, match=r"measurements\[0\]\.evaluator"):
        measurement_document([row])


def test_a_record_that_contradicts_its_state_is_refused_on_read():
    good = measurement_document(ROWS)
    bad = copy.deepcopy(good)
    bad["measurements"][3]["value"] = 1.0
    with pytest.raises(ValueError, match="no value"):
        read_measurement_document(bad)
    bad = copy.deepcopy(good)
    bad["measurements"][0]["availability"] = "present"
    with pytest.raises(ValueError, match="availability"):
        read_measurement_document(bad)

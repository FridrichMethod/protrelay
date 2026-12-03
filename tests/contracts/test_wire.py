import json

import pytest

from protrelay.contracts import wire
from protrelay.contracts.wire import WireError

DIGEST = "a" * 64


def artifact():
    return {"role": "structure", "path": "x.cif", "sha256": DIGEST}


def score_row(score_id="s1"):
    return {
        "score_id": score_id,
        "parent_id": "p",
        "prediction_id": "f",
        "disposition": "pass",
        "evaluator": "e",
        "measurements": {"rmsd": 1.0, "missing": None},
        "parameters": {},
        "inputs": {"prediction": DIGEST},
        "evidence": {},
    }


def scores():
    return {"schema_version": 2, "kind": "score_batch", "outcomes": [score_row()]}


def envelope():
    return {
        "schema_version": 2,
        "kind": "worker_result",
        "shard_id": "s",
        "attempt": "a1",
        "protocol_id": "p",
        "task_id": "t",
        "results": [
            {
                "member_id": "m",
                "tool": "x",
                "state": "complete",
                "artifacts": [artifact()],
                "metadata": {},
            }
        ],
    }


def staged():
    return {"schema_version": 2, "kind": "staged_parents", "members": {"p": artifact()}}


def shard():
    return {
        "schema_version": 2,
        "kind": "shard",
        "shard_id": "s",
        "tool": "x",
        "protocol": {"dtype": "fp32"},
        "members": [{"member_id": "m", "spec": {}}],
    }


def summary():
    return {
        "schema_version": 2,
        "kind": "observation_summary",
        "molecule": {"components": []},
        "observations": [{"role": "r", "instances": ["A"], "value": None}],
        "total": 1,
        "observed": 0,
    }


def manifest():
    return {
        "schema_version": 2,
        "kind": "result_manifest",
        "member_id": "m",
        "tool": "x",
        "protocol": {},
        "sequence_id": None,
        "prediction_id": "f",
        "state": "complete",
        "artifacts": [artifact()],
        "metadata": {},
        "attempt_id": "a",
    }


def measurements():
    return {
        "schema_version": 2,
        "kind": "measurement_set",
        "measurements": [
            {
                "name": "ipsae_forward",
                "value": 0.5,
                "units": "dimensionless",
                "evaluator": "e",
                "parameters": {},
                "inputs": ["confidence_group_digest=" + DIGEST],
                "availability": "measured",
                "reason": "",
            }
        ],
    }


SAMPLES = {
    "measurement_set": measurements,
    "score_batch": scores,
    "worker_result": envelope,
    "staged_parents": staged,
    "shard": shard,
    "observation_summary": summary,
    "result_manifest": manifest,
}


def test_every_document_kind_has_a_sample():
    assert set(SAMPLES) == set(wire.DOCUMENTS)


@pytest.mark.parametrize("huge", [10**400, -(10**400)], ids=["positive", "negative"])
def test_an_integer_beyond_the_float_range_is_a_wire_error(huge):
    document = summary()
    document["observations"][0]["value"] = huge
    with pytest.raises(WireError, match=r"observations\[0\]\.value: expected number"):
        wire.check(document, "observation_summary")
    document = measurements()
    document["measurements"][0]["value"] = huge
    with pytest.raises(WireError, match=r"measurements\[0\]\.value: expected number"):
        wire.check(document, "measurement_set")
    with pytest.raises(WireError, match=r"observations\[0\]\.value"):
        wire.loads(
            '{"schema_version": 2, "kind": "observation_summary", "molecule": {}, "total": 0, "observed": 0, '
            '"observations": [{"role": "r", "instances": [], "value": 1' + "0" * 400 + "}]}",
            "observation_summary",
        )


def test_integers_within_the_float_range_remain_numbers():
    document = summary()
    document["observations"][0]["value"] = 10**300
    assert wire.check(document, "observation_summary").version == 2


def test_nested_rows_refuse_unexpected_members():
    document = envelope()
    document["results"][0]["artifacts"][0]["extra"] = 1
    with pytest.raises(WireError, match=r"results\[0\]\.artifacts\[0\]\.extra: unexpected"):
        wire.check(document, "worker_result")


def test_duplicate_members_are_refused():
    text = json.dumps(envelope())
    duplicated = text.replace('"attempt": "a1"', '"attempt": "a1", "attempt": "a2"')
    assert duplicated != text
    with pytest.raises(WireError, match="field attempt: duplicate member"):
        wire.loads(duplicated, "worker_result")
    document = envelope()
    document["results"].append(dict(document["results"][0]))
    with pytest.raises(WireError, match=r"results\[1\]\.member_id: duplicate 'm'"):
        wire.check(document, "worker_result")
    document = scores()
    document["outcomes"].append(score_row())
    with pytest.raises(WireError, match=r"outcomes\[1\]\.score_id: duplicate"):
        wire.check(document, "score_batch")
    document = shard()
    document["members"].append({"member_id": "m", "spec": {}})
    with pytest.raises(WireError, match=r"members\[1\]\.member_id: duplicate"):
        wire.check(document, "shard")
    nested = '{"schema_version": 1, "members": {"p": {"role": "r", "path": "x", "sha256": "d"}, "p": {}}}'
    with pytest.raises(WireError, match="field p: duplicate member"):
        wire.loads(nested, "staged_parents")


def test_parse_is_the_strict_parser_for_a_document_without_a_kind():
    assert wire.parse('{"a": [1, {"b": 2}], "c": null}', "lifecycle") == {
        "a": [1, {"b": 2}],
        "c": None,
    }
    assert wire.parse("[1, 2]") == [1, 2]
    for text, field in (
        ('{"state": "running", "state": "terminal"}', "state"),
        ('{"a": [{"b": 1, "b": 1}]}', "b"),
    ):
        with pytest.raises(WireError, match=f"field {field}: duplicate member") as raised:
            wire.parse(text, "lifecycle")
        assert (raised.value.kind, raised.value.version) == ("lifecycle", None)
        assert raised.value.reason == "duplicate member"
    with pytest.raises(WireError, match="not JSON") as raised:
        wire.parse(b"\xff", "receipt")
    assert raised.value.kind == "receipt" and raised.value.field == "<document>"
    # Archived writers emitted non-finite literals; the parser keeps reading them.
    assert wire.parse('{"x": NaN}')["x"] != wire.parse('{"x": NaN}')["x"]
    # `loads` is `parse` followed by `check`, so both name the same duplicate.
    text = json.dumps(scores()).replace('"score_id"', '"score_id": "a", "score_id"', 1)
    with pytest.raises(WireError) as direct:
        wire.parse(text, "score_batch")
    with pytest.raises(WireError) as via_loads:
        wire.loads(text, "score_batch")
    assert str(direct.value) == str(via_loads.value)


def test_unparseable_text_is_a_wire_error():
    with pytest.raises(WireError, match="not JSON"):
        wire.loads("{", "score_batch")


def test_module_needs_only_the_standard_library():
    import sys

    source = sys.modules[wire.__name__].__file__
    with open(source) as stream:
        text = stream.read()
    imports = {
        line.split()[1].split(".")[0] for line in text.splitlines() if line.startswith("import ")
    }
    imports |= {
        line.split()[1].split(".")[0] for line in text.splitlines() if line.startswith("from ")
    }
    assert imports <= {"__future__", "json", "math", "collections", "dataclasses", "typing"}


def test_text_that_cannot_be_parsed_is_a_wire_error_naming_the_problem():
    with pytest.raises(WireError, match="undecodable bytes"):
        wire.loads(b'\xff\xfe{"schema_version": 1}', "score_batch")
    with pytest.raises(WireError, match="undecodable bytes"):
        wire.loads(b'{"schema_version": 1, "x": "\xc3("}', "worker_result")
    with pytest.raises(WireError, match="nested too deeply"):
        wire.loads("[" * 100_000, "score_batch")
    deep = json.dumps(envelope()).replace('"metadata": {}', '"metadata": {"k": ' + "[" * 100_000)
    with pytest.raises(WireError, match="nested too deeply"):
        wire.loads(deep, "worker_result")
    with pytest.raises(WireError, match=r"not JSON: .*4300 digits"):
        wire.loads('{"schema_version": ' + "1" * 5000 + "}", "score_batch")
    with pytest.raises(WireError, match="4300 digits"):
        wire.loads(
            '{"schema_version": 2, "kind": "observation_summary", "molecule": {}, "total": 0, "observed": 0, '
            '"observations": [{"role": "r", "instances": [], "value": ' + "1" * 5000 + "}]}",
            "observation_summary",
        )
    # Every refusal is the wire error of the kind, so a reader catches one exception type.
    for bad in (b"\xff", "[" * 100_000, "1" * 5000, "{"):
        with pytest.raises(WireError) as raised:
            wire.loads(bad, "score_batch")
        assert raised.value.kind == "score_batch" and raised.value.field == "<document>"


@pytest.mark.parametrize("kind", sorted(SAMPLES))
def test_current_envelope_round_trips_and_refuses_missing_or_mixed_tags(kind):
    document = SAMPLES[kind]()
    assert wire.loads(json.dumps(document), kind) == document
    for field, value in (
        ("kind", None),
        ("kind", []),
        ("kind", "unknown"),
        ("schema_version", 1),
        ("schema_version", True),
        ("schema_version", 2.0),
    ):
        with pytest.raises(WireError) as raised:
            wire.check(document | {field: value}, kind)
        assert raised.value.field == field
    for field in ("kind", "schema_version"):
        with pytest.raises(WireError) as raised:
            wire.check({k: v for k, v in document.items() if k != field}, kind)
        assert raised.value.field == field


def test_required_result_artifacts_and_member_spec_are_located():
    doc = envelope()
    del doc["results"][0]["artifacts"]
    with pytest.raises(WireError) as error:
        wire.check(doc, "worker_result")
    assert error.value.field == "results[0].artifacts"
    row = shard()
    del row["members"][0]["spec"]
    with pytest.raises(WireError) as error:
        wire.check(row, "shard")
    assert error.value.field == "members[0].spec"
    with pytest.raises(WireError) as error:
        wire.check(shard() | {"inputs": None}, "shard")
    assert error.value.field == "inputs"


@pytest.mark.parametrize(
    ("field", "change"),
    [
        ("protocol.settings", lambda doc: doc["protocol"].update(settings=None)),
        ("members[0].spec.runtime", lambda doc: doc["members"][0]["spec"].update(runtime=[])),
        (
            "requirements.stageable_sites",
            lambda doc: doc.update(requirements={"size": 1, "stageable_sites": "local"}),
        ),
        (
            "unit_spec.members",
            lambda doc: doc.update(
                tool="rfd4", members=[{"member_id": "m"}], unit_spec={"members": None}
            ),
        ),
    ],
)
def test_nested_shard_fields_report_the_path(field, change):
    doc = shard()
    change(doc)
    with pytest.raises(WireError) as error:
        wire.loads(json.dumps(doc), "shard")
    assert error.value.field == field


def test_free_form_metadata_and_writers_require_finite_values():
    doc = envelope()
    doc["results"][0]["metadata"] = {"scores": [2.0, float("nan")]}
    for action in (
        lambda: wire.check(doc, "worker_result"),
        lambda: wire.tag(doc, "worker_result"),
        lambda: wire.loads(json.dumps(doc), "worker_result"),
    ):
        with pytest.raises(WireError) as error:
            action()
        assert error.value.field == "results[0].metadata.scores[1]"


def test_subordinate_result_manifests_require_their_own_envelopes():
    doc = manifest()
    doc["attempts"] = [manifest()]
    wire.check(doc, "result_manifest")
    del doc["attempts"][0]["kind"]
    with pytest.raises(WireError) as error:
        wire.check(doc, "result_manifest")
    assert error.value.field == "attempts[0].kind"

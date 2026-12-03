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
    return {"schema_version": 1, "outcomes": [score_row()]}


def envelope():
    return {
        "schema_version": 1,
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
    return {"schema_version": 1, "members": {"p": artifact()}}


def shard():
    return {
        "schema_version": 1,
        "shard_id": "s",
        "tool": "x",
        "protocol": {"dtype": "fp32"},
        "members": [{"member_id": "m", "spec": {}}],
    }


def summary():
    return {
        "schema_version": 1,
        "molecule": {"components": []},
        "observations": [{"role": "r", "instances": ["A"], "value": None}],
        "total": 1,
        "observed": 0,
    }


def manifest():
    return {
        "schema_version": 1,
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
        "schema_version": 1,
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


@pytest.mark.parametrize("kind", sorted(SAMPLES))
def test_valid_untagged_v1_and_valid_tagged_document(kind):
    legacy = SAMPLES[kind]()
    assert wire.check(legacy, kind) == wire.Wire(kind, 1, False)
    explicit = wire.tag(legacy, kind)
    assert explicit["kind"] == kind and explicit["schema_version"] == 1
    assert wire.check(explicit, kind) == wire.Wire(kind, 1, True)
    assert wire.loads(json.dumps(legacy), kind) == legacy
    assert wire.loads(json.dumps(explicit), kind) == explicit


@pytest.mark.parametrize("kind", sorted(SAMPLES))
def test_explicit_wrong_or_unknown_tag(kind):
    other = next(k for k in sorted(SAMPLES) if k != kind)
    document = SAMPLES[kind]() | {"kind": other}
    with pytest.raises(WireError) as raised:
        wire.check(document, kind)
    assert (raised.value.kind, raised.value.field) == (kind, "kind")
    assert other in str(raised.value)
    with pytest.raises(WireError, match="unknown kind 'protrelay.nothing'"):
        wire.check(SAMPLES[kind]() | {"kind": "protrelay.nothing"}, kind)


#: Values a consumer might have kept under its own `kind` member. A string names a document
#: kind; none of these does.
NOT_A_STRING = [None, 7, 1.5, True, False, [], ["shard"], {}, {"kind": "shard"}]


@pytest.mark.parametrize("kind", sorted(set(SAMPLES) - {"measurement_set"}))
@pytest.mark.parametrize("value", NOT_A_STRING, ids=repr)
def test_a_kind_member_that_is_not_a_string_is_an_extension_of_an_untagged_document(kind, value):
    # 75cc0f72 and 20672cd ignored every member they did not read, so a document with a
    # top-level `kind` null or number is untagged version 1 with a consumer member.
    document = SAMPLES[kind]() | {"kind": value}
    assert wire.check(document, kind) == wire.Wire(kind, 1, False)
    assert wire.loads(json.dumps(document), kind) == document
    assert not wire.is_tagged(document)
    # A worker writes untagged bytes for it, as it did for the legacy shard.
    assert "kind" not in wire.follow(document, {"schema_version": 1}, "worker_result")
    # The extension does not relax any other rule of the reader.
    for change, field in (
        ({"schema_version": True}, "schema_version"),
        ({"schema_version": 2}, "schema_version"),
        ({"schema_version": None}, "schema_version"),
    ):
        with pytest.raises(WireError) as raised:
            wire.check(document | change, kind)
        assert (raised.value.kind, raised.value.field) == (kind, field), change
    with pytest.raises(WireError, match="field kind: duplicate member"):
        wire.loads(json.dumps(document).replace('"kind"', '"kind": "x", "kind"', 1), kind)


@pytest.mark.parametrize("kind", sorted(SAMPLES))
@pytest.mark.parametrize("text", ["sweep", "", "Shard", "protrelay.nothing"])
def test_a_string_kind_that_names_no_kind_is_refused_and_located(kind, text):
    # An explicit unknown kind is the forward-compatibility rejection, so a string `kind` is
    # never an extension. The message names the member, the value and what a string may be.
    with pytest.raises(WireError) as raised:
        wire.check(SAMPLES[kind]() | {"kind": text}, kind)
    error = raised.value
    assert (error.kind, error.field) == (kind, "kind")
    assert f"unknown kind {text!r}" in str(error)
    assert ", ".join(wire.DOCUMENTS) in str(error)
    assert "not a string" in str(error)
    with pytest.raises(WireError, match="field kind: Unsupported shard schema \\(unknown kind"):
        wire.check(shard() | {"kind": text}, "shard", refusal="Unsupported shard schema")


@pytest.mark.parametrize("kind", sorted(SAMPLES))
def test_a_string_kind_that_names_another_kind_is_still_refused(kind):
    for other in sorted(set(SAMPLES) - {kind}):
        with pytest.raises(WireError, match=f"field kind: document is tagged {other!r}"):
            wire.check(SAMPLES[kind]() | {"kind": other}, kind)


def test_a_measurement_set_without_a_string_kind_is_untagged_and_its_reader_refuses_it():
    from protrelay.analysis.measurement import read_measurement_document

    for value in (None, 7):
        document = measurements() | {"kind": value}
        assert wire.check(document, "measurement_set") == wire.Wire("measurement_set", 1, False)
        with pytest.raises(WireError, match="field kind: a measurement set is explicit"):
            read_measurement_document(document)
    assert read_measurement_document(wire.tag(measurements(), "measurement_set"))


@pytest.mark.parametrize("kind", sorted(SAMPLES))
@pytest.mark.parametrize("version", [True, False, "1", 1.0, None, [1]])
def test_version_must_be_an_integer_and_not_a_bool(kind, version):
    for tagged in (False, True):
        document = SAMPLES[kind]() | {"schema_version": version}
        if tagged:
            document["kind"] = kind
        with pytest.raises(WireError) as raised:
            wire.check(document, kind)
        assert raised.value.field == "schema_version" and raised.value.kind == kind


@pytest.mark.parametrize("kind", sorted(SAMPLES))
@pytest.mark.parametrize("version", [0, 2, -1, 10**9])
def test_unknown_version_is_refused_tagged_and_untagged(kind, version):
    for tagged in (False, True):
        document = SAMPLES[kind]() | {"schema_version": version}
        if tagged:
            document["kind"] = kind
        with pytest.raises(WireError, match=f"unsupported version {version}") as raised:
            wire.check(document, kind)
        assert raised.value.version == version


@pytest.mark.parametrize("kind", sorted(SAMPLES))
def test_missing_version_is_refused(kind):
    document = SAMPLES[kind]()
    del document["schema_version"]
    with pytest.raises(WireError, match="field schema_version: required"):
        wire.check(document, kind)


def test_the_error_text_names_a_version_only_when_the_document_declares_one():
    """A document that could not be read has no version, and no placeholder stands in for it."""
    with pytest.raises(WireError) as raised:
        wire.parse("{", "shard")
    assert str(raised.value) == f"shard: field <document>: {raised.value.reason}"
    assert raised.value.reason.startswith("not JSON: ")
    assert raised.value.version is None
    document = scores()
    del document["schema_version"]
    with pytest.raises(WireError) as missing:
        wire.check(document, "score_batch")
    assert "(version" not in str(missing.value)
    assert str(missing.value).startswith("score_batch: field schema_version: required")
    with pytest.raises(WireError) as stated:
        wire.check(scores() | {"schema_version": 7}, "score_batch")
    assert str(stated.value).startswith("score_batch (version 7): field schema_version: ")


def test_required_member_and_member_type_errors_name_the_field():
    document = scores()
    document["outcomes"][0]["measurements"] = []
    with pytest.raises(
        WireError,
        match=r"score_batch \(version 1\): field "
        r"outcomes\[0\]\.measurements: expected dict, found list",
    ):
        wire.check(document, "score_batch")
    document = scores()
    del document["outcomes"][0]["parent_id"]
    with pytest.raises(WireError, match=r"outcomes\[0\]\.parent_id: required member"):
        wire.check(document, "score_batch")
    document = envelope()
    document["results"][0]["artifacts"][0]["sha256"] = 5
    with pytest.raises(WireError, match=r"results\[0\]\.artifacts\[0\]\.sha256: expected str"):
        wire.check(document, "worker_result")
    document = envelope()
    document["results"][0]["state"] = ["complete"]
    with pytest.raises(WireError, match=r"results\[0\]\.state: expected str, found list"):
        wire.check(document, "worker_result")
    document = staged()
    document["members"]["p"]["role"] = None
    with pytest.raises(WireError, match=r"members\.p\.role: expected str, found null"):
        wire.check(document, "staged_parents")
    document = summary()
    document["total"] = True
    with pytest.raises(WireError, match="field total: expected int, found bool"):
        wire.check(document, "observation_summary")
    document = summary()
    document["observations"][0]["value"] = True
    with pytest.raises(WireError, match=r"observations\[0\]\.value: expected number"):
        wire.check(document, "observation_summary")
    document = summary()
    document["observations"][0]["value"] = float("nan")
    with pytest.raises(WireError, match=r"observations\[0\]\.value"):
        wire.check(document, "observation_summary")
    with pytest.raises(WireError, match="expected an object, found list"):
        wire.check([], "score_batch")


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
            '{"schema_version": 1, "molecule": {}, "total": 0, "observed": 0, '
            '"observations": [{"role": "r", "instances": [], "value": 1' + "0" * 400 + "}]}",
            "observation_summary",
        )


def test_integers_within_the_float_range_remain_numbers():
    document = summary()
    document["observations"][0]["value"] = 10**300
    assert wire.check(document, "observation_summary").version == 1


def test_nested_rows_refuse_unexpected_members():
    document = envelope()
    document["results"][0]["artifacts"][0]["extra"] = 1
    with pytest.raises(WireError, match=r"results\[0\]\.artifacts\[0\]\.extra: unexpected"):
        wire.check(document, "worker_result")


MIXED = {
    # the tag and version of one kind with the members of another
    "score_batch": [("members", {"p": artifact()}), ("results", [])],
    "staged_parents": [("outcomes", []), ("results", [])],
    "worker_result": [("members", []), ("outcomes", [])],
    "shard": [("results", []), ("outcomes", [])],
    "observation_summary": [("outcomes", []), ("results", [])],
    "result_manifest": [("results", []), ("outcomes", [])],
}


@pytest.mark.parametrize("kind", sorted(MIXED))
def test_a_tagged_document_refuses_members_another_kind_declares(kind):
    for name, value in MIXED[kind]:
        document = wire.tag(SAMPLES[kind](), kind) | {name: value}
        with pytest.raises(WireError, match=f"field {name}: member of") as raised:
            wire.check(document, kind)
        assert raised.value.kind == kind


#: Values a consumer might have stored under an extension name: none is a valid member of
#: the kind that declares the name.
EXTENSIONS = ["legacy", 3, {"assay_id": "example-1"}, ["note"], None]


def foreign_names(kind):
    names = {name for doc in wire.DOCUMENTS for name in wire.KINDS[doc].fields}
    return sorted(names - set(wire.KINDS[kind].fields))


@pytest.mark.parametrize("kind", sorted(SAMPLES))
def test_an_untagged_document_keeps_an_extension_member_another_kind_declares(kind):
    legacy = SAMPLES[kind]()
    for name in foreign_names(kind):
        for value in EXTENSIONS:
            document = legacy | {name: value}
            assert wire.check(document, kind) == wire.Wire(kind, 1, False), (name, value)
            assert wire.loads(json.dumps(document), kind) == document


def test_an_untagged_document_keeps_the_members_a_historical_reader_ignored():
    # The reviewer's case: a registered ColabFold shard whose top level carries `metadata`.
    document = shard() | {"metadata": {"assay_id": "example-1"}}
    assert wire.check(document, "shard") == wire.Wire("shard", 1, False)
    # An empty collection under the name of another kind's required member is no content.
    assert wire.check(scores() | {"members": {}}, "score_batch").kind == "score_batch"
    assert wire.check(staged() | {"outcomes": []}, "staged_parents").kind == "staged_parents"
    assert wire.check(shard() | {"outcomes": [], "measurements": []}, "shard").tagged is False


def worker_members():
    return {k: v for k, v in envelope().items() if k not in ("schema_version", "shard_id")}


def shard_members():
    return {k: v for k, v in shard().items() if k not in ("schema_version", "shard_id")}


AMBIGUOUS = {
    # a document that holds every required member of two kinds, not a stray name
    "shard+worker_result": ("shard", shard() | worker_members(), "protocol_id"),
    "worker_result+shard": ("worker_result", envelope() | shard_members(), "tool"),
    "score_batch+staged_parents": ("score_batch", scores() | staged(), "members"),
    "staged_parents+score_batch": ("staged_parents", staged() | scores(), "outcomes"),
    "observation_summary+score_batch": (
        "observation_summary",
        summary() | {"outcomes": scores()["outcomes"]},
        "outcomes",
    ),
    "shard+result_manifest": (
        "shard",
        shard() | manifest() | {"metadata": {"depths": [1]}, "members": shard()["members"]},
        "member_id",
    ),
}


@pytest.mark.parametrize("label", sorted(AMBIGUOUS))
def test_an_untagged_document_with_the_required_members_of_two_kinds_is_refused(label):
    kind, document, member = AMBIGUOUS[label]
    with pytest.raises(WireError, match=f"field {member}: member of .*, not of {kind}") as raised:
        wire.check(document, kind)
    assert raised.value.kind == kind
    assert "required members of" in str(raised.value)
    # Each half alone is a plain document of its own kind.
    assert wire.check(SAMPLES[kind](), kind).kind == kind


def test_extension_members_do_not_relax_the_tag_the_version_or_duplicates():
    extension = {"metadata": {"assay_id": "example-1"}}
    for change, field in (
        ({"schema_version": True}, "schema_version"),
        ({"schema_version": 2}, "schema_version"),
        ({"schema_version": "1"}, "schema_version"),
        ({"kind": "worker_result"}, "kind"),
        ({"kind": "unknown"}, "kind"),
        ({"kind": "shard", "schema_version": 2}, "schema_version"),
    ):
        with pytest.raises(WireError) as raised:
            wire.check(shard() | extension | change, "shard")
        assert raised.value.field == field, change
    text = json.dumps(shard() | extension)
    with pytest.raises(WireError, match="field metadata: duplicate member"):
        wire.loads(text.replace('"metadata"', '"metadata": {}, "metadata"'), "shard")
    document = shard() | extension
    document["members"][0]["member_id"] = 5
    with pytest.raises(WireError, match=r"members\[0\]\.member_id"):
        wire.check(document, "shard")


def test_a_document_of_one_kind_read_as_another_names_the_missing_field():
    with pytest.raises(WireError, match="field members: member of shard, staged_parents"):
        wire.check(staged(), "score_batch")
    with pytest.raises(WireError, match="field outcomes: member of score_batch"):
        wire.check(scores(), "staged_parents")
    only_version = {"schema_version": 1}
    with pytest.raises(WireError, match="field outcomes: required member is missing"):
        wire.check(only_version, "score_batch")
    with pytest.raises(WireError, match="field shard_id: member of shard, worker_result"):
        wire.check(shard(), "staged_parents")
    with pytest.raises(WireError, match="field members: expected dict, found list"):
        wire.check({"schema_version": 1, "members": []}, "staged_parents")
    with pytest.raises(WireError):
        wire.check(wire.tag(scores(), "score_batch"), "staged_parents")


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
    document["members"].append({"member_id": "m"})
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


def test_tag_and_follow_keep_members_and_only_follow_a_tagged_source():
    legacy = scores()
    explicit = wire.tag(legacy, "score_batch")
    assert {k: v for k, v in explicit.items() if k != "kind"} == legacy
    assert wire.tag(explicit, "score_batch") == explicit
    assert wire.follow(shard(), envelope(), "worker_result") == envelope()
    tagged_shard = wire.tag(shard(), "shard")
    assert wire.follow(tagged_shard, envelope(), "worker_result")["kind"] == "worker_result"
    with pytest.raises(ValueError):
        wire.tag(legacy, "artifact")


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


def test_a_reader_can_lead_tag_and_version_errors_with_its_own_sentence():
    document = scores() | {"schema_version": 2}
    with pytest.raises(WireError) as raised:
        wire.check(document, "score_batch", refusal="Unsupported score manifest schema")
    assert str(raised.value) == (
        "score_batch (version 2): field schema_version: "
        "Unsupported score manifest schema (unsupported version 2)"
    )
    with pytest.raises(WireError, match=r"field kind: Unknown thing \(document is tagged"):
        wire.check(scores() | {"kind": "shard"}, "score_batch", refusal="Unknown thing")
    # Member and type errors are not rephrased.
    with pytest.raises(WireError, match="expected list"):
        wire.loads(json.dumps(scores() | {"outcomes": {}}), "score_batch", refusal="Unknown thing")


def test_documents_built_in_memory_may_hold_tuples():
    document = envelope()
    document["results"] = tuple(document["results"])
    document["results"][0]["artifacts"] = tuple(document["results"][0]["artifacts"])
    assert wire.check(document, "worker_result").version == 1
    with pytest.raises(WireError, match=r"results\[1\]\.member_id: duplicate"):
        wire.check(
            document | {"results": document["results"] + document["results"]}, "worker_result"
        )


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
            '{"schema_version": 1, "molecule": {}, "total": 0, "observed": 0, '
            '"observations": [{"role": "r", "instances": [], "value": ' + "1" * 5000 + "}]}",
            "observation_summary",
        )
    # Every refusal is the wire error of the kind, so a reader catches one exception type.
    for bad in (b"\xff", "[" * 100_000, "1" * 5000, "{"):
        with pytest.raises(WireError) as raised:
            wire.loads(bad, "score_batch")
        assert raised.value.kind == "score_batch" and raised.value.field == "<document>"


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity"])
def test_a_legacy_non_finite_literal_in_a_free_form_member_still_reads(literal):
    # Writers once used json.dumps with allow_nan, so archived documents hold these literals.
    text = json.dumps(envelope()).replace(
        '"metadata": {}', '"metadata": {"score": ' + literal + "}"
    )
    row = wire.loads(text, "worker_result")["results"][0]
    assert (
        row["metadata"]["score"] != row["metadata"]["score"]
        or abs(row["metadata"]["score"]) > 1e300
    )
    text = json.dumps(scores()).replace(
        '"parameters": {}', '"parameters": {"cutoff": ' + literal + "}"
    )
    assert wire.loads(text, "score_batch")["outcomes"][0]["parameters"]["cutoff"] is not None
    text = json.dumps(shard()).replace('"fp32"', literal)
    assert wire.loads(text, "shard")["protocol"]["dtype"] is not None
    text = json.dumps(manifest()).replace('"protocol": {}', '"protocol": {"w": ' + literal + "}")
    wire.loads(text, "result_manifest")


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity", "1e999"])
def test_a_declared_numeric_field_stays_finite(literal):
    text = json.dumps(summary()).replace('"value": null', '"value": ' + literal)
    with pytest.raises(WireError, match=r"observations\[0\]\.value: expected number"):
        wire.loads(text, "observation_summary")
    text = json.dumps(measurements()).replace('"value": 0.5', '"value": ' + literal)
    with pytest.raises(WireError, match=r"measurements\[0\]\.value: expected number"):
        wire.loads(text, "measurement_set")
    for field in ("schema_version", "total"):
        text = json.dumps(summary()).replace(f'"{field}": 1', f'"{field}": {literal}')
        with pytest.raises(WireError):
            wire.loads(text, "observation_summary")

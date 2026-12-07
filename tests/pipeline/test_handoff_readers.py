"""The document readers of the handoff raise ValueError for a malformed document, and only that."""

import copy
import dataclasses
import json

import pytest

from protrelay.contracts import Artifact, ToolResult
from protrelay.pipeline import select_artifact
from protrelay.pipeline.handoff import backbone_input, read_placeholder_receipt, structure_lineage
from protrelay.tools.sequence import ligandmpnn

NESTED = 50_000


def deep(depth=NESTED):
    return "[" * depth + "]" * depth


def record_document(tmp_path, producers):
    result = producers.boltzgen(replaced=False)
    selected = select_artifact(result, role="native_structure")
    ligandmpnn.prepare(
        {
            **backbone_input(selected, tool="boltzgen"),
            "seed": 1,
            "chains_to_design": ["A"],
            "structure": {"chain_map": {"TT": "T"}},
            "runtime": {"source_dir": str(tmp_path / "s"), "assets": {"checkpoint": {"path": "w"}}},
        },
        tmp_path / "lm",
    )
    return result, json.loads(tmp_path.joinpath("lm", "structure_conversion.json").read_text())


def edited(data, *path, value):
    data = copy.deepcopy(data)
    node = data
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    return data


MALFORMED = [
    ("conversion", ("conversion",), []),
    ("conversion", ("conversion",), "text"),
    ("conversion", ("conversion",), None),
    ("numbering", ("conversion", "numbering"), 5),
    ("numbering row", ("conversion", "numbering"), [3]),
    ("chain map", ("conversion", "chain_map"), 5),
    ("chain sequences", ("conversion", "chain_sequences"), [5]),
    ("source", ("source",), []),
    ("output", ("output",), "x"),
    ("flags", ("flags",), 5),
    ("version", ("schema_version",), True),
    ("version", ("schema_version",), 1.0),
    ("conversion version", ("conversion", "schema_version"), True),
]


@pytest.mark.parametrize(("name", "path", "value"), MALFORMED)
def test_read_conversion_names_a_malformed_record_with_value_error(
    tmp_path, producers, name, path, value
):
    _, data = record_document(tmp_path, producers)
    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps(edited(data, *path, value=value)))
    with pytest.raises(ValueError):
        ligandmpnn.read_conversion(broken)


def test_read_conversion_refuses_deeply_nested_json_and_odd_files(tmp_path):
    broken = tmp_path / "broken.json"
    for text in (deep(), '{"kind":' + deep() + "}", "", "[]", "null", "\ufeff{}"):
        broken.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match="Unreadable|Malformed|Not a structure handoff"):
            ligandmpnn.read_conversion(broken)
    broken.write_bytes(b"\xff\xfe")
    with pytest.raises(ValueError, match="Unreadable"):
        ligandmpnn.read_conversion(broken)


def receipt(tmp_path, **changes):
    document = {
        "schema_version": 1,
        "native_format": "pxdesign-xpb-backbone",
        "native_structure": {"sha256": "a" * 64},
        "prepared_structure": {"sha256": "b" * 64},
        "replacement": {"source_resname": "xpb", "placeholder_resname": "GLY"},
        "residues": [{"author_chain": "A", "author_residue": "1"}],
    }
    path = tmp_path / "placeholder.json"
    path.write_text(json.dumps({**document, **changes}))
    return path


def test_the_receipt_reader_accepts_a_good_receipt(tmp_path):
    trace = read_placeholder_receipt(receipt(tmp_path))
    assert (trace.producer, trace.replaced, trace.replacement) == ("pxdesign", "xpb", "GLY")


@pytest.mark.parametrize(
    "changes",
    [
        {"native_format": []},
        {"native_format": {}},
        {"native_format": None},
        {"schema_version": True},
        {"schema_version": 1.0},
        {"schema_version": [1]},
        {"native_structure": []},
        {"replacement": 5},
        {"residues": 5},
        {"residues": [5]},
        {"residues": [{"author_chain": []}]},
    ],
)
def test_the_receipt_reader_refuses_a_malformed_receipt_with_value_error(tmp_path, changes):
    with pytest.raises(ValueError):
        read_placeholder_receipt(receipt(tmp_path, **changes))


NUMERIC_RECEIPTS = [
    {"native_structure": {"sha256": 12}},
    {"prepared_structure": {"sha256": 12}},
    {"native_structure": {"sha256": None}},
    {"replacement": {"source_resname": 5, "placeholder_resname": "GLY"}},
    {"replacement": {"source_resname": "xpb", "placeholder_resname": 5}},
    {"residues": [{"author_chain": "A", "author_residue": 1}]},
    {"residues": [{"author_chain": 1, "author_residue": "1"}]},
]


@pytest.mark.parametrize("changes", NUMERIC_RECEIPTS)
@pytest.mark.parametrize("files", ["none", "native", "placeholder"])
def test_a_receipt_whose_digests_names_or_residues_are_not_text_is_refused(
    tmp_path, changes, files
):
    # also when neither file is passed, so that the digests are never compared with a file
    path = receipt(tmp_path, **changes)
    wanted = {"none": {}, "native": {"native": path}, "placeholder": {"placeholder": path}}[files]
    with pytest.raises(ValueError, match="must be text"):
        read_placeholder_receipt(path, **wanted)


def test_the_receipt_digests_are_text_in_a_returned_trace(tmp_path):
    trace = read_placeholder_receipt(receipt(tmp_path))
    assert (trace.native_sha256, trace.placeholder_sha256) == ("a" * 64, "b" * 64)
    assert (trace.replaced, trace.replacement, trace.residues) == ("xpb", "GLY", (("A", "1"),))
    assert all(isinstance(v, str) for v in (trace.native_sha256, trace.placeholder_sha256))


def test_the_receipt_reader_refuses_deeply_nested_and_odd_files(tmp_path):
    path = tmp_path / "placeholder.json"
    for text in (deep(), '{"schema_version":' + deep() + "}", "", "[]", "null"):
        path.write_text(text)
        with pytest.raises(ValueError, match="Unreadable|not a version 1"):
            read_placeholder_receipt(path)
    path.write_bytes(b"\xff\xfe")
    with pytest.raises(ValueError, match="Unreadable"):
        read_placeholder_receipt(path)


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("source", "role", None),
        ("source", "mode", ["raw_native"]),
        ("source", "sha256", 5),
        ("output", "sha256", None),
        ("policies", "model", 1),
        ("policies", "altloc", {}),
    ],
)
def test_structure_lineage_refuses_a_record_with_malformed_fields_with_value_error(
    tmp_path, producers, section, key, value
):
    result, _ = record_document(tmp_path, producers)
    record = ligandmpnn.read_conversion(tmp_path / "lm" / "structure_conversion.json")
    assert structure_lineage(result, record).source_role == "native_structure"
    broken = copy.deepcopy(getattr(record, section))
    broken[key] = value
    changed = dataclasses.replace(record, **{section: broken})
    with pytest.raises(ValueError):
        structure_lineage(result, changed)


def test_structure_lineage_refuses_what_is_not_a_record_or_a_result(tmp_path, producers):
    result, _ = record_document(tmp_path, producers)
    record = ligandmpnn.read_conversion(tmp_path / "lm" / "structure_conversion.json")
    for bad in (None, {}, "record", record.to_dict()):
        with pytest.raises(ValueError, match="conversion record"):
            structure_lineage(result, bad)
    empty = ToolResult("m", "boltzgen", "complete", (Artifact("x", "/none", "0" * 64),))
    with pytest.raises(ValueError):
        structure_lineage(empty, record)

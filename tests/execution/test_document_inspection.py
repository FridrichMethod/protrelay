"""A bound settings document is parsed and bounded the way the adapter reads it, in every entry.

Fixture evidence only: nothing here starts a native process. Every case enters through the
public registration, identity, preflight or worker-check entries of a validated shard, and the
four entries must agree on whether the shard is accepted.
"""

import itertools
import json
from pathlib import Path

import pytest

from protrelay.contracts import file_digest
from protrelay.execution import Coordinator, preflight, task_identity
from protrelay.execution import protocol as protocol_module
from protrelay.execution.protocol import check_bound_spec, input_evidence

ATOM = "ATOM      1  CA  GLY A   1       1.000   2.000   3.000  1.00 10.00           C\nEND\n"


def declared(role, path):
    return {"role": role, "path": str(path), "sha256": file_digest(Path(path))}


def shard_of(tool, spec, inputs):
    return {
        "schema_version": 1,
        "execution_mode": "validated",
        "tool": tool,
        "shard_id": "inspect",
        "members": [{"member_id": "m", "spec": spec}],
        "protocol": {"dtype": "bf16"},
        "inputs": inputs,
        "timeout": 1,
        "requirements": {"size": 1, "stageable_sites": ["local"]},
        "output_dir": "/scratch/out",
    }


_registrations = itertools.count()


def outcomes(shard, tmp_path):
    """``{entry: None | refusal text}`` for the identity, registration, preflight and worker."""
    result = {}

    def attempt(name, call):
        try:
            call()
            result[name] = None
        except ValueError as error:
            result[name] = str(error)

    attempt("identity", lambda: task_identity(shard))
    attempt(
        "register", lambda: Coordinator(tmp_path / f"{next(_registrations)}.sqlite").register(shard)
    )
    refused = [d.message for d in preflight(shard) if d.severity == "error"]
    result["preflight"] = refused[0] if refused else None
    staged = {i["role"]: i["path"] for i in shard["inputs"]}
    spec = shard["members"][0]["spec"]
    attempt("worker", lambda: check_bound_spec(shard["tool"], spec, staged))
    return result


@pytest.fixture
def bindcraft(tmp_path):
    target = tmp_path / "target.pdb"
    target.write_text(ATOM)
    native = tmp_path / "native.json"

    def write(text, name="native.json"):
        path = tmp_path / name
        path.write_text(text if isinstance(text, str) else json.dumps(text))
        return path

    def shard(path, bound=True):
        spec = {"native": {"$artifact": "native"}, "member_id": "m", "seed": 1}
        inputs = [declared("native", path)] + ([declared("target", target)] if bound else [])
        return shard_of("bindcraft2", spec, inputs)

    native = write({"max_trajectories": 1, "targets": [{"target_path": str(target)}]})
    return tmp_path, target, native, write, shard


def agree(found, accepted):
    refusals = {k: v for k, v in found.items() if v is not None}
    if accepted:
        assert not refusals, refusals
    else:
        assert set(refusals) == set(found), found


# -- Size ---------------------------------------------------------------------------------------


def test_a_large_document_is_accepted_or_refused_alike_by_every_entry(bindcraft, monkeypatch):
    root, target, _, write, shard = bindcraft
    padding = "x" * (2 << 20)
    big = write(
        {"max_trajectories": 1, "note": padding, "targets": [{"target_path": str(target)}]},
        "big.json",
    )
    assert big.stat().st_size > 1 << 20
    document = shard(big)
    # A real contract is far larger than 1 MiB (RFD4: about 2 KB per residue), so the bound
    # admits it, inspects it and reads the file it names.
    agree(outcomes(document, root), accepted=True)
    rows = [r for r in input_evidence(document)["slots"] if r.get("document") == "native"]
    assert [(r["role"], r["state"]) for r in rows] == [("target", "bound")]
    # Past the hard bound the document is refused where it is read: the same reason everywhere.
    monkeypatch.setattr(protocol_module, "MAX_DOCUMENT_BYTES", 1 << 20)
    found = outcomes(document, root)
    agree(found, accepted=False)
    assert all("too_large" in text for text in found.values()), found


def bomb(path, levels):
    """A YAML alias bomb: every level lists the one before it nine times, in 100 bytes."""
    lines = ["entities:", "  - protein: {id: B, sequence: AGT}", "x-bomb:", "  - &a0 [x, x, x, x]"]
    for level in range(1, levels):
        lines.append(f"  - &a{level} [" + ", ".join([f"*a{level - 1}"] * 9) + "]")
    path.write_text("\n".join(lines) + "\n")
    return path


def shared_design(tmp_path, count):
    """A BoltzGen design whose ``count`` entities are one node: each lists ``count`` specifications.

    The 24 KB text of 2000 aliases makes 2000 x 2000 places that name a file.
    """
    target = tmp_path / "t.cif"
    target.write_text("data_t\n#\n")
    spec = tmp_path / "spec.yaml"
    spec.write_text(f"path: {target}\ninclude: all\n")
    listing = ", ".join([f"&p '{spec}'"] + ["*p"] * (count - 1))
    entities = f"  - &e {{file: {{path: [{listing}], include: all}}}}\n" + "  - *e\n" * (count - 1)
    document = tmp_path / "design.yaml"
    document.write_text("entities:\n" + entities)
    return shard_of(
        "boltzgen",
        {"native": {"$artifact": "design"}, "member_id": "m", "seed": 1},
        [declared("design", document), declared("spec", spec), declared("target", target)],
    )


def test_a_node_that_aliases_share_is_reported_once_at_the_first_place(tmp_path):
    document = shared_design(tmp_path, 40)
    agree(outcomes(document, tmp_path), accepted=True)
    rows = [r for r in input_evidence(document)["slots"] if r.get("document") == "design"]
    assert [r["field"] for r in rows] == [f"native.entities[0].file.path[{i}]" for i in range(40)]
    assert {r["role"] for r in rows} == {"spec"}
    included = [r for r in input_evidence(document)["slots"] if r.get("document") == "spec"]
    assert len(included) == 40
    assert {r["role"] for r in included} == {"target"}


@pytest.mark.parametrize("entry", ["identity", "preflight", "evidence", "worker"])
def test_the_work_on_a_shared_document_grows_with_its_nodes_not_its_places(
    tmp_path, monkeypatch, entry
):
    """Count the locator lookups: N aliased entities x N names would be N squared of them."""
    lookups = []
    real = protocol_module._Declared.owners

    def counted(self, value):
        lookups.append(value)
        return real(self, value)

    monkeypatch.setattr(protocol_module._Declared, "owners", counted)
    totals = {}
    for count in (50, 100, 200):
        directory = tmp_path / f"n{count}"
        directory.mkdir()
        document = shared_design(directory, count)
        lookups.clear()
        if entry == "identity":
            task_identity(document)
        elif entry == "preflight":
            preflight(document)
        elif entry == "evidence":
            input_evidence(document)
        else:
            staged = {i["role"]: i["path"] for i in document["inputs"]}
            check_bound_spec("boltzgen", document["members"][0]["spec"], staged)
        totals[count] = len(lookups)
    assert all(total <= 8 * count for count, total in totals.items()), totals
    assert totals[200] <= 5 * totals[50], totals


def test_an_alias_bomb_is_inspected_with_work_in_its_nodes_not_its_places(tmp_path, monkeypatch):
    """Count the strings judged: 4 x 9**(levels - 1) places hold one of the bomb's four strings."""
    judged = []
    owners, looks = protocol_module._Declared.owners, protocol_module._looks_like_path

    def counted_owners(self, value):
        judged.append(value)
        return owners(self, value)

    def counted_looks(text):
        judged.append(text)
        return looks(text)

    monkeypatch.setattr(protocol_module._Declared, "owners", counted_owners)
    monkeypatch.setattr(protocol_module, "_looks_like_path", counted_looks)
    totals = {}
    for levels in (3, 5, 7):
        document = bomb(tmp_path / f"bomb{levels}.yaml", levels)
        assert document.stat().st_size < 500
        spec = {"native": {"$artifact": "design"}, "member_id": "m", "seed": 1}
        shard = shard_of("boltzgen", spec, [declared("design", document)])
        judged.clear()
        agree(outcomes(shard, tmp_path), accepted=True)
        assert listed(shard) == []
        totals[levels] = len(judged)
    # Every entry judges the strings of the one shared list once, whatever depth the aliases nest.
    assert totals[7] == totals[3] == totals[5], totals
    assert totals[7] < 200, totals


def test_a_string_reached_through_an_alias_is_listed_once_at_its_first_location(tmp_path):
    document = tmp_path / "shared.yaml"
    document.write_text(
        "entities:\n  - protein: {id: B, sequence: AGT}\n"
        "first: &shared [see paper.txt, {deeper: notes/other.txt}]\n"
        "second: *shared\n"
        "third: [*shared, *shared]\n"
    )
    spec = {"native": {"$artifact": "design"}, "member_id": "m", "seed": 1}
    shard = shard_of("boltzgen", spec, [declared("design", document)])
    agree(outcomes(shard, tmp_path), accepted=True)
    assert [(r["field"], r["named"]) for r in listed(shard)] == [
        ("native.first[0]", "see paper.txt"),
        ("native.first[1].deeper", "notes/other.txt"),
    ]


def test_the_bound_covers_a_real_rfd4_contract():
    assert protocol_module.MAX_DOCUMENT_BYTES >= 16 << 20


# -- Artifact references --------------------------------------------------------------------------


@pytest.mark.parametrize("role", [["native"], {"a": 1}, [], {}, 1, None])
def test_a_reference_to_a_role_that_is_no_name_is_an_undeclared_role_in_every_entry(
    bindcraft, role
):
    root, _, native, _, _ = bindcraft
    spec = {"native": {"$artifact": role}, "member_id": "m", "seed": 1}
    document = shard_of("bindcraft2", spec, [declared("native", native)])
    found = outcomes(document, root)
    agree(found, accepted=False)
    assert all(
        text.startswith("Undeclared artifact role") and "native" in text for text in found.values()
    ), found
    with pytest.raises(ValueError, match="Undeclared artifact role"):
        input_evidence(document)
    assert f"Undeclared artifact role {role!r} at members[0]" in found["identity"]
    assert "declared roles: ['native']" in found["worker"]


@pytest.mark.parametrize("role", [["native"], {"a": 1}])
def test_a_legacy_shard_with_such_a_reference_is_refused_where_it_is_hashed(bindcraft, role):
    root, _, native, _, _ = bindcraft
    spec = {"native": {"$artifact": role}, "member_id": "m", "seed": 1}
    document = shard_of("bindcraft2", spec, [declared("native", native)])
    del document["execution_mode"]
    for entry in (
        task_identity,
        lambda s: Coordinator(root / "legacy.sqlite").register(s),
    ):
        with pytest.raises(ValueError, match="Undeclared artifact role"):
            entry(document)
    # Evidence and preflight do not fail on the role: the slot is not bound to an input.
    assert [r["state"] for r in input_evidence(document)["slots"]] == ["inline"]
    assert [d.severity for d in preflight(document) if d.severity == "error"] == []


# -- Parsing ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "text"),
    [
        # Valid JSON that YAML refuses (a tab indent), read by the adapter with json.load.
        ("tab.json", '{\n\t"max_trajectories": 1,\n\t"targets": [{"target_path": "%s"}]\n}'),
        ("noext", '{\n\t"max_trajectories": 1,\n\t"targets": [{"target_path": "%s"}]\n}'),
    ],
)
def test_a_document_is_parsed_as_json_whatever_its_suffix(bindcraft, name, text):
    root, _, _, write, shard = bindcraft
    other = root / "other.pdb"
    other.write_text(ATOM + "TER\n")
    path = write(text % other, name)
    document = shard(path)
    # The document names a file no input declares: every entry sees it, not only the worker.
    found = outcomes(document, root)
    agree(found, accepted=False)
    assert all("Unbound scientific file input" in text for text in found.values()), found
    # Declared, the same shard is accepted everywhere.
    document["inputs"].append(declared("other", other))
    agree(outcomes(document, root), accepted=True)


def test_a_document_that_is_not_json_is_unparseable_in_every_entry(bindcraft):
    root, _, _, write, shard = bindcraft
    # YAML is no document of an adapter that reads json.
    path = write("max_trajectories: 1\ntargets: []\n", "native.yaml")
    found = outcomes(shard(path, bound=False), root)
    agree(found, accepted=False)
    assert all("unparseable" in text and "native" in text for text in found.values()), found


def test_a_deeply_nested_document_is_unparseable_not_a_crash(bindcraft):
    root, _, _, write, shard = bindcraft
    path = write("[" * 100000 + "]" * 100000, "deep.json")
    found = outcomes(shard(path, bound=False), root)
    agree(found, accepted=False)
    assert all("unparseable" in text for text in found.values()), found
    # The evidence entry refuses with the same located error.
    with pytest.raises(ValueError, match="unparseable"):
        input_evidence(shard(path, bound=False))


def test_a_nul_byte_in_a_named_path_is_refused_with_its_location(bindcraft):
    root, _, _, write, shard = bindcraft
    path = write({"targets": [{"target_path": "/tmp/a\u0000b.pdb"}]}, "nul.json")
    found = outcomes(shard(path, bound=False), root)
    agree(found, accepted=False)
    assert all("Unbound scientific file input" in text for text in found.values()), found
    assert not any("embedded null" in text for text in found.values())
    assert all("targets[0].target_path" in text for k, text in found.items() if k != "worker")


def test_a_document_the_host_cannot_read_is_still_declared_only(bindcraft):
    root, _, native, _, shard = bindcraft
    document = shard(native)
    document["inputs"][0]["path"] = str(root / "elsewhere" / "native.json")
    # Absent files are the one host-dependent outcome; the worker's host must hold them.
    found = outcomes(document, root)
    assert found["identity"] is None and found["register"] is None and found["preflight"] is None
    assert "absent" in found["worker"]


# What each adapter reads a document with: text mode, so a byte-order mark or another encoding
# is no document; json.load for BindCraft2, PXDesign, RFD4 and BioEmu2, yaml.safe_load for
# BoltzGen. BindCraft2, PXDesign and RFD4 write the document out again with allow_nan=False.
REFUSED_JSON = {
    "bom": b'\xef\xbb\xbf{"max_trajectories": 1}',
    "utf16": '{"max_trajectories": 1}'.encode("utf-16"),
    "scalar": b"1",
    "null": b"null",
    "array": b"[1]",
    "nan": b'{"max_trajectories": 1, "x": NaN}',
    "infinity": b'{"max_trajectories": 1, "x": [-Infinity]}',
    "overflow": b'{"max_trajectories": 1, "x": 1e999}',
}


def adapter_reads_json(path, scratch):
    """Whether BindCraft2 preparation reads ``path`` and writes its settings out again."""
    from protrelay.tools.design._products import document, write_json

    try:
        write_json(scratch / "settings.json", dict(document(path)))
    except (ValueError, TypeError):
        return False
    finally:
        (scratch / "settings.json").unlink(missing_ok=True)
    return True


@pytest.mark.parametrize("name", sorted(REFUSED_JSON))
def test_a_json_document_the_adapter_cannot_read_is_unparseable_in_every_entry(bindcraft, name):
    root, _, _, _, shard = bindcraft
    path = root / f"{name}.json"
    path.write_bytes(REFUSED_JSON[name])
    assert not adapter_reads_json(path, root)
    found = outcomes(shard(path, bound=False), root)
    agree(found, accepted=False)
    assert all("unparseable" in text and "'native'" in text for text in found.values()), found
    with pytest.raises(ValueError, match="unparseable"):
        input_evidence(shard(path, bound=False))


@pytest.mark.parametrize(
    "data",
    [b'{"max_trajectories": 1}', b'{"max_trajectories": 1, "x": 1e308, "y": [-1.5e-300]}'],
)
def test_a_json_document_the_adapter_reads_is_accepted_in_every_entry(bindcraft, data):
    root, _, _, _, shard = bindcraft
    path = root / "ok.json"
    path.write_bytes(data)
    assert adapter_reads_json(path, root)
    agree(outcomes(shard(path, bound=False), root), accepted=True)


# The refusal of a non-finite number names the number. The text is part of the refusal that every
# entry reports, whichever way the number is found.
NON_FINITE = {
    b'{"x": NaN}': "the number NaN is not a finite JSON number",
    b'{"x": [1, Infinity]}': "the number Infinity is not a finite JSON number",
    b'{"x": {"y": -Infinity}}': "the number -Infinity is not a finite JSON number",
    b'{"x": 1e999}': "the number 1e999 is out of range for a JSON float",
    b'{"x": [[-1e999]]}': "the number -1e999 is out of range for a JSON float",
    b'{"a": 1.5, "x": [2.5e400, NaN]}': "the number 2.5e400 is out of range for a JSON float",
    b'{"a": NaN, "x": 1e999}': "the number NaN is not a finite JSON number",
}
FINITE = [
    b'{"x": 1.7976931348623157e308, "y": [-1.5e-300, 0.0, -0.0, 1e-999]}',
    b'{"x": "NaN", "y": ["Infinity", "1e999"], "NaN": 1}',
    b'{"x": 12345678901234567890123456789012345678901234567890}',
    b'{"x": [[[[[[[[[[1.5]]]]]]]]]]}',
]


@pytest.mark.parametrize("data", sorted(NON_FINITE))
def test_a_non_finite_number_is_refused_with_the_text_that_names_it(tmp_path, data):
    path = tmp_path / "doc.json"
    path.write_bytes(data)
    content, reason, detail = protocol_module._read_document(path, None, "json", finite=True)
    assert (content, reason, detail) == (None, "unparseable", NON_FINITE[data])


@pytest.mark.parametrize("data", FINITE)
def test_a_finite_json_document_is_read_whole(tmp_path, data):
    path = tmp_path / "doc.json"
    path.write_bytes(data)
    content, reason, detail = protocol_module._read_document(path, None, "json", finite=True)
    assert (reason, detail) == ("", "")
    assert content == json.loads(data)


def test_a_finite_document_is_parsed_without_a_callback_per_number(tmp_path, monkeypatch):
    """The C scanner reads the text with no hook; a hook runs only to name a refused number."""
    calls = []
    real = json.loads

    def spy(text, **hooks):
        calls.append(sorted(hooks))
        return real(text, **hooks)

    monkeypatch.setattr(protocol_module.json, "loads", spy)
    clean = tmp_path / "clean.json"
    clean.write_bytes(json.dumps({"x": [i / 7 for i in range(1000)], "y": {"z": 1e-5}}).encode())
    assert protocol_module._read_document(clean, None, "json", finite=True)[1] == ""
    assert calls == [[]]
    calls.clear()
    broken = tmp_path / "broken.json"
    broken.write_bytes(b'{"x": [0.5, 1e999]}')
    assert protocol_module._read_document(broken, None, "json", finite=True)[1] == "unparseable"
    assert calls == [[], ["parse_constant", "parse_float"]]


# BindCraft2 sets campaign_seed and project_folder itself before it writes the settings out, so
# a non-finite number that the document holds there is replaced, never written. Every other key
# is written, and a non-finite number there is refused as unparseable.
RUNTIME = {
    "source_dir": "/site/source",
    "source_sha": "a" * 40,
    "af_params_dir": "/site/af",
    "mpnn_checkpoint": "/site/mpnn",
    "asset_inventory": {},
}
LITERALS = ("NaN", "Infinity", "-Infinity", "1e999", "-1e999")


def prepared(path, root):
    """The settings that BindCraft2 preparation writes for the document ``path``."""
    from protrelay.tools import adapter

    work = root / f"work-{len(list(root.glob('work-*')))}"
    spec = {"native": str(path), "member_id": "m", "seed": 7, "runtime": RUNTIME}
    adapter("bindcraft2").prepare(spec, work)
    return json.loads((work / "settings.json").read_text())


def native_text(target, *, top="", entry=""):
    """A BindCraft2 settings text; ``top`` and ``entry`` are extra members as JSON text."""
    return f'{{"max_trajectories": 1, "targets": [{{"target_path": "{target}"{entry}}}]{top}}}'


@pytest.mark.parametrize("literal", LITERALS)
def test_a_non_finite_number_in_a_key_the_adapter_overwrites_is_accepted(bindcraft, literal):
    from protrelay.tools.design.bindcraft2._declaration import REPLACED

    root, target, _, write, shard = bindcraft
    for key in REPLACED:
        path = write(native_text(target, top=f', "{key}": {literal}'), f"{key}.json")
        agree(outcomes(shard(path), root), accepted=True)
        assert not isinstance(prepared(path, root)[key], float)


def test_the_declared_overwritten_keys_are_the_keys_that_preparation_replaces(bindcraft):
    from protrelay.tools.design.bindcraft2._declaration import REPLACED

    root, target, _, write, _ = bindcraft
    document = {"max_trajectories": 1, "note": "n", "targets": [{"target_path": str(target)}]}
    document.update({key: "sentinel" for key in REPLACED})
    written = prepared(write(document, "all.json"), root)
    changed = {k for k in {*written, *document} if written.get(k) != document.get(k)}
    assert set(REPLACED) <= changed <= {*REPLACED, "targets"}


@pytest.mark.parametrize("literal", LITERALS)
def test_a_non_finite_number_in_a_key_the_adapter_writes_is_refused(bindcraft, literal):
    root, target, _, write, shard = bindcraft
    for text in (
        native_text(target, top=f', "x": {literal}'),
        native_text(target, entry=f', "name": [{literal}]'),
    ):
        found = outcomes(shard(write(text, "written.json")), root)
        agree(found, accepted=False)
        assert all("unparseable" in message and literal in message for message in found.values())


def test_the_refusal_names_the_first_number_outside_the_overwritten_keys(bindcraft):
    root, target, _, write, shard = bindcraft
    cases = {
        ', "campaign_seed": NaN, "x": 1e999': "the number 1e999 is out of range",
        ', "x": NaN, "campaign_seed": Infinity': "the number NaN is not a finite",
        ', "project_folder": [Infinity], "campaign_seed": 1e999, "y": -Infinity': (
            "the number -Infinity is not a finite"
        ),
        ', "campaign_seed": 1e999, "x": {"campaign_seed": -1e999}': (
            "the number -1e999 is out of range"
        ),
    }
    for top, expected in cases.items():
        found = outcomes(shard(write(native_text(target, top=top), "mixed.json")), root)
        agree(found, accepted=False)
        assert all(expected in message for message in found.values()), (top, found)


def test_a_repeated_key_is_judged_by_the_value_the_adapter_keeps(bindcraft):
    """The adapter reads a repeated key as its last value, so a discarded number is not written."""
    root, target, _, write, shard = bindcraft
    kept = write(native_text(target, top=', "x": NaN, "x": 1.5'), "kept.json")
    assert adapter_reads_json(kept, root)
    agree(outcomes(shard(kept), root), accepted=True)
    # A discarded number that shares the text with a number that is written: the written one is named.
    mixed = native_text(target, top=', "campaign_seed": NaN, "campaign_seed": 3, "x": -Infinity')
    found = outcomes(shard(write(mixed, "mixed2.json")), root)
    agree(found, accepted=False)
    assert all("the number -Infinity is not a finite" in text for text in found.values()), found
    again = native_text(
        target, top=', "campaign_seed": NaN, "campaign_seed": 3, "y": 1e999, "y": 2'
    )
    agree(outcomes(shard(write(again, "again.json")), root), accepted=True)
    both = native_text(target, top=', "campaign_seed": 1e999, "campaign_seed": 2, "x": NaN')
    found = outcomes(shard(write(both, "both.json")), root)
    agree(found, accepted=False)
    assert all("the number NaN is not a finite" in text for text in found.values()), found


def test_a_non_finite_number_in_an_inline_document_stays_refused(bindcraft):
    root, target, _, _, _ = bindcraft
    for key in ("campaign_seed", "project_folder"):
        native = {"max_trajectories": 1, "targets": [{"target_path": str(target)}]}
        native[key] = float("nan")
        spec = {"native": native, "member_id": "m", "seed": 1}
        document = shard_of("bindcraft2", spec, [declared("target", target)])
        agree(outcomes(document, root), accepted=False)


def test_a_pxdesign_document_may_be_an_array_but_not_a_scalar(tmp_path):
    def shard(data):
        path = tmp_path / "px.json"
        path.write_bytes(data)
        spec = {"native": {"$artifact": "native"}, "member_id": "m", "seed": 1}
        return shard_of("pxdesign", spec, [declared("native", path)])

    agree(outcomes(shard(b'[{"name": "t"}]'), tmp_path), accepted=True)
    agree(outcomes(shard(b'{"name": "t"}'), tmp_path), accepted=True)
    for data in (b"1", b'"text"', b"null", b'[{"name": NaN}]', b"\xef\xbb\xbf[]"):
        found = outcomes(shard(data), tmp_path)
        agree(found, accepted=False)
        assert all("unparseable" in text for text in found.values()), (data, found)


def test_a_bioemu2_contract_is_read_as_the_adapter_reads_it(tmp_path):
    """The contract is not written out again, so a non-finite number is not refused."""
    msa, reference = tmp_path / "a.a3m", tmp_path / "ref.pdb"
    msa.write_text(">A\nAGT\n")
    reference.write_text(ATOM)

    def shard(data):
        contract = tmp_path / "contract.json"
        contract.write_bytes(data)
        spec = {
            "msa": {"A": {"$artifact": "msa"}},
            "chemistry_contract": {"$artifact": "contract"},
            "reference_structure": {"$artifact": "reference"},
        }
        inputs = [
            declared("msa", msa),
            declared("contract", contract),
            declared("reference", reference),
        ]
        return shard_of("bioemu2", spec, inputs)

    def refusals(data):
        found = outcomes(shard(data), tmp_path)
        found.pop("preflight")
        return found

    agree(refusals(b'{"atom_order": [1], "x": NaN}'), accepted=True)
    for data in (b"1", b"[]", b'\xef\xbb\xbf{"atom_order": []}', '{"a": 1}'.encode("utf-16")):
        found = refusals(data)
        agree(found, accepted=False)
        assert all("unparseable" in text for text in found.values()), (data, found)


def test_a_boltzgen_document_is_read_as_yaml_text(tmp_path):
    def shard(data):
        path = tmp_path / "design.yaml"
        path.write_bytes(data)
        spec = {"native": {"$artifact": "design"}, "member_id": "m", "seed": 1}
        return shard_of("boltzgen", spec, [declared("design", path)])

    entities = b"entities:\n  - protein: {id: A, sequence: AGT}\n"
    # yaml.safe_load of the text skips a leading byte-order mark, and .nan is a float there.
    agree(outcomes(shard(b"\xef\xbb\xbf" + entities), tmp_path), accepted=True)
    agree(outcomes(shard(entities + b"x: .nan\n"), tmp_path), accepted=True)
    for data in (b"1", b"", b"- a\n- b\n", entities.decode().encode("utf-16"), b"a: [unclosed"):
        found = outcomes(shard(data), tmp_path)
        agree(found, accepted=False)
        assert all("unparseable" in text for text in found.values()), (data, found)


# -- What a document names but no adapter field reads ------------------------------------------


def listed(document):
    return input_evidence(document)["paths_named_inside_bound_documents_not_covered"]


def test_a_string_no_field_reads_is_listed_not_refused(bindcraft):
    root, target, _, write, shard = bindcraft
    path = write(
        {
            "max_trajectories": 1,
            "project_folder": "/scratch/bc2/out",
            "note": "see paper.txt",
            "targets": [{"target_path": str(target)}],
        },
        "info.json",
    )
    document = shard(path)
    agree(outcomes(document, root), accepted=True)
    assert listed(document) == [
        {
            "scope": "members[0]",
            "field": "native.project_folder",
            "reason": "named_not_read",
            "named": "/scratch/bc2/out",
        },
        {
            "scope": "members[0]",
            "field": "native.note",
            "reason": "named_not_read",
            "named": "see paper.txt",
        },
    ]
    (note,) = [d for d in preflight(document) if d.code == "path_named_not_read"]
    assert (note.severity, note.subject) == ("info", "members[0] native")
    assert "native.project_folder" in note.message and "'native'" in note.message
    # The file the adapter does read is bound, and its content still decides the identity.
    before = task_identity(document)
    target.write_text(ATOM.replace("GLY", "ALA"))
    assert task_identity(shard(path)) != before


def test_a_declared_file_named_where_nothing_reads_it_is_listed(bindcraft):
    root, target, _, write, shard = bindcraft
    path = write(
        {"targets": [{"target_path": str(target)}], "reference": str(target)}, "twice.json"
    )
    document = shard(path)
    agree(outcomes(document, root), accepted=True)
    assert [row["field"] for row in listed(document)] == ["native.reference"]


def test_an_artifact_mapping_at_a_read_field_is_bound_or_verified_by_the_document(bindcraft):
    root, target, _, write, shard = bindcraft
    entry = {"role": "t", "path": str(target), "sha256": file_digest(target)}
    path = write({"targets": [{"target_path": entry}]}, "artifact.json")
    declared_target = shard(path)
    agree(outcomes(declared_target, root), accepted=True)
    rows = [r for r in input_evidence(declared_target)["slots"] if r.get("document") == "native"]
    assert [(r["field"], r["state"], r["role"]) for r in rows] == [
        ("native.targets[0].target_path", "bound", "target")
    ]
    # Undeclared, the adapter still verifies the file against the digest in the document, so
    # the bytes the document states are the bytes that run; the evidence says so.
    undeclared = shard(path, bound=False)
    agree(outcomes(undeclared, root), accepted=True)
    (row,) = [r for r in input_evidence(undeclared)["slots"] if r.get("document") == "native"]
    assert (row["state"], row["sha256"]) == ("verified_by_document", entry["sha256"])
    assert "role" not in row
    # A mapping that is no Artifact is refused where it is written.
    bad = write({"targets": [{"target_path": {"path": str(target)}}]}, "bad.json")
    found = outcomes(shard(bad), root)
    agree(found, accepted=False)
    assert all(
        "must be a file path string or a {role, path, sha256} mapping" in t for t in found.values()
    ), found


@pytest.mark.parametrize("value", [None, 3, ["a.pdb", "b.pdb"], {"x": "a.pdb"}])
def test_a_value_that_is_no_path_at_a_read_field_is_refused_where_it_is_written(bindcraft, value):
    root, _, _, write, shard = bindcraft
    path = write({"targets": [{"target_path": value}]}, "odd.json")
    found = outcomes(shard(path, bound=False), root)
    agree(found, accepted=False)
    assert all(
        "targets[0].target_path" in t and "must be a file path string" in t for t in found.values()
    ), found


def test_a_file_a_read_field_names_is_refused_whatever_its_suffix(bindcraft):
    root, _, _, write, shard = bindcraft
    path = write({"targets": [{"target_path": "/data/ref.gro"}]}, "gro.json")
    found = outcomes(shard(path, bound=False), root)
    agree(found, accepted=False)
    assert all("/data/ref.gro" in t and "targets[0].target_path" in t for t in found.values())


def test_boltzgen_reads_a_file_or_a_list_of_files_from_each_entity(tmp_path):
    import yaml

    first, second = tmp_path / "a.cif", tmp_path / "b.cif"
    for path, text in ((first, "data_a\n#\n"), (second, "data_b\n#\n")):
        path.write_text(text)

    def shard(path, inputs):
        spec = {"native": {"$artifact": "doc"}, "runtime": {}, "seed": 1, "member_id": "m"}
        return shard_of("boltzgen", spec, [declared("doc", path), *inputs])

    def document(name, file_path):
        path = tmp_path / name
        path.write_text(
            yaml.safe_dump(
                {
                    "note": "see paper.txt",
                    "entities": [
                        {"protein": {"id": "A", "sequence": "AGT"}},
                        {"file": {"path": file_path, "include": []}},
                    ],
                }
            )
        )
        return path

    one = shard(document("one.yaml", str(first)), [declared("a", first)])
    agree(outcomes(one, tmp_path), accepted=True)
    # The vendor opens every element of a list as a YAML specification (parse_file takes
    # random.choice(path) through yaml.safe_load whatever its suffix), so a list names specifications
    # and each one names its structure; a plain structure file in a list fails in the vendor.
    spec_a, spec_b = tmp_path / "spec_a.yaml", tmp_path / "spec_b.txt"
    for spec, target in ((spec_a, first), (spec_b, second)):
        spec.write_text(yaml.safe_dump({"path": str(target)}))
    listed_files = [str(spec_a), str(spec_b)]
    everything = [declared("sa", spec_a), declared("sb", spec_b)]
    both = shard(
        document("two.yaml", listed_files),
        [*everything, declared("a", first), declared("b", second)],
    )
    agree(outcomes(both, tmp_path), accepted=True)
    rows = [r for r in input_evidence(both)["slots"] if r.get("document") in {"doc", "sa", "sb"}]
    assert sorted((r["document"], r["field"], r["role"]) for r in rows) == [
        ("doc", "native.entities[1].file.path[0]", "sa"),
        ("doc", "native.entities[1].file.path[1]", "sb"),
        ("sa", "native.entities[1].file.path[0]>path", "a"),
        ("sb", "native.entities[1].file.path[1]>path", "b"),
    ]
    second.write_text("data_b\n# changed\n")
    changed = shard(
        document("two.yaml", listed_files),
        [*everything, declared("a", first), declared("b", second)],
    )
    assert task_identity(changed) != task_identity(both)
    # A specification whose structure no input declares is refused at its own index.
    partial = shard(document("two.yaml", listed_files), [*everything, declared("a", first)])
    found = outcomes(partial, tmp_path)
    agree(found, accepted=False)
    assert all("entities[1].file.path[1]>path" in t for t in found.values()), found
    assert [r["field"] for r in listed(both)] == ["native.note"]


def test_pxdesign_reads_the_structure_file_of_each_task(tmp_path):
    target = tmp_path / "t.cif"
    target.write_text("data_t\n#\n")
    native = tmp_path / "native"
    native.write_text(
        json.dumps(
            [
                {"name": "t", "condition": {"structure_file": str(target)}, "hotspot": "A1"},
                {"name": "u", "condition": {"structure_file": str(target)}},
            ]
        )
    )
    spec = {"native": {"$artifact": "doc"}, "seed": 1, "member_id": "m", "binder_length": 5}
    document = shard_of("pxdesign", spec, [declared("doc", native), declared("t", target)])
    agree(outcomes(document, tmp_path), accepted=True)
    rows = [r for r in input_evidence(document)["slots"] if r.get("document") == "doc"]
    assert [r["field"] for r in rows] == [
        "native[0].condition.structure_file",
        "native[1].condition.structure_file",
    ]
    undeclared = shard_of("pxdesign", spec, [declared("doc", native)])
    found = outcomes(undeclared, tmp_path)
    agree(found, accepted=False)
    assert all("native[0].condition.structure_file" in t for t in found.values()), found


def test_an_rfd4_contract_may_name_the_source_at_another_site(tmp_path):
    source = tmp_path / "source.cif"
    source.write_text("data_s\n#\n")
    spec_file = tmp_path / "spec.json"
    spec_file.write_text(json.dumps({"ex": {"input": str(source), "contig": "A1-2"}}))
    contract = tmp_path / "contract.json"
    contract.write_text(
        json.dumps(
            {
                "source_inventory": {
                    "source": {"path": "/siteA/original/source.cif", "sha256": "0" * 64}
                },
                "params": {"required_ccds": []},
            }
        )
    )
    spec = {
        "source_spec": {"$artifact": "spec"},
        "contract": {"$artifact": "contract"},
        "member_id": "m",
        "seed": 1,
    }
    document = shard_of(
        "rfd4",
        spec,
        [declared("spec", spec_file), declared("contract", contract), declared("source", source)],
    )
    agree(outcomes(document, tmp_path), accepted=True)
    assert listed(document) == [
        {
            "scope": "members[0]",
            "field": "contract.source_inventory.source.path",
            "reason": "named_not_read",
            "named": "/siteA/original/source.cif",
        }
    ]


# -- Relative paths ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text", ["target.pdb", "./target.pdb", "sub/../target.pdb", "~/target.pdb"]
)
def test_a_relative_path_at_a_read_field_is_refused_from_any_working_directory(
    bindcraft, monkeypatch, text
):
    """The adapters resolve a relative path against the reader's process state, not the document."""
    root, _, _, write, shard = bindcraft
    path = write({"targets": [{"target_path": text}]}, "relative.json")
    document = shard(path)
    elsewhere = root / "elsewhere"
    elsewhere.mkdir()
    seen = []
    for directory in (root, elsewhere, Path("/")):
        monkeypatch.chdir(directory)
        found = outcomes(document, root)
        agree(found, accepted=False)
        assert all(
            "targets[0].target_path" in t and "absolute path" in t and repr(text) in t
            for t in found.values()
        ), found
        seen.append(found)
    assert seen[0] == seen[1] == seen[2]


def test_a_relative_path_in_an_artifact_mapping_is_refused(bindcraft):
    root, target, _, write, shard = bindcraft
    entry = {"role": "t", "path": "target.pdb", "sha256": file_digest(target)}
    path = write({"targets": [{"target_path": entry}]}, "relative-artifact.json")
    found = outcomes(shard(path), root)
    agree(found, accepted=False)
    assert all("absolute path" in t for t in found.values()), found


def test_a_declared_relative_locator_is_not_matched_by_the_working_directory(
    bindcraft, monkeypatch
):
    """An absolute name is matched to a declared input by text or by real path, never by cwd."""
    root, target, _, write, shard = bindcraft
    path = write({"targets": [{"target_path": str(target)}]}, "absolute.json")
    document = shard(path)
    document["inputs"][1]["path"] = "target.pdb"  # a locator that is itself relative
    results = []
    for directory in (root, root / "elsewhere"):
        directory.mkdir(exist_ok=True)
        monkeypatch.chdir(directory)
        results.append(outcomes(document, root))
    assert results[0] == results[1]
    assert all(v is not None and "Unbound scientific file input" in v for v in results[0].values())


def test_an_absolute_path_that_reaches_a_declared_input_through_a_link_is_accepted(bindcraft):
    root, target, _, write, shard = bindcraft
    link = root / "link.pdb"
    link.symlink_to(target)
    path = write({"targets": [{"target_path": str(link)}]}, "linked.json")
    agree(outcomes(shard(path), root), accepted=True)


# -- The evidence RFD4 reads when it collects ----------------------------------------------------


def test_rfd4_collects_evidence_from_its_own_staging_not_from_beside_the_contract(tmp_path):
    """``chemistry.json`` and ``materialization.json`` are run outputs of the staged member.

    ``collect`` reads them next to the contract that ``prepare`` copies into the workdir, so a
    file with that name beside the declared contract is never read and cannot matter.
    """
    from protrelay.tools.design import rfd4

    declared_dir = tmp_path / "declared"
    declared_dir.mkdir()
    source = declared_dir / "source.cif"
    source.write_text("data_s\n#\n")
    contract = declared_dir / "contract.json"
    contract.write_text(
        json.dumps(
            {
                "source_inventory": {"source": {"sha256": file_digest(source)}},
                "params": {"required_ccds": []},
            }
        )
    )

    def spec():
        example = {
            "input_as_annotated_cif": True,
            "input": str(source),
            "conditions": {"C_SEQ": []},
            "contig": "BINDER:1-1",
        }
        return {
            "member_id": "m",
            "source_spec": {"ex": example},
            "contract": str(contract),
            "seed": 3,
            "model_snapshot": str(tmp_path),
        }

    first = rfd4.prepare(spec(), tmp_path / "a")
    for name in ("chemistry.json", "materialization.json"):
        (declared_dir / name).write_text('{"changed": true}')
    second = rfd4.prepare(spec(), tmp_path / "b")
    # Siblings of the declared contract change nothing the adapter prepares.
    assert first.settings["replay_id"] == second.settings["replay_id"]
    (row,) = second.settings["members"]
    staged = Path(row["contract"])
    assert staged.parent != declared_dir and tmp_path / "b" in staged.parents
    assert json.loads(staged.read_text()) == json.loads(contract.read_text())
    # The staged directory holds no evidence until the native run writes it.
    assert not (staged.parent / "chemistry.json").exists()
    assert not (staged.parent / "materialization.json").exists()


def test_a_document_row_lists_unread_names_only_when_there_are_some(bindcraft):
    _, target, native, write, shard = bindcraft
    clean = input_evidence(shard(native))["slots"]
    (row,) = [r for r in clean if r["field"] == "native" and r["state"] == "bound"]
    assert row["inspection"] == "inspected" and "named_not_read" not in row
    path = write({"targets": [{"target_path": str(target)}], "out": "/scratch/out"}, "named.json")
    noted = input_evidence(shard(path))["slots"]
    (row,) = [r for r in noted if r["field"] == "native" and r["state"] == "bound"]
    assert row["named_not_read"] == [{"field": "native.out", "named": "/scratch/out"}]

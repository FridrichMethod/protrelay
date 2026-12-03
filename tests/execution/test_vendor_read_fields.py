"""Every file a vendor reads through a bound settings document is a read slot of its adapter.

Fixture evidence only: nothing here starts a native process. The cases enter through the
public identity, registration, preflight and worker-check entries of a validated shard, and the
four entries must agree on whether a shard that names a vendor-read file is accepted.
"""

import itertools
import json
from pathlib import Path

import pytest
import yaml

from protrelay.contracts import file_digest
from protrelay.execution import Coordinator, preflight, task_identity
from protrelay.execution import protocol as protocol_module
from protrelay.execution.protocol import check_bound_spec, input_evidence
from protrelay.tools import adapter
from protrelay.tools.design import bindcraft2

ATOM = "ATOM      1  CA  {} A   1       1.000   2.000   3.000  1.00 10.00           C\nEND\n"
SCAFFOLD = "data_scaffold\n# {}\n"
RUNTIME = {
    "source_dir": "/site/source",
    "source_sha": "a" * 40,
    "af_params_dir": "/site/af",
    "mpnn_checkpoint": "/site/mpnn",
    "asset_inventory": {},
}


def declared(role, path):
    return {"role": role, "path": str(path), "sha256": file_digest(Path(path))}


def shard_of(tool, spec, inputs):
    return {
        "schema_version": 1,
        "execution_mode": "validated",
        "tool": tool,
        "shard_id": "vendor-read",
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


def agree(found, accepted):
    refusals = {k: v for k, v in found.items() if v is not None}
    if accepted:
        assert not refusals, refusals
    else:
        assert set(refusals) == set(found), found


def listed(document):
    return input_evidence(document)["paths_named_inside_bound_documents_not_covered"]


# -- BindCraft2: the settings document names the binder scaffold ------------------------------

# The vendor reads each of these as a structure file: settings.py builds BinderSettings from
# ``binder_scaffold`` (resolved against the settings file), and the two scaffold filters open
# the file their ``scaffold`` parameter names.
SCAFFOLD_FIELDS = {
    "binder_scaffold": ("native.binder_scaffold", lambda path: {"binder_scaffold": path}),
    "filter_scaffold": (
        "native.filters.Scaffold_Framework_RMSD.params.scaffold",
        lambda path: {"filters": {"Scaffold_Framework_RMSD": {"params": {"scaffold": path}}}},
    ),
    "sequence_filter_scaffold": (
        "native.filters.Scaffold_Sequence_Retained_Fraction.params.scaffold",
        lambda path: {
            "filters": {"Scaffold_Sequence_Retained_Fraction": {"params": {"scaffold": path}}}
        },
    ),
}


@pytest.fixture
def bindcraft(tmp_path):
    target = tmp_path / "target.pdb"
    target.write_text(ATOM.format("GLY"))
    scaffold = tmp_path / "scaffold.cif"
    scaffold.write_text(SCAFFOLD.format("GLY"))

    def native(extra=None, name="native.json"):
        body = {"max_trajectories": 1, "targets": [{"target_path": str(target)}]}
        path = tmp_path / name
        path.write_text(json.dumps(body | (extra or {})))
        return path

    def shard(path, *roles):
        files = {"target": target, "scaffold": scaffold}
        spec = {"native": {"$artifact": "native"}, "member_id": "m", "seed": 1}
        inputs = [declared("native", path), *(declared(r, files[r]) for r in roles)]
        return shard_of("bindcraft2", spec, inputs)

    return tmp_path, target, scaffold, native, shard


@pytest.mark.parametrize("name", sorted(SCAFFOLD_FIELDS))
def test_an_undeclared_scaffold_is_refused_by_every_entry(bindcraft, name):
    root, _, scaffold, native, shard = bindcraft
    field, build = SCAFFOLD_FIELDS[name]
    document = shard(native(build(str(scaffold))), "target")
    found = outcomes(document, root)
    agree(found, accepted=False)
    assert all(
        "Unbound scientific file input" in t and field in t and str(scaffold) in t
        for t in found.values()
    ), found


@pytest.mark.parametrize("name", sorted(SCAFFOLD_FIELDS))
def test_a_declared_scaffold_is_bound_by_role_and_its_content_decides_the_identity(bindcraft, name):
    root, _, scaffold, native, shard = bindcraft
    field, build = SCAFFOLD_FIELDS[name]
    document = shard(native(build(str(scaffold))), "target", "scaffold")
    agree(outcomes(document, root), accepted=True)
    rows = [r for r in input_evidence(document)["slots"] if r.get("document") == "native"]
    assert [(r["field"], r["state"], r["role"]) for r in rows if r["field"] == field] == [
        (field, "bound", "scaffold")
    ]
    assert listed(document) == []
    before = task_identity(document)
    scaffold.write_text(SCAFFOLD.format("ALA"))
    after = task_identity(shard(native(build(str(scaffold))), "target", "scaffold"))
    assert after != before


def test_the_scaffold_is_the_only_new_input_a_document_without_one_is_unchanged(bindcraft):
    root, _, _, native, shard = bindcraft
    document = shard(native(), "target")
    agree(outcomes(document, root), accepted=True)
    rows = [r for r in input_evidence(document)["slots"] if r.get("document") == "native"]
    assert [(r["field"], r["role"]) for r in rows] == [("native.targets[0].target_path", "target")]
    assert listed(document) == []


# The vendor reads a falsy ``binder_scaffold`` (its own core preset spells it null) and an empty
# ``scaffold`` parameter as no scaffold: load_settings and build_design_settings succeed with
# scaffold None. Such a value is no file, no input and no evidence row.
@pytest.mark.parametrize("value", [None, ""], ids=["null", "empty"])
@pytest.mark.parametrize("name", sorted(SCAFFOLD_FIELDS))
def test_a_null_or_empty_scaffold_is_no_scaffold_in_every_entry(bindcraft, name, value):
    root, target, _, native, shard = bindcraft
    _, build = SCAFFOLD_FIELDS[name]
    for document in (
        shard(native(build(value)), "target"),
        inline_native(target, **build(value)),
    ):
        agree(outcomes(document, root), accepted=True)
        rows = [r for r in input_evidence(document)["slots"] if r["kind"] != "document"]
        assert [(r["field"], r["role"]) for r in rows] == [
            ("native.targets[0].target_path", "target")
        ], rows
        assert listed(document) == []


@pytest.mark.parametrize("value", [None, ""], ids=["null", "empty"])
def test_a_legacy_shard_does_not_call_a_null_scaffold_unbound(bindcraft, value):
    _, target, _, _, _ = bindcraft
    legacy = inline_native(target, binder_scaffold=value) | {"execution_mode": "legacy"}
    slots = input_evidence(legacy)["slots"]
    assert [r["field"] for r in slots if r["kind"] != "document"] == [
        "native.targets[0].target_path"
    ]
    assert not [d for d in preflight(legacy) if d.code == "file_slot"]


@pytest.mark.parametrize("name", sorted(SCAFFOLD_FIELDS))
def test_a_nonempty_value_that_is_no_declared_file_is_still_refused(bindcraft, name):
    """The nearest negatives of an absent scaffold: blank text, a number and a flag."""
    root, target, _, native, shard = bindcraft
    field, build = SCAFFOLD_FIELDS[name]
    for value in (" ", 0, True, "relative/scaffold.cif"):
        for document in (
            shard(native(build(value)), "target"),
            inline_native(target, **build(value)),
        ):
            found = outcomes(document, root)
            agree(found, accepted=False)
            assert all(field in text for text in found.values()), (value, found)


# The vendor builds ``dict(metric_settings.get("params", {}))`` for every filter, so a ``params``
# that is null (or any other non-mapping) is a TypeError when it builds the settings, for each of
# the 79 registered filters at the pinned revision.
@pytest.mark.parametrize(
    "value", [None, [], "scaffold.cif", 5], ids=["null", "list", "text", "int"]
)
def test_filter_parameters_that_are_no_mapping_are_refused_by_every_entry(bindcraft, value):
    root, target, _, native, shard = bindcraft
    filters = {"filters": {"Scaffold_Framework_RMSD": {"threshold": 3.0, "params": value}}}
    for document in (shard(native(filters), "target"), inline_native(target, **filters)):
        found = outcomes(document, root)
        agree(found, accepted=False)
        assert all(
            "native.filters.Scaffold_Framework_RMSD.params" in text and "mapping" in text
            for text in found.values()
        ), found


def test_filter_parameters_that_are_a_mapping_or_absent_are_accepted(bindcraft):
    root, target, _, native, shard = bindcraft
    for entry in ({"threshold": 3.0, "params": {}}, {"threshold": 3.0}):
        filters = {"filters": {"Scaffold_Framework_RMSD": entry}}
        for document in (shard(native(filters), "target"), inline_native(target, **filters)):
            agree(outcomes(document, root), accepted=True)


# The vendor merges each entry of ``filters`` as ``{**base, **entry}`` (merge_setting_entry,
# settings.py), so an entry that is null, a list, text, a number or a flag is a TypeError for every
# registered filter and a ValueError for an unregistered name. ``filters`` itself of any type is
# not read as a mapping there, and ``{}`` is an entry.
@pytest.mark.parametrize(
    "value",
    [None, [], ["threshold"], "3.0", "", 5, 0, True, False],
    ids=["null", "list", "list-of-text", "text", "empty-text", "int", "zero", "true", "false"],
)
def test_a_filter_entry_that_is_no_mapping_is_refused_by_every_entry(bindcraft, value):
    root, target, _, native, shard = bindcraft
    filters = {"filters": {"Scaffold_Framework_RMSD": value}}
    for document in (shard(native(filters), "target"), inline_native(target, **filters)):
        found = outcomes(document, root)
        agree(found, accepted=False)
        assert all(
            "native.filters.Scaffold_Framework_RMSD is" in text and "mapping" in text
            for text in found.values()
        ), found


def test_a_non_mapping_entry_is_located_at_its_own_filter(bindcraft):
    root, target, _, native, shard = bindcraft
    filters = {"filters": {"Scaffold_Framework_RMSD": {"threshold": 3.0}, "Other_Filter": None}}
    for document in (shard(native(filters), "target"), inline_native(target, **filters)):
        found = outcomes(document, root)
        agree(found, accepted=False)
        assert all("native.filters.Other_Filter is None" in text for text in found.values()), found


@pytest.mark.parametrize(
    "entry", [{}, {"threshold": 3.0}, {"params": {}}, {"threshold": 3.0, "params": {}}]
)
def test_a_filter_entry_that_is_a_mapping_is_accepted(bindcraft, entry):
    root, target, _, native, shard = bindcraft
    filters = {"filters": {"Scaffold_Framework_RMSD": entry, "Other_Filter": {}}}
    for document in (shard(native(filters), "target"), inline_native(target, **filters)):
        agree(outcomes(document, root), accepted=True)


@pytest.mark.parametrize("value", [None, [], [1], "x", 5, True, {}], ids=str)
def test_filters_that_are_no_mapping_are_not_read_as_entries(bindcraft, value):
    """The vendor takes ``filters`` of any type as no registered entry: only an entry is judged."""
    root, target, _, native, shard = bindcraft
    for document in (
        shard(native({"filters": value}), "target"),
        inline_native(target, filters=value),
    ):
        agree(outcomes(document, root), accepted=True)


def test_legacy_and_direct_preparation_keep_forwarding_a_non_mapping_entry(bindcraft):
    root, _, _, native, shard = bindcraft
    path = native({"filters": {"Scaffold_Framework_RMSD": None}})
    legacy = shard(path, "target") | {"execution_mode": "legacy"}
    assert task_identity(legacy)
    invocation = adapter("bindcraft2").prepare(
        {"native": str(path), "member_id": "m", "seed": 1, "runtime": RUNTIME}, root / "direct"
    )
    settings = json.loads(
        Path(invocation.argv[invocation.argv.index("--settings") + 1]).read_text()
    )
    assert settings["filters"] == {"Scaffold_Framework_RMSD": None}


def test_a_scaffold_that_a_filter_does_not_read_is_still_only_listed(bindcraft):
    """Only the scaffold filters read a ``scaffold`` parameter; a loss parameter is no file."""
    root, _, scaffold, native, shard = bindcraft
    path = native({"losses": {"plddt_loss": {"params": {"note": str(scaffold)}}}})
    document = shard(path, "target")
    agree(outcomes(document, root), accepted=True)
    assert [r["field"] for r in listed(document)] == ["native.losses.plddt_loss.params.note"]


def test_an_inline_document_binds_a_scaffold_by_reference_and_refuses_an_undeclared_path(
    bindcraft,
):
    root, target, scaffold, _, _ = bindcraft
    undeclared = root / "other.cif"
    undeclared.write_text(SCAFFOLD.format("SER"))

    def inline(value, digest=None):
        native = {
            "max_trajectories": 1,
            "targets": [{"target_path": {"$artifact": "target"}}],
            "binder_scaffold": value,
        }
        spec = {"native": native, "member_id": "m", "seed": 1}
        scaffold_input = declared("s", scaffold) | ({"sha256": digest} if digest else {})
        return shard_of("bindcraft2", spec, [declared("target", target), scaffold_input])

    reference = inline({"$artifact": "s"})
    agree(outcomes(reference, root), accepted=True)
    (row,) = [
        r for r in input_evidence(reference)["slots"] if r["field"] == "native.binder_scaffold"
    ]
    assert (row["state"], row["role"], row["sha256"]) == ("bound", "s", file_digest(scaffold))
    # The declared digest is what the identity covers: the same reference with another digest.
    assert task_identity(inline({"$artifact": "s"}, "0" * 64)) != task_identity(reference)
    # A path no input declares is refused by every entry whatever the file holds, whether it is
    # absolute, relative or an existing structure; the refusal names the field and the path.
    for bare in (str(undeclared), "other/scaffold.cif"):
        found = outcomes(inline(bare), root)
        agree(found, accepted=False)
        assert all("native.binder_scaffold" in text and bare in text for text in found.values())
    # Another declared structure under the same role name is another task.
    scaffold.write_text(SCAFFOLD.format("ALA"))
    assert task_identity(inline({"$artifact": "s"})) != task_identity(reference)


def test_direct_preparation_forwards_the_scaffold_as_written(bindcraft):
    """Direct ``prepare`` is not a validated entry: it never learns about declared slots."""
    root, _, scaffold, native, _ = bindcraft
    path = native({"binder_scaffold": str(scaffold)})
    invocation = adapter("bindcraft2").prepare(
        {"native": str(path), "member_id": "m", "seed": 1, "runtime": RUNTIME}, root / "direct"
    )
    settings = json.loads(
        Path(invocation.argv[invocation.argv.index("--settings") + 1]).read_text()
    )
    assert settings["binder_scaffold"] == str(scaffold)
    assert bindcraft2.prepare is adapter("bindcraft2").prepare


# -- A {role, path, sha256} mapping that names a declared input states that input's digest -----


# Only BindCraft2 ``targets[].target_path`` and the RFD4 inputs go through ``Artifact.verify`` when
# the adapter prepares a member. The other read fields (the scaffolds, BoltzGen ``file.path``,
# PXDesign ``structure_file``) are handed to the vendor as written, so inspection is the only place
# where a stated digest can be compared with the declared one.
def mapping(role, path, digest):
    return {"role": role, "path": str(path), "sha256": digest}


STALE = "0" * 64


def mapped_documents(tmp_path, bindcraft, boltzgen):
    """``{label: (build(value) -> shard, role, file, field)}`` of each field that a mapping fits."""
    _, target, scaffold, native, shard = bindcraft
    _, structure, _, b_native, b_shard = boltzgen
    px = tmp_path / "px.json"

    def pxdesign(value):
        px.write_text(json.dumps([{"name": "t", "condition": {"structure_file": value}}]))
        spec = {"native": {"$artifact": "doc"}, "seed": 1, "member_id": "m", "binder_length": 5}
        return shard_of("pxdesign", spec, [declared("doc", px), declared("t", target)])

    return {
        "target_path": (
            lambda value: shard(native({"targets": [{"target_path": value}]}), "target"),
            "target",
            target,
            "native.targets[0].target_path",
        ),
        "binder_scaffold": (
            lambda value: shard(native({"binder_scaffold": value}), "target", "scaffold"),
            "scaffold",
            scaffold,
            "native.binder_scaffold",
        ),
        "filter_scaffold": (
            lambda value: shard(
                native(SCAFFOLD_FIELDS["filter_scaffold"][1](value)), "target", "scaffold"
            ),
            "scaffold",
            scaffold,
            "native.filters.Scaffold_Framework_RMSD.params.scaffold",
        ),
        "boltzgen_file_path": (
            lambda value: b_shard(b_native(value), "a"),
            "a",
            structure,
            "native.entities[1].file.path",
        ),
        "pxdesign_structure_file": (
            pxdesign,
            "t",
            target,
            "native[0].condition.structure_file",
        ),
    }


MAPPED = ["target_path", "binder_scaffold", "filter_scaffold", "boltzgen_file_path"]
MAPPED += ["pxdesign_structure_file"]


@pytest.mark.parametrize("label", MAPPED)
def test_a_mapping_that_names_a_declared_input_must_state_its_digest(
    tmp_path, bindcraft, boltzgen, label
):
    build, role, path, field = mapped_documents(tmp_path, bindcraft, boltzgen)[label]
    good = build(mapping(role, path, file_digest(path)))
    agree(outcomes(good, tmp_path), accepted=True)
    rows = [r for r in input_evidence(good)["slots"] if r.get("document") in {"native", "doc"}]
    assert [(r["state"], r["role"]) for r in rows if r["field"] == field] == [("bound", role)]
    stale = build(mapping(role, path, STALE))
    found = outcomes(stale, tmp_path)
    agree(found, accepted=False)
    for text in found.values():
        assert field in text and STALE in text and file_digest(path) in text, text
        assert "declared input" in text, text


@pytest.mark.parametrize("label", MAPPED)
def test_a_mapping_that_names_no_declared_input_is_verified_by_the_document_only(
    tmp_path, bindcraft, boltzgen, label
):
    build, role, path, field = mapped_documents(tmp_path, bindcraft, boltzgen)[label]
    elsewhere = tmp_path / "elsewhere" / path.name
    document = build(mapping(role, elsewhere, STALE))
    agree(outcomes(document, tmp_path), accepted=True)
    rows = [r for r in input_evidence(document)["slots"] if r["state"] == "verified_by_document"]
    assert [(r["field"], r["sha256"]) for r in rows] == [(field, STALE)]


def test_the_adapter_verifies_a_mapping_only_at_the_fields_it_reads_as_a_path(bindcraft):
    """BindCraft2 verifies ``target_path`` and forwards the scaffold mapping as written."""
    root, target, scaffold, native, _ = bindcraft
    stale = mapping("scaffold", scaffold, STALE)

    def prepared(extra, name):
        document = native(extra, f"{name}.json")
        spec = {"native": str(document), "member_id": "m", "seed": 1, "runtime": RUNTIME}
        invocation = adapter("bindcraft2").prepare(spec, root / f"{name}-work")
        return json.loads(
            Path(invocation.argv[invocation.argv.index("--settings") + 1]).read_text()
        )

    assert prepared({"binder_scaffold": stale}, "scaffold")["binder_scaffold"] == stale
    with pytest.raises(ValueError, match="Content changed for target"):
        prepared({"targets": [{"target_path": mapping("target", target, STALE)}]}, "target")


def test_an_inline_document_takes_no_mapping_at_a_read_field(bindcraft):
    """An inline document names a file by an $artifact reference or not at all."""
    root, target, _, _, _ = bindcraft
    for path in ({"$artifact": "target"}, str(target)):
        document = inline_native(
            target, targets=[{"target_path": mapping("target", path, file_digest(target))}]
        )
        found = outcomes(document, root)
        agree(found, accepted=False)
        assert all("target_path" in text for text in found.values()), found


# -- BindCraft2: a preset or checkpoint is named, never pathed ---------------------------------

# read_preset (settings.py) builds ``presets / tier / f"{name}.json"`` for each name of ``core``,
# ``target`` and ``modality``, and the model loader builds ``f"{model_name}.npz"`` under its
# weights directory for ``mpnn_model``. A name that holds a path separator spells another file,
# which is read as a settings layer (or a checkpoint) outside every input of the shard.
NAME_FIELDS = ("core", "target", "modality", "mpnn_model")
PATH_NAMES = {
    "absolute": "/elsewhere/layer",
    "parent": "../layer",
    "nested": "tier/layer",
    "backslash": "tier\\layer",
}


def inline_native(structure, /, **extra):
    native = {"max_trajectories": 1, "targets": [{"target_path": {"$artifact": "target"}}]}
    spec = {"native": native | extra, "member_id": "m", "seed": 1}
    return shard_of("bindcraft2", spec, [declared("target", structure)])


@pytest.mark.parametrize("how", sorted(PATH_NAMES))
@pytest.mark.parametrize("field", NAME_FIELDS)
def test_a_path_where_a_preset_name_belongs_is_refused_by_every_entry(bindcraft, field, how):
    root, target, _, native, shard = bindcraft
    name = PATH_NAMES[how]
    for form, document in (
        ("file", shard(native({field: name}), "target")),
        ("inline", inline_native(target, **{field: name})),
    ):
        found = outcomes(document, root)
        agree(found, accepted=False)
        assert all(
            f"native.{field}" in text and repr(name) in text and "bare name" in text
            for text in found.values()
        ), (form, found)


@pytest.mark.parametrize("field", ["core", "target", "modality"])
def test_a_path_in_a_list_of_preset_names_is_located_at_its_element(bindcraft, field):
    root, target, _, native, shard = bindcraft
    for document in (
        shard(native({field: ["shipped", "/elsewhere/layer"]}), "target"),
        inline_native(target, **{field: ["shipped", "/elsewhere/layer"]}),
    ):
        found = outcomes(document, root)
        agree(found, accepted=False)
        assert all(f"native.{field}[1]" in text for text in found.values()), found


def test_a_path_among_the_keys_of_a_mapping_of_names_is_refused(bindcraft):
    """The vendor iterates a mapping, so its keys are the names it reads."""
    root, target, _, native, shard = bindcraft
    for document in (
        shard(native({"core": {"/elsewhere/layer": True}}), "target"),
        inline_native(target, core={"/elsewhere/layer": True}),
    ):
        found = outcomes(document, root)
        agree(found, accepted=False)
        assert all("native.core" in text and "/elsewhere/layer" in text for text in found.values())


NAMES = {
    "core": ["benchmark", ["reference", "benchmark"]],
    "target": ["hPD1", ["hPD1", "hIL2R"]],
    "modality": ["VHH", ["binder", "peptide"]],
    "mpnn_model": ["v_48_020", "v_48_002"],
}


@pytest.mark.parametrize("field", NAME_FIELDS)
def test_a_bare_name_is_accepted_and_adds_no_input_or_evidence_row(bindcraft, field):
    root, target, _, native, shard = bindcraft
    for value in NAMES[field]:
        document = shard(native({field: value}), "target")
        agree(outcomes(document, root), accepted=True)
        rows = [r for r in input_evidence(document)["slots"] if r.get("document") == "native"]
        assert [r["field"] for r in rows] == ["native.targets[0].target_path"]
        assert listed(document) == []
        inline = inline_native(target, **{field: value})
        agree(outcomes(inline, root), accepted=True)


def test_a_bare_name_with_a_file_suffix_is_a_name_and_is_not_listed_as_unread(bindcraft):
    """The vendor finds no ``default.json.json`` and refuses it; no path is read."""
    root, _, _, native, shard = bindcraft
    document = shard(native({"core": "default.json"}), "target")
    agree(outcomes(document, root), accepted=True)
    assert listed(document) == []


def test_legacy_and_direct_preparation_keep_forwarding_a_path_name(bindcraft):
    """Only the validated entries judge a name: legacy shards and direct ``prepare`` are unchanged."""
    root, _, _, native, shard = bindcraft
    path = native({"core": "/elsewhere/layer"})
    legacy = shard(path, "target") | {"execution_mode": "legacy"}
    assert task_identity(legacy)
    invocation = adapter("bindcraft2").prepare(
        {"native": str(path), "member_id": "m", "seed": 1, "runtime": RUNTIME}, root / "direct"
    )
    settings = json.loads(
        Path(invocation.argv[invocation.argv.index("--settings") + 1]).read_text()
    )
    assert settings["core"] == "/elsewhere/layer"


# -- BoltzGen: a named specification is itself read, once --------------------------------------

# parse_file (boltzgen/data/parse/schema.py) opens the file at ``entities[].file.path`` as YAML
# when its suffix is .yaml or .yml, and takes the ``path`` of that document as the structure.
# That structure is a read file of the shard, bound by role and digest like any other.


@pytest.fixture
def boltzgen(tmp_path):
    structure = tmp_path / "a.cif"
    structure.write_text("data_a\n#\n")
    nested = tmp_path / "nested.yaml"

    def write_nested(path, extra=None):
        nested.write_text(yaml.safe_dump({"path": path, "include": [], **(extra or {})}))
        return nested

    def native(file_path, name="design.yaml"):
        document = tmp_path / name
        document.write_text(
            yaml.safe_dump(
                {
                    "entities": [
                        {"protein": {"id": "A", "sequence": "AGT"}},
                        {"file": {"path": file_path}},
                    ]
                }
            )
        )
        return document

    def shard(document, *roles, inline=None):
        files = {"spec": nested, "a": structure, "txt": tmp_path / "spec.txt"}
        spec = {
            "native": inline or {"$artifact": "doc"},
            "runtime": {},
            "seed": 1,
            "member_id": "m",
        }
        inputs = [declared("doc", document)] if inline is None else []
        inputs += [declared(r, files[r]) for r in roles]
        return shard_of("boltzgen", spec, inputs)

    return tmp_path, structure, write_nested, native, shard


def test_a_file_a_named_specification_names_is_refused_unless_declared(boltzgen):
    root, structure, write_nested, native, shard = boltzgen
    document = native(str(write_nested(str(structure))))
    found = outcomes(shard(document, "spec"), root)
    agree(found, accepted=False)
    assert all(
        "Unbound scientific file input" in text
        and "native.entities[1].file.path>path" in text
        and str(structure) in text
        for text in found.values()
    ), found
    declared_too = shard(document, "spec", "a")
    agree(outcomes(declared_too, root), accepted=True)
    rows = [r for r in input_evidence(declared_too)["slots"] if r.get("document") == "spec"]
    assert [(r["field"], r["state"], r["role"], r["kind"]) for r in rows] == [
        ("native.entities[1].file.path>path", "bound", "a", "structure")
    ]
    top = [r for r in input_evidence(declared_too)["slots"] if r.get("document") == "doc"]
    assert [(r["field"], r["role"], r["inspection"]) for r in top] == [
        ("native.entities[1].file.path", "spec", "inspected")
    ]
    assert listed(declared_too) == []


def test_the_included_structure_is_refused_undeclared_and_bound_by_its_digest(boltzgen):
    root, structure, write_nested, native, shard = boltzgen
    document = native(str(write_nested(str(structure))))
    # Declaring the specification does not cover the structure it names: its bytes would be
    # outside the identity, so every entry refuses it, and the text names the located path.
    found = outcomes(shard(document, "spec"), root)
    agree(found, accepted=False)
    assert all(
        "Unbound scientific file input" in text
        and "native.entities[1].file.path>path" in text
        and str(structure) in text
        for text in found.values()
    ), found
    both = shard(document, "spec", "a")
    agree(outcomes(both, root), accepted=True)
    rows = [r for r in input_evidence(both)["slots"] if r.get("document") == "spec"]
    assert [(r["field"], r["state"], r["role"], r["sha256"]) for r in rows] == [
        ("native.entities[1].file.path>path", "bound", "a", file_digest(structure))
    ]
    before = task_identity(both)
    structure.write_text("data_a\n# changed\n")
    assert task_identity(shard(document, "spec", "a")) != before


def test_an_inline_document_follows_a_specification_it_references(boltzgen):
    root, structure, write_nested, _, shard = boltzgen

    def inline():
        entity = {"file": {"path": {"$artifact": "spec"}}}
        return {"entities": [entity]}

    write_nested(str(structure))
    found = outcomes(shard(None, "spec", inline=inline()), root)
    agree(found, accepted=False)
    assert all("entities[0].file.path>path" in text for text in found.values()), found
    both = shard(None, "spec", "a", inline=inline())
    agree(outcomes(both, root), accepted=True)
    rows = [r for r in input_evidence(both)["slots"] if r.get("document") == "spec"]
    assert [(r["field"], r["role"]) for r in rows] == [("native.entities[0].file.path>path", "a")]


# parse_file (schema.py:1952-1966) opens ``random.choice(path)`` of a list as YAML whatever its
# suffix, and takes the ``path`` of that document as the structure; a suffix test applies to a
# plain string only.
def test_every_element_of_a_list_is_a_specification_whatever_its_suffix(boltzgen):
    root, structure, write_nested, native, shard = boltzgen
    text = root / "spec.txt"
    text.write_text(yaml.safe_dump({"path": str(structure)}))
    for elements in ([str(text)], [str(write_nested(str(structure))), str(text)]):
        document = native(elements)
        found = outcomes(shard(document, "txt", "spec"), root)
        agree(found, accepted=False)
        assert all(
            "Unbound scientific file input" in t and str(structure) in t for t in found.values()
        ), found
        both = shard(document, "txt", "spec", "a")
        agree(outcomes(both, root), accepted=True)
        rows = [r for r in input_evidence(both)["slots"] if r.get("document") in {"spec", "txt"}]
        assert {(r["document"], r["role"], r["kind"]) for r in rows} == {
            ("txt", "a", "structure"),
            *({("spec", "a", "structure")} if len(elements) == 2 else set()),
        }
        assert [r["field"] for r in rows if r["document"] == "txt"] == [
            f"native.entities[1].file.path[{len(elements) - 1}]>path"
        ]
        assert listed(both) == []


def test_a_list_of_plain_structures_is_refused_as_the_vendor_fails_on_it(boltzgen):
    """Every element is opened as YAML, so a structure file in a list is no specification."""
    root, structure, write_nested, native, shard = boltzgen
    for elements in ([str(structure)], [str(write_nested(str(structure))), str(structure)]):
        found = outcomes(shard(native(elements), "spec", "a"), root)
        agree(found, accepted=False)
        assert all(
            "unparseable" in text and "YAML specification" in text and "file.path[" in text
            for text in found.values()
        ), found


def test_a_list_element_that_is_a_reference_is_followed_in_an_inline_document(boltzgen):
    root, structure, _, _, shard = boltzgen
    text = root / "spec.txt"
    text.write_text(yaml.safe_dump({"path": str(structure)}))
    inline = {"entities": [{"file": {"path": [{"$artifact": "txt"}]}}]}
    found = outcomes(shard(None, "txt", inline=inline), root)
    agree(found, accepted=False)
    assert all("entities[0].file.path[0]>path" in text for text in found.values()), found
    agree(outcomes(shard(None, "txt", "a", inline=inline), root), accepted=True)


def test_a_scalar_path_is_followed_by_its_suffix_only(boltzgen):
    """A plain string is a specification exactly when it ends in .yaml or .yml (the vendor)."""
    root, structure, _, native, shard = boltzgen
    document = native(str(structure))
    agree(outcomes(shard(document, "a"), root), accepted=True)
    rows = input_evidence(shard(document, "a"))["slots"]
    assert not [r for r in rows if r.get("document") == "a"]


def test_the_files_a_specification_names_are_followed_once(boltzgen):
    """The vendor reads the ``path`` of the specification as a structure and no further."""
    root, _, write_nested, native, shard = boltzgen
    nested = write_nested("/unused")
    nested.write_text(yaml.safe_dump({"path": str(nested)}))
    document = native(str(nested))
    both = shard(document, "spec")
    agree(outcomes(both, root), accepted=True)
    rows = [r for r in input_evidence(both)["slots"] if r.get("document") == "spec"]
    assert [(r["field"], r["role"]) for r in rows] == [
        ("native.entities[1].file.path>path", "spec")
    ]
    assert not any("inspection" in r for r in rows)


def test_a_relative_path_inside_a_specification_is_refused_by_its_location(boltzgen):
    root, _, write_nested, native, shard = boltzgen
    document = native(str(write_nested("a.cif")))
    found = outcomes(shard(document, "spec"), root)
    agree(found, accepted=False)
    assert all(
        "native.entities[1].file.path>path" in text and "absolute path" in text
        for text in found.values()
    ), found


def test_a_string_no_field_of_a_specification_reads_is_listed(boltzgen):
    root, structure, write_nested, native, shard = boltzgen
    document = native(str(write_nested(str(structure), {"note": "see paper.txt"})))
    both = shard(document, "spec", "a")
    agree(outcomes(both, root), accepted=True)
    assert [r["field"] for r in listed(both)] == ["native.entities[1].file.path>note"]


def test_an_unparseable_or_oversized_specification_is_refused_by_every_entry(boltzgen, monkeypatch):
    root, structure, write_nested, native, shard = boltzgen
    nested = write_nested(str(structure))
    document = native(str(nested))
    nested.write_text("path: [unclosed\n")
    found = outcomes(shard(document, "spec", "a"), root)
    agree(found, accepted=False)
    assert all("unparseable" in text and "entities[1].file.path" in text for text in found.values())
    write_nested(str(structure), {"note": "x" * 5000})
    monkeypatch.setattr(protocol_module, "MAX_DOCUMENT_BYTES", 2000)
    assert document.stat().st_size < 2000 < nested.stat().st_size
    found = outcomes(shard(document, "spec", "a"), root)
    agree(found, accepted=False)
    assert all("too_large" in text and "entities[1].file.path" in text for text in found.values())


def test_a_specification_this_host_does_not_hold_is_declared_only(boltzgen):
    root, structure, write_nested, native, shard = boltzgen
    write_nested(str(structure))
    missing = root / "elsewhere" / "nested.yaml"
    elsewhere = shard(native(str(missing)), "spec", "a")
    elsewhere["inputs"][1]["path"] = str(missing)
    found = outcomes(elsewhere, root)
    assert found["identity"] is None and found["register"] is None and found["preflight"] is None
    assert "absent" in found["worker"]
    assert [
        (r["field"], r.get("reason"))
        for r in input_evidence(elsewhere)["paths_named_inside_bound_documents_not_covered"]
    ] == [("native.entities[1].file.path", "absent")]
    notes = [d for d in preflight(elsewhere) if d.code == "document_not_inspected"]
    assert len(notes) == 1 and "entities[1].file.path" in notes[0].subject


# -- RFD4: a contract names components of the locked CCD mirror ---------------------------------

# The driver joins ``mirror / code[0] / code / (code + ".cif")`` for each code of
# ``params.required_ccds`` and for each ``source_inventory.atoms[].residue_name`` whose formal
# charge is null, and atomworks joins ``os.path.join(mirror, code[0], code, code + ".cif")`` for a
# required code. A code with a separator replaces or nests that path, and the bare code ``..`` is
# the parent of the mirror (``mirror/./../...cif``), so each reads a file outside the mirror that no
# declared input binds. A lone ``.`` stays inside (``mirror/..cif``) and is no escape.
CCD_FIELDS = {
    "required_ccds": ("params.required_ccds", lambda code: {"required": [code]}),
    "residue_name": ("source_inventory.atoms[0].residue_name", lambda code: {"residues": [code]}),
}
CCD_PATHS = {
    "absolute": "/elsewhere/ccd",
    "nested": "ATP/../../x",
    "backslash": "A\\B",
    "parent": "..",
}
CCD_FORMS = [(inline, many) for inline in (False, True) for many in (False, True)]
CCD_FORM_IDS = [
    f"{'inline' if inline else 'file'}-{'members' if many else 'one'}" for inline, many in CCD_FORMS
]


@pytest.fixture
def rfd4(tmp_path):
    source = tmp_path / "source.cif"
    source.write_text("data_source\n#\n")
    condition = tmp_path / "spec.json"
    condition.write_text(
        json.dumps(
            {
                "ex": {
                    "input": str(source),
                    "contig": "A1-2",
                    "input_as_annotated_cif": True,
                    "conditions": {},
                }
            }
        )
    )

    def contract(required=("ATP",), residues=("ALA",)):
        return {
            "source_inventory": {
                "source": {"sha256": file_digest(source)},
                "atoms": [{"residue_name": r, "formal_charge": None} for r in residues],
            },
            "params": {"required_ccds": list(required)},
            "raw_unknown_charge_policy": "x",
        }

    def shard(body, *, inline, many):
        inputs = [declared("spec", condition), declared("src", source)]
        if inline:
            reference = body
        else:
            path = tmp_path / f"contract{next(_registrations)}.json"
            path.write_text(json.dumps(body))
            inputs.append(declared("contract", path))
            reference = {"$artifact": "contract"}
        row = {"source_spec": {"$artifact": "spec"}, "contract": reference, "member_id": "m"}
        spec = {"members": [row], "seed": 1} if many else {**row, "seed": 1}
        return shard_of("rfd4", spec, inputs)

    return tmp_path, contract, shard


@pytest.mark.parametrize("inline, many", CCD_FORMS, ids=CCD_FORM_IDS)
@pytest.mark.parametrize("how", sorted(CCD_PATHS))
@pytest.mark.parametrize("field", sorted(CCD_FIELDS))
def test_a_path_where_a_ccd_code_belongs_is_refused_by_every_entry(rfd4, field, how, inline, many):
    root, contract, shard = rfd4
    located, build = CCD_FIELDS[field]
    code = CCD_PATHS[how]
    found = outcomes(shard(contract(**build(code)), inline=inline, many=many), root)
    agree(found, accepted=False)
    assert all(located in text and repr(code) in text for text in found.values()), found
    assert all(("parent directory" in t) == (how == "parent") for t in found.values()), found


@pytest.mark.parametrize("inline, many", CCD_FORMS, ids=CCD_FORM_IDS)
def test_a_path_in_a_list_of_ccd_codes_is_located_at_its_element(rfd4, inline, many):
    root, contract, shard = rfd4
    for body, located in (
        (contract(required=["ATP", "/elsewhere/ccd"]), "params.required_ccds[1]"),
        (contract(residues=["ALA", "A/B"]), "atoms[1].residue_name"),
    ):
        found = outcomes(shard(body, inline=inline, many=many), root)
        agree(found, accepted=False)
        assert all(located in text for text in found.values()), found


# Three-letter codes are the common case; a lone ``.`` and a dotted code name a file inside the
# mirror (or none), so they are names and are not listed as unread paths.
CCD_NAMES = ["ATP", "ZN", "HEM", "GNP", "MG", ".", "...", "..x", "x.."]


@pytest.mark.parametrize("inline, many", CCD_FORMS, ids=CCD_FORM_IDS)
@pytest.mark.parametrize("code", CCD_NAMES)
def test_a_bare_ccd_code_is_accepted_and_is_not_listed_as_unread(rfd4, code, inline, many):
    root, contract, shard = rfd4
    body = contract(required=["ATP", code], residues=["ALA", code])
    document = shard(body, inline=inline, many=many)
    agree(outcomes(document, root), accepted=True)
    assert listed(document) == []


def test_a_ccd_code_with_a_file_suffix_is_a_name_and_is_not_listed_as_unread(rfd4):
    """A document file may spell it; an inline document refuses any suffix that is no locator."""
    root, contract, shard = rfd4
    document = shard(contract(required=["ATP.cif"], residues=["ATP.cif"]), inline=False, many=False)
    agree(outcomes(document, root), accepted=True)
    assert listed(document) == []


def test_an_empty_ccd_code_is_no_escape_and_is_left_to_the_tool(rfd4):
    """The driver fails on ``code[0]`` of an empty code; nothing outside the mirror is read."""
    root, contract, shard = rfd4
    document = shard(contract(required=[""], residues=[""]), inline=False, many=False)
    agree(outcomes(document, root), accepted=True)


def test_a_path_in_another_field_of_the_contract_is_still_only_listed(rfd4):
    """Only the two code fields are joined into the mirror; any other string is no name."""
    root, contract, shard = rfd4
    body = contract()
    body["raw_unknown_charge_policy"] = "/elsewhere/policy.json"
    body["source_inventory"]["atoms"][0]["atom_name"] = "/elsewhere/atom.cif"
    document = shard(body, inline=False, many=False)
    agree(outcomes(document, root), accepted=True)
    assert {r["named"] for r in listed(document)} >= {"/elsewhere/policy.json"}


def test_legacy_and_direct_preparation_keep_forwarding_a_path_code(rfd4):
    """Only the validated entries judge a code: legacy shards and direct ``prepare`` are unchanged."""
    root, contract, shard = rfd4
    body = contract(required=["/elsewhere/ccd"], residues=[".."])
    legacy = shard(body, inline=False, many=False) | {"execution_mode": "legacy"}
    assert task_identity(legacy)
    source = root / "source.cif"
    native = root / "native-spec.json"
    native.write_text(
        json.dumps(
            {
                "ex": {
                    "input": str(source),
                    "contig": "A1-2",
                    "input_as_annotated_cif": True,
                    "conditions": {"A1": "x"},
                }
            }
        )
    )
    invocation = adapter("rfd4").prepare(
        {
            "source_spec": str(native),
            "contract": body,
            "member_id": "m",
            "seed": 1,
            "model_snapshot": str(root),
        },
        root / "direct",
    )
    staged = json.loads((Path(invocation.cwd) / "member00000000" / "contract.json").read_text())
    assert staged["params"]["required_ccds"] == ["/elsewhere/ccd"]

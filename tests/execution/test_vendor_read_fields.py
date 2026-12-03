"""Every file a vendor reads through a bound settings document is a read slot of its adapter.

Fixture evidence only: nothing here starts a native process. The cases enter through the
public identity, registration, preflight and worker-check entries of a validated shard, and the
four entries must agree on whether a shard that names a vendor-read file is accepted.
"""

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
    attempt("register", lambda: Coordinator(tmp_path / f"{id(shard)}.sqlite").register(shard))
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


def test_a_scaffold_that_a_filter_does_not_read_is_still_only_listed(bindcraft):
    """Only the scaffold filters read a ``scaffold`` parameter; a loss parameter is no file."""
    root, _, scaffold, native, shard = bindcraft
    path = native({"losses": {"plddt_loss": {"params": {"note": str(scaffold)}}}})
    document = shard(path, "target")
    agree(outcomes(document, root), accepted=True)
    assert [r["field"] for r in listed(document)] == ["native.losses.plddt_loss.params.note"]


def test_an_inline_document_binds_a_scaffold_by_reference_and_refuses_a_bare_one(bindcraft):
    root, target, scaffold, _, _ = bindcraft

    def inline(value):
        native = {
            "max_trajectories": 1,
            "targets": [{"target_path": {"$artifact": "target"}}],
            "binder_scaffold": value,
        }
        spec = {"native": native, "member_id": "m", "seed": 1}
        return shard_of("bindcraft2", spec, [declared("target", target), declared("s", scaffold)])

    agree(outcomes(inline({"$artifact": "s"}), root), accepted=True)
    found = outcomes(inline("other/scaffold.cif"), root)
    agree(found, accepted=False)
    first = task_identity(inline({"$artifact": "s"}))
    scaffold.write_text(SCAFFOLD.format("ALA"))
    assert task_identity(inline({"$artifact": "s"})) != first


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
        files = {"spec": nested, "a": structure}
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


def test_the_content_of_the_included_structure_decides_the_identity(boltzgen):
    _, structure, write_nested, native, shard = boltzgen
    document = native(str(write_nested(str(structure))))
    before = task_identity(shard(document, "spec", "a"))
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


def test_every_element_of_a_list_is_followed_by_its_own_suffix(boltzgen):
    root, structure, write_nested, native, shard = boltzgen
    document = native([str(write_nested(str(structure))), str(structure)])
    agree(outcomes(shard(document, "spec", "a"), root), accepted=True)
    rows = [r for r in input_evidence(shard(document, "spec", "a"))["slots"]]
    assert [(r["field"], r["role"]) for r in rows if r.get("document") == "spec"] == [
        ("native.entities[1].file.path[0]>path", "a")
    ]
    assert [r["field"] for r in rows if r.get("document") == "doc"] == [
        "native.entities[1].file.path[0]",
        "native.entities[1].file.path[1]",
    ]
    undeclared = shard(document, "spec")
    found = outcomes(undeclared, root)
    agree(found, accepted=False)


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

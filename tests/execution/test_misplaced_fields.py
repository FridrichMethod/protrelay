"""A known scientific field stated where its adapter does not read it is refused with a location.

Fixture evidence only: nothing here starts a native process. Every case enters through the
public preflight or the worker's preparation step of a validated shard, and the positive
controls assert the final native request.
"""

import json
from pathlib import Path

import pytest

from protrelay import tools
from protrelay.contracts import file_digest
from protrelay.execution import preflight
from protrelay.execution.alignment import align, misplaced_fields
from protrelay.execution.protocol import bind_shard
from protrelay.execution.worker import _prepare

MOLECULE = {
    "components": [{"instance_id": "A", "role": "sample", "kind": "protein", "value": "AGT"}]
}


def nest(path, value):
    """The mapping with ``value`` at the dotted ``path``."""
    for key in reversed(path.split(".")):
        value = {key: value}
    return value


def shard(tool, spec, protocol, inputs=(), mode="validated"):
    return {
        "schema_version": 1,
        "execution_mode": mode,
        "tool": tool,
        "shard_id": "misplaced",
        "members": [{"member_id": "m", "spec": spec}],
        "protocol": protocol,
        "inputs": list(inputs),
        "timeout": 1,
        "requirements": {"size": 1, "stageable_sites": ["local"]},
        "output_dir": "/scratch/out",
    }


def found(diagnostics, code="field_misplaced"):
    return {d.subject: d for d in diagnostics if d.code == code}


def prepare(request, workdir):
    """Prepare the canonical member the way the validated worker does."""
    members, _, _ = bind_shard(request)
    staged = {i["role"]: str(Path(i["path"]).resolve()) for i in request["inputs"]}
    return _prepare(
        tools.adapter(request["tool"]),
        members[0],
        staged,
        {},
        workdir,
        request["protocol"],
        validated_tool=request["tool"],
    )


@pytest.fixture
def template(tmp_path):
    path = tmp_path / "template.pdb"
    path.write_text("REMARK one\n")
    return {"role": "tmpl", "path": str(path), "sha256": file_digest(path)}


def boltz_spec(**extra):
    return {"molecule": MOLECULE, "seed": 1} | extra


# -- Boltz: the review case ---------------------------------------------------------------


def test_boltz_top_level_dtype_and_templates_are_refused_with_their_locations(template):
    spec = boltz_spec(dtype="fp32", templates=[{"pdb": {"$artifact": "tmpl"}, "chain_id": "A"}])
    request = shard("boltz", spec, {"dtype": "bf16"}, [template])
    errors = found(preflight(request))
    assert set(errors) == {"members[0] dtype", "members[0] templates"}
    dtype = errors["members[0] dtype"]
    assert dtype.severity == "error"
    assert "settings.dtype" in dtype.message
    # The value contradicts the protocol as well; the message says so.
    assert "'fp32'" in dtype.message and "'bf16'" in dtype.message
    assert "boltz_templates" in errors["members[0] templates"].message


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"dtype": "fp32"}, r"'dtype'.*state it at 'settings\.dtype'"),
        (
            {"templates": [{"pdb": {"$artifact": "tmpl"}, "chain_id": "A"}]},
            r"'templates'.*state it at 'boltz_templates'",
        ),
    ],
)
def test_the_worker_preparation_refuses_each_misplaced_field(extra, message, template, tmp_path):
    request = shard("boltz", boltz_spec(**extra), {"dtype": "bf16"}, [template])
    with pytest.raises(ValueError, match=rf"Prepared boltz request is not aligned.*{message}"):
        prepare(request, tmp_path / "work")


def test_boltz_canonical_positions_prepare_the_final_native_document(template, tmp_path):
    spec = boltz_spec(
        settings={"dtype": "fp32"},
        boltz_templates=[{"pdb": {"$artifact": "tmpl"}, "chain_id": "A"}],
    )
    request = shard("boltz", spec, {"dtype": "fp32"}, [template])
    assert found(preflight(request)) == {}
    assert [d for d in preflight(request) if d.severity == "error"] == []
    invocation = prepare(request, tmp_path / "work")
    native = invocation.settings["resident"]["request"]
    assert native["settings"]["dtype"] == "fp32"
    document = json.loads(Path(native["input"]).read_text())
    assert document["templates"] == [
        {"pdb": str(Path(template["path"]).resolve()), "chain_id": "A"}
    ]


def test_a_legacy_shard_is_not_refused_for_a_misplaced_field(tmp_path):
    spec = boltz_spec(dtype="fp32")
    request = shard("boltz", spec, {"dtype": "bf16"}, mode="legacy")
    diagnostics = [d for d in preflight(request) if d.code == "field_misplaced"]
    assert [(d.subject, d.severity) for d in diagnostics] == [("members[0] dtype", "warning")]
    # The old preparation step ignores the field exactly as before.
    invocation = tools.adapter("boltz").prepare(spec, tmp_path / "work")
    assert invocation.settings["resident"]["request"]["settings"]["dtype"] == "bf16"


# -- The same class in every adapter ------------------------------------------------------


def labels():
    return sorted(tools.TOOLS)


def alternatives():
    """Every ``(label, stated path, expected path)`` the declarations derive."""
    for label in labels():
        for entry in misplaced_fields(tools.declaration(label)):
            yield label, entry.field, entry.expected


def test_every_adapter_with_declared_settings_derives_misplaced_spellings():
    covered = {label for label, _, _ in alternatives()}
    assert covered >= {
        "boltz",
        "esmfold2-fast",
        "esmfold2-full",
        "protenix",
        "opendde",
        "boltzgen",
        "pxdesign",
        "rfd4",
        "bindcraft2",
        "ligandmpnn",
        "bioemu2",
        "colabfold",
    }


@pytest.mark.parametrize(
    ("label", "stated", "expected"),
    [pytest.param(*row, id=f"{row[0]}:{row[1]}") for row in alternatives()],
)
def test_each_misplaced_spelling_is_refused_where_it_stands(label, stated, expected):
    spec = {"molecule": MOLECULE} | nest(stated, "x")
    diagnostics = found(align(label, spec, {}))
    assert list(diagnostics) == [stated]
    assert diagnostics[stated].severity == "error"
    if expected:
        assert f"'{expected}'" in diagnostics[stated].message


@pytest.mark.parametrize("label", labels())
def test_the_canonical_position_of_every_declared_setting_is_not_misplaced(label):
    declaration = tools.declaration(label)
    for setting in declaration.settings:
        for path in setting.spec:
            spec = {"molecule": MOLECULE} | nest(path, "x")
            assert found(align(label, spec, {})) == {}, (label, path)


# -- Names another family member reads ------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "stated", "expected"),
    [
        ("boltz", "templates", "boltz_templates"),
        ("boltz", "constraint", "constraints"),
        ("protenix", "boltz_templates", "templates"),
        ("protenix", "constraints", "constraint"),
        ("opendde", "constraints", "constraint"),
    ],
)
def test_a_field_spelled_as_a_sibling_adapter_reads_it_is_refused(label, stated, expected):
    spec = {"molecule": MOLECULE, stated: [{"pdb": "t.pdb"}]}
    (error,) = found(align(label, spec, {})).values()
    assert error.subject == stated and f"'{expected}'" in error.message


@pytest.mark.parametrize(
    ("label", "spec"),
    [
        ("protenix", {"molecule": MOLECULE, "templates": {"A": "t.json"}, "constraint": {}}),
        ("opendde", {"molecule": MOLECULE, "constraint": {"contact": []}}),
        ("boltz", {"molecule": MOLECULE, "boltz_templates": [], "constraints": []}),
        (
            "ligandmpnn",
            {
                "backbone": "b.pdb",
                "seed": 1,
                "chains_to_design": ["C"],
                "model_type": "ligand_mpnn",
                "omit_AA": "",
                "temperature": 0.1,
                "batch_size": 2,
                "number_of_batches": 1,
            },
        ),
    ],
)
def test_the_consumers_canonical_specifications_are_not_misplaced(label, spec):
    assert found(align(label, spec, {})) == {}


# -- The descriptor -----------------------------------------------------------------------


def test_a_misplaced_entry_names_two_different_dotted_paths():
    from protrelay.contracts.roles import Declaration, Misplaced

    for bad in (("a", "a"), ("", "a"), ("a b", "c"), ("a", "c d")):
        with pytest.raises(ValueError):
            Misplaced(*bad)
    with pytest.raises(ValueError, match="Duplicate misplaced field"):
        Declaration("x", misplaced=(Misplaced("a", "b"), Misplaced("a", "c")))
    assert Misplaced("settings.dtype").expected == ""


# -- A contradiction between two declarations ------------------------------------------------


def test_a_protocol_that_contradicts_the_specification_names_the_field_it_contradicts():
    spec = boltz_spec(settings={"dtype": "fp32"})
    request = shard("boltz", spec, {"dtype": "bf16"})
    (conflict,) = [d for d in preflight(request) if d.code == "setting_conflict"]
    assert (conflict.severity, conflict.subject) == ("error", "members[0] dtype")
    assert "'bf16'" in conflict.message and "'fp32'" in conflict.message
    assert "'settings.dtype'" in conflict.message
    # The default, which no field states, is named as a default.
    (default,) = [
        d
        for d in preflight(shard("boltz", boltz_spec(), {"dtype": "fp32"}))
        if d.code == "setting_conflict"
    ]
    assert "defaults to 'bf16'" in default.message

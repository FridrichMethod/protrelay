import hashlib
import json
from pathlib import Path

import pytest

from protrelay.contracts import NativeInvocation, identity
from protrelay.execution import Coordinator, run_worker, task_identity
from protrelay.execution.protocol import input_evidence
from protrelay.execution.worker import _prepare, write_json


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def shard(inputs=(), backbone="/staged/a.pdb", **extra):
    return {
        "schema_version": 1,
        "shard_id": "design",
        "tool": "ligandmpnn",
        "protocol": {"dtype": "fp32"},
        "members": [
            {
                "member_id": "m",
                "spec": {"backbone": backbone, "seed": 5, "chains_to_design": ["A"]},
            }
        ],
        "inputs": [dict(i) for i in inputs],
        "requirements": {"size": 1, "stageable_sites": ["local"]},
        "timeout": 20,
        **extra,
    }


class _Adapter:
    @staticmethod
    def prepare(spec, workdir):
        raise AssertionError("a refused specification is never prepared")


def item(role, path, data=b"ATOM\n"):
    return {"role": role, "path": str(path), "sha256": sha(data)}


def validated(*args, **kwargs):
    return shard(*args, **kwargs) | {"execution_mode": "validated"}


# The hole: a relative or bare locator is neither rejected nor tied to task identity.


@pytest.mark.parametrize("locator", ["model.pdb", "sub/model.pdb", "~/model.pdb"])
def test_legacy_bare_locators_leave_content_outside_task_identity(tmp_path, locator):
    path = tmp_path / "model.pdb"
    path.write_bytes(b"one")
    legacy = shard(backbone=locator)
    before = task_identity(legacy)
    path.write_bytes(b"two")
    assert task_identity(legacy) == before


@pytest.mark.parametrize("locator", ["model.pdb", "sub/model.pdb", "~/model.pdb", "./a.pdb"])
def test_validated_rejects_a_locator_that_is_not_a_declared_input(locator):
    declared = [item("backbone", "/staged/a.pdb")]
    with pytest.raises(ValueError, match="backbone"):
        task_identity(validated(declared, backbone=locator))


def test_validated_rejects_a_basename_of_a_declared_input():
    with pytest.raises(ValueError, match="Unbound"):
        task_identity(validated([item("backbone", "/staged/a.pdb")], backbone="a.pdb"))


def test_unknown_execution_mode_is_rejected():
    with pytest.raises(ValueError, match="execution mode"):
        task_identity(shard() | {"execution_mode": "strict"})
    declared = [item("backbone", "/staged/a.pdb")]
    assert task_identity(shard(declared) | {"execution_mode": "legacy"}) == task_identity(
        shard(declared)
    )


def test_locator_and_artifact_reference_share_identity_and_content_changes_it():
    declared = [item("backbone", "/staged/a.pdb")]
    by_locator = task_identity(validated(declared))
    by_reference = task_identity(validated(declared, backbone={"$artifact": "backbone"}))
    assert by_locator == by_reference
    moved = [item("backbone", "/elsewhere/b.pdb")]
    assert task_identity(validated(moved, backbone={"$artifact": "backbone"})) == by_reference
    changed = [item("backbone", "/staged/a.pdb", b"other")]
    assert task_identity(validated(changed)) != by_reference
    assert by_reference != task_identity(shard(declared, backbone={"$artifact": "backbone"}))


def test_artifact_reference_must_name_a_declared_role():
    with pytest.raises(ValueError, match="Undeclared artifact role"):
        task_identity(validated([], backbone={"$artifact": "backbone"}))


def test_an_undeclared_role_is_refused_where_it_is_written_by_every_entry(tmp_path):
    """The refusal names the role, the member or unit and the field, and the declared roles."""
    declared = [item("backbone", "/staged/a.pdb")]
    ghost = {"$artifact": "ghost"}
    here = validated(declared, backbone=ghost)
    where = [
        "Undeclared artifact role 'ghost'",
        "members[0] backbone",
        "declared roles: ['backbone']",
    ]
    # A slot of a validated member, a field outside every slot, and a legacy shard.
    elsewhere = validated(declared)
    elsewhere["members"][0]["spec"]["note"] = {"nested": [ghost]}
    legacy = shard(declared, backbone=ghost)
    legacy_elsewhere = shard(declared)
    legacy_elsewhere["members"][0]["spec"]["note"] = ghost
    unit = validated([item("cif", "/staged/a.cif")]) | {"tool": "rfd4"}
    unit["members"][0]["spec"] = {"annotated_cif": {"$artifact": "cif"}}
    unit["unit_spec"] = {
        "seed": 5,
        "batch_size": 1,
        "members": [{"member_id": "m", "annotated_cif": ghost}],
    }
    cases = {
        "validated slot": (here, where),
        "validated other field": (
            elsewhere,
            ["Undeclared artifact role 'ghost'", "members[0].spec.note.nested[0]"],
        ),
        "legacy slot": (legacy, ["Undeclared artifact role 'ghost'", "members[0].spec.backbone"]),
        "legacy other field": (
            legacy_elsewhere,
            ["Undeclared artifact role 'ghost'", "members[0].spec.note"],
        ),
        "unit_spec": (
            unit,
            ["Undeclared artifact role 'ghost'", "unit_spec", "members[0].annotated_cif"],
        ),
    }
    for name, (document, fragments) in cases.items():
        with pytest.raises(ValueError) as caught:
            task_identity(document)
        for fragment in fragments:
            assert fragment in str(caught.value), (name, fragment, str(caught.value))
    # The worker's own check of a prepared specification locates it too.
    with pytest.raises(ValueError, match=r"'ghost'.*specification backbone"):
        _prepare(
            _Adapter(),
            {"backbone": ghost, "seed": 5},
            {"backbone": "/staged/a.pdb"},
            {},
            tmp_path / "work",
            {},
            validated_tool="ligandmpnn",
        )


def test_inputs_need_a_content_digest_and_a_consistent_path():
    bad = [{"role": "backbone", "path": "/staged/a.pdb"}]
    with pytest.raises(ValueError, match="sha256"):
        task_identity(validated(bad, backbone={"$artifact": "backbone"}))
    short = [{"role": "backbone", "path": "/staged/a.pdb", "sha256": "abc"}]
    with pytest.raises(ValueError, match="sha256"):
        task_identity(validated(short, backbone={"$artifact": "backbone"}))
    clash = [item("one", "/staged/a.pdb"), item("two", "/staged/a.pdb", b"other")]
    with pytest.raises(ValueError, match="different content"):
        task_identity(validated(clash, backbone={"$artifact": "one"}))


def test_one_file_under_two_roles_needs_an_explicit_reference_in_any_order():
    first, second = item("backbone", "/staged/a.pdb"), item("other", "/staged/a.pdb")
    for declared in ([first, second], [second, first]):
        with pytest.raises(ValueError, match="ambiguous"):
            task_identity(validated(declared))
    keys = {
        task_identity(validated(declared, backbone={"$artifact": "backbone"}))
        for declared in ([first, second], [second, first])
    }
    assert len(keys) == 1
    # The slot is explicit, so only the sweep over the rest of the specification can object.
    elsewhere = validated([first, second], backbone={"$artifact": "backbone"})
    assert task_identity(elsewhere)
    elsewhere["members"][0]["spec"]["note"] = "/staged/a.pdb"
    with pytest.raises(ValueError, match="ambiguous; supply"):
        task_identity(elsewhere)


def test_wildcard_and_nested_slots_are_bound():
    spec = {
        "molecule": {"components": []},
        "msa": {"A": {"unpaired": "/staged/a.a3m"}, "B": {"unpaired": "b.a3m"}},
    }
    document = shard([item("a3m", "/staged/a.a3m")]) | {"tool": "protenix"}
    document["members"][0]["spec"] = spec
    document["execution_mode"] = "validated"
    with pytest.raises(ValueError, match=r"msa\.B\.unpaired"):
        task_identity(document)
    spec["msa"]["B"]["unpaired"] = {"$artifact": "a3m"}
    key = task_identity(document)
    spec["msa"]["B"]["unpaired"] = "/staged/a.a3m"
    assert task_identity(document) == key


def test_inline_documents_are_allowed_only_where_declared():
    inline = {"max_trajectories": 1, "targets": []}
    document = shard() | {"tool": "bindcraft2", "execution_mode": "validated"}
    document["members"][0]["spec"] = {"native": inline}
    assert task_identity(document)
    document["tool"] = "ligandmpnn"
    document["members"][0]["spec"] = {"backbone": {"role": "x", "path": "/s/a.pdb"}}
    with pytest.raises(ValueError, match="reference"):
        task_identity(document)


def test_required_slot_must_be_present():
    document = validated()
    del document["members"][0]["spec"]["backbone"]
    with pytest.raises(ValueError, match="Missing declared file input"):
        task_identity(document)


def test_unit_spec_slots_are_bound():
    document = validated([item("cif", "/staged/a.cif")]) | {"tool": "rfd4"}
    document["members"][0]["spec"] = {"annotated_cif": {"$artifact": "cif"}}
    document["unit_spec"] = {
        "seed": 5,
        "batch_size": 1,
        "members": [{"member_id": "m", "annotated_cif": "rel/a.cif"}],
    }
    with pytest.raises(ValueError, match=r"unit_spec.*members\[0\]\.annotated_cif"):
        task_identity(document)
    document["unit_spec"]["members"][0]["annotated_cif"] = "/staged/a.cif"
    assert task_identity(document)


def test_register_rejects_an_unbound_validated_shard(tmp_path):
    campaign = Coordinator(tmp_path / "campaign.sqlite")
    with pytest.raises(ValueError, match="Unbound"):
        campaign.register(validated([item("backbone", "/staged/a.pdb")], backbone="a.pdb"))
    declared = [item("backbone", "/staged/a.pdb")]
    campaign.register(validated(declared, backbone={"$artifact": "backbone"}))


def test_worker_entry_rejects_an_unbound_validated_shard(tmp_path):
    document = validated(
        [item("backbone", "/staged/a.pdb")],
        backbone="a.pdb",
        attempt="a1",
        binding={"kind": "executable", "entrypoint": "python3"},
        output_dir=str(tmp_path / "out"),
    )
    path = tmp_path / "shard.json"
    write_json(path, document)
    with pytest.raises(ValueError, match="Unbound"):
        run_worker(path)
    assert not (tmp_path / "out").exists()


def test_prepare_refuses_unbound_specs_in_validated_mode(tmp_path):
    seen = []

    class Module:
        @staticmethod
        def prepare(spec, workdir):
            seen.append(spec)
            return NativeInvocation("ligandmpnn", (), str(workdir))

    spec = {"backbone": "a.pdb"}
    with pytest.raises(ValueError, match="Unbound"):
        _prepare(Module, spec, {}, {}, tmp_path, {}, validated_tool="ligandmpnn")
    assert not seen
    bound = {"backbone": {"$artifact": "backbone"}, "seed": 1}
    _prepare(Module, bound, {"backbone": "/x/a.pdb"}, {}, tmp_path, {}, validated_tool="ligandmpnn")
    assert seen[0]["backbone"] == "/x/a.pdb"
    _prepare(Module, spec, {}, {}, tmp_path, {})
    assert seen[1]["backbone"] == "a.pdb"


def test_worker_prepares_the_bound_specification(tmp_path, monkeypatch):
    import protrelay.runtime as runtime
    import protrelay.tools as tools
    from types import SimpleNamespace

    path = tmp_path / "a.pdb"
    path.write_bytes(b"ATOM\n")
    seen = []

    def prepare(spec, cwd):
        seen.append(spec["backbone"])
        return NativeInvocation("ligandmpnn", (), str(cwd))

    monkeypatch.setattr(tools, "adapter", lambda _: SimpleNamespace(prepare=prepare))
    monkeypatch.setattr(runtime, "run_resident", lambda *a, **k: [])
    document = validated(
        [item("backbone", path)],
        backbone=str(path),
        attempt="a1",
        binding={},
        output_dir=str(tmp_path / "out"),
    )
    manifest = tmp_path / "shard.json"
    write_json(manifest, document)
    run_worker(manifest)
    assert seen == [str(path.resolve())]


def test_evidence_report_labels_legacy_and_lists_validated_bindings():
    declared = [item("backbone", "/staged/a.pdb")]
    legacy = input_evidence(shard(declared))
    assert legacy["mode"] == "legacy"
    assert legacy["content_verification"] == "no content-verification evidence"
    assert [s["state"] for s in legacy["slots"]] == ["bound"]
    unbound = input_evidence(shard(declared, backbone="a.pdb"))
    assert unbound["slots"][0]["state"] == "unbound"
    assert unbound["content_verification"] == "no content-verification evidence"
    report = input_evidence(validated(declared))
    assert report["mode"] == "validated"
    assert report["content_verification"] == "declared file slots bound to input digests"
    assert report["slots"] == [
        {
            "scope": "members[0]",
            "field": "backbone",
            "kind": "structure",
            "state": "bound",
            "role": "backbone",
            "sha256": declared[0]["sha256"],
        }
    ]
    assert report["paths_named_inside_bound_documents_not_covered"] == []
    json.dumps(report)
    assert identity(report)


def design(tool, spec, inputs=()):
    document = shard(inputs) | {"tool": tool, "execution_mode": "validated"}
    document["members"][0]["spec"] = spec
    return document


NESTED = {
    "boltzgen": lambda p: {"native": {"entities": [{"file": {"path": p, "include": []}}]}},
    "pxdesign": lambda p: {"native": [{"name": "t", "condition": {"structure_file": p}}]},
    "bindcraft2": lambda p: {"native": {"targets": [{"target_path": p}]}},
    "rfd4": lambda p: {"source_spec": {"x": {"input": p, "contig": "A1-2"}}},
}


@pytest.mark.parametrize("tool", sorted(NESTED))
@pytest.mark.parametrize(
    "locator", ["target.cif", "sub/target.cif", "~/t.cif", "./t.cif", "../t.pdb", "a.json"]
)
def test_validated_rejects_a_path_nested_in_an_inline_document(tool, locator):
    with pytest.raises(ValueError, match="Unbound scientific file input"):
        task_identity(design(tool, NESTED[tool](locator)))


# The tools whose slot is an inline document: a string there is a path only by its form.
INLINE = ("boltzgen", "pxdesign")


@pytest.mark.parametrize("tool", INLINE)
@pytest.mark.parametrize("locator", ["~", "~/work/target", "~someone/target"])
def test_a_home_relative_string_is_a_path_whatever_its_suffix(tool, locator):
    with pytest.raises(ValueError, match="Unbound scientific file input"):
        task_identity(design(tool, NESTED[tool](locator)))


# A field that no adapter reads: there a string is a path only by its form.
UNREAD = {
    "boltzgen": lambda p: {"native": {"entities": [{"protein": {"id": "A"}}], "note": p}},
    "pxdesign": lambda p: {"native": [{"name": p}]},
}


@pytest.mark.parametrize("tool", INLINE)
def test_a_tilde_that_does_not_lead_is_not_a_path(tool):
    assert task_identity(design(tool, UNREAD[tool]("target~2")))


@pytest.mark.parametrize("tool", INLINE)
def test_a_bare_name_at_a_read_field_is_a_file_whatever_its_form(tool):
    # The adapter opens the file the field names, so a name with no suffix is still a file.
    read = {
        "boltzgen": lambda p: {"native": {"entities": [{"file": {"path": p}}]}},
        "pxdesign": lambda p: {"native": [{"condition": {"structure_file": p}}]},
    }
    with pytest.raises(ValueError, match="Unbound scientific file input"):
        task_identity(design(tool, read[tool]("target~2")))


UNDECLARED_NAMES = (
    "t.sdf t.mol2 w.npy w.npz w.pth w.pt w.pkl w.pickle m.a2m m.a3m s.faa s.fa s.fasta "
    "x.tsv x.csv x.txt x.json x.yaml x.yml w.ckpt w.safetensors T.PDB"
).split()


@pytest.mark.parametrize("name", UNDECLARED_NAMES)
def test_inline_path_detection_covers_common_scientific_suffixes(name):
    with pytest.raises(ValueError, match="Unbound scientific file input"):
        task_identity(design("boltzgen", NESTED["boltzgen"](name)))


@pytest.mark.parametrize("compression", [".gz", ".bz2", ".xz", ".zst", ".GZ"])
@pytest.mark.parametrize("name", ["t.cif", "m.a3m", "w.npz", "x.json", "t.sdf"])
def test_inline_path_detection_sees_through_compression_suffixes(name, compression):
    with pytest.raises(ValueError, match="Unbound scientific file input"):
        task_identity(design("boltzgen", NESTED["boltzgen"](name + compression)))


@pytest.mark.parametrize("value", ["sub/name", "A1-5/10-20", "model.gz", "v1.2", "tool/x", "1.5"])
def test_inline_path_detection_is_by_form_not_by_slash(value):
    spec = {"native": {"entities": [{"protein": {"id": value, "sequence": "80..140"}}]}}
    assert task_identity(design("boltzgen", spec))


@pytest.mark.parametrize("tool", sorted(NESTED))
def test_nested_document_paths_bind_to_declared_inputs(tool):
    declared = [item("target", "/staged/t.cif", b"one")]
    by_locator = task_identity(design(tool, NESTED[tool]("/staged/t.cif"), declared))
    by_reference = task_identity(design(tool, NESTED[tool]({"$artifact": "target"}), declared))
    assert by_locator == by_reference
    relocated = [item("target", "/elsewhere/u.cif", b"one")]
    assert task_identity(design(tool, NESTED[tool]({"$artifact": "target"}), relocated)) == (
        by_reference
    )
    changed = [item("target", "/staged/t.cif", b"two")]
    assert task_identity(design(tool, NESTED[tool]({"$artifact": "target"}), changed)) != (
        by_reference
    )


def test_inline_documents_keep_their_non_path_values():
    spec = {"native": {"entities": [{"protein": {"id": "B", "sequence": "80..140"}}], "n": 2}}
    assert task_identity(design("boltzgen", spec))


def test_worker_side_check_also_rejects_nested_paths():
    from protrelay.execution.protocol import check_bound_spec

    check_bound_spec("boltzgen", NESTED["boltzgen"]({"$artifact": "t"}), {"t": "/x/t.cif"})
    with pytest.raises(ValueError, match="Unbound scientific file input"):
        check_bound_spec("boltzgen", NESTED["boltzgen"]("t.cif"), {"t": "/x/t.cif"})


def test_report_lists_bound_documents_whose_named_paths_are_not_covered():
    declared = [item("native", "/staged/design.yaml", b"entities: []\n")]
    report = input_evidence(design("boltzgen", {"native": "/staged/design.yaml"}, declared))
    assert report["content_verification"] == "declared file slots bound to input digests"
    assert report["paths_named_inside_bound_documents_not_covered"] == [
        {"scope": "members[0]", "field": "native", "reason": "absent"}
    ]
    document = design("boltzgen", NESTED["boltzgen"]({"$artifact": "t"}), [item("t", "/t.cif")])
    inline = input_evidence(document)
    assert inline["paths_named_inside_bound_documents_not_covered"] == []

import hashlib

import pytest

from protrelay.contracts import WireError
from protrelay.execution import Coordinator, task_identity
from tests.input_evidence import input_evidence


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def shard(inputs=(), backbone=None, **extra):
    return {
        "schema_version": 2,
        "kind": "shard",
        "shard_id": "design",
        "tool": "ligandmpnn",
        "protocol": {"seed": 5},
        "members": [
            {
                "member_id": "m",
                "spec": {
                    "backbone": {"$artifact": "backbone"} if backbone is None else backbone,
                    "seed": 5,
                    "chains_to_design": ["A"],
                },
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


def test_portable_file_slots_require_a_named_role_and_bind_only_its_digest(tmp_path):
    source = item("backbone", "/staged/a.pdb")
    with pytest.raises(ValueError, match="Unbound"):
        task_identity(shard([source], backbone=source["path"]))
    with pytest.raises(ValueError, match="Undeclared artifact role"):
        task_identity(shard([source], backbone={"$artifact": "absent"}))
    original = shard([source])
    key = task_identity(original)
    assert task_identity(shard([source | {"path": "/deployment/backbone.pdb"}])) == key
    assert task_identity(shard([source | {"sha256": "0" * 64}])) != key
    renamed = source | {"role": "parent"}
    assert task_identity(shard([renamed], backbone={"$artifact": "parent"})) != key
    assert task_identity(original | {"protocol": {"seed": 8}}) != key
    assert input_evidence(original)["slots"][0]["sha256"] == source["sha256"]
    ledger = Coordinator(tmp_path / "c.sqlite")
    with pytest.raises(ValueError, match="Unbound"):
        ledger.register(shard([source], backbone=source["path"]))


def test_optional_inputs_and_ordered_unit_members():
    doc = design("rfd4", {"dtype": "bf16", "seed": 4}, [])
    doc["members"] = [{"member_id": "b"}, {"member_id": "a"}]
    doc["unit_spec"] = {"members": list(doc["members"]), "seed": 4, "batch_size": 1}
    key = task_identity(doc)
    del doc["inputs"]
    assert task_identity(doc) == key
    doc["unit_spec"]["members"].reverse()
    with pytest.raises(ValueError, match="ordered members"):
        task_identity(doc)
    doc["members"].reverse()
    assert task_identity(doc) != key
    doc["members"][0]["spec"] = {}
    with pytest.raises(ValueError, match="spec"):
        task_identity(doc)


def test_a_tool_without_ordered_units_refuses_a_unit_specification():
    doc = shard([]) | {"members": [{"member_id": "m"}]}
    doc["unit_spec"] = {"members": list(doc["members"]), "seed": 5, "batch_size": 1}
    with pytest.raises(WireError, match="ligandmpnn runs no ordered units") as error:
        task_identity(doc)
    assert error.value.field == "unit_spec"


def design(tool, spec, inputs=()):
    document = shard(inputs) | {"tool": tool, "protocol": {"dtype": "bf16"}}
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
    with pytest.raises(ValueError, match="Unbound"):
        task_identity(design(tool, NESTED[tool]("/staged/t.cif"), declared))
    by_reference = task_identity(design(tool, NESTED[tool]({"$artifact": "target"}), declared))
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
    report = input_evidence(design("boltzgen", {"native": {"$artifact": "native"}}, declared))
    assert report["content_verification"] == "declared file slots bound to input digests"
    assert report["paths_named_inside_bound_documents_not_covered"] == [
        {"scope": "members[0].spec", "field": "native", "reason": "absent"}
    ]
    document = design("boltzgen", NESTED["boltzgen"]({"$artifact": "t"}), [item("t", "/t.cif")])
    inline = input_evidence(document)
    assert inline["paths_named_inside_bound_documents_not_covered"] == []


def test_portable_rfd4_snapshot_must_come_from_its_binding():
    with pytest.raises(ValueError, match="model_snapshot"):
        task_identity(design("rfd4", {"model_snapshot": "/host/model"}))


OTHER_RECORD = {"path": "/other/model.pt", "sha256": "0" * 64, "size": 0}


@pytest.mark.parametrize(
    ("tool", "spec", "field"),
    [
        ("rfd4", {"runtime": {"bundle_dir": "/unverified"}}, "runtime.bundle_dir"),
        ("ligandmpnn", {"source_dir": "/other/vendor"}, "source_dir"),
        ("ligandmpnn", {"checkpoint": "/other/weights"}, "checkpoint"),
        ("saprotdg", {"foldseek": "/other/bin"}, "foldseek"),
        ("esm3dg", {"foldseek": "/other/bin"}, "foldseek"),
        ("esm3dg", {"weights": "/other/weights"}, "weights"),
        ("opendde", {"runtime": {"assets": {"checkpoint": OTHER_RECORD}}}, "runtime.assets"),
    ],
)
def test_standalone_deployment_locators_cannot_override_a_shard_binding(tool, spec, field):
    doc = design(tool, spec)
    if tool == "opendde":
        doc["protocol"]["model_assets"] = "a" * 64
    with pytest.raises(ValueError, match="provided by the runtime binding") as caught:
        task_identity(doc)
    assert field in str(caught.value)


def test_registered_model_selectors_remain_portable_for_an_opendde_member():
    from protrelay import revisions

    revision = revisions.lock("opendde").sole()
    doc = design("opendde", {"runtime": {"model_name": "opendde_v1", "source_sha": revision.sha}})
    doc["protocol"].update(dtype="bf16", model_assets="a" * 64)
    key = task_identity(doc)
    doc["members"][0]["spec"]["runtime"]["model_name"] = "opendde_v2"
    assert task_identity(doc) != key

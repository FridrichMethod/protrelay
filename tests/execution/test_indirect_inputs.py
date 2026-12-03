"""Files an adapter reads through a bound document are bound, or the shard is refused.

Fixture evidence only: nothing here starts a native process. Every case enters through the
public registration, identity, preflight or preparation entries of a validated shard.
"""

import json
import os
from pathlib import Path

import pytest

from protrelay.contracts import file_digest
from protrelay.execution import Coordinator, preflight, task_identity
from protrelay.execution.protocol import input_evidence
from protrelay.execution.worker import _prepare
from protrelay.tools import adapter

ATOM = "ATOM      1  CA  {} A   1       1.000   2.000   3.000  1.00 10.00           C\nEND\n"
BINDING = {
    "native": {
        "source_dir": "/site/source",
        "source_sha": "a" * 40,
        "af_params_dir": "/site/af",
        "mpnn_checkpoint": "/site/mpnn",
        "asset_inventory": {},
    }
}
SEQUENCES = [{"protein": {"id": "A", "sequence": "AGT", "msa": "empty"}}]
MOLECULE = {
    "components": [{"instance_id": "A", "role": "sample", "kind": "protein", "value": "AGT"}]
}


def declared(role, path):
    return {"role": role, "path": str(path), "sha256": file_digest(Path(path))}


def validated(tool, spec, inputs=(), protocol=None):
    return {
        "schema_version": 1,
        "execution_mode": "validated",
        "tool": tool,
        "shard_id": "indirect",
        "members": [{"member_id": "m", "spec": spec}],
        "protocol": protocol or {"dtype": "fp32"},
        "inputs": list(inputs),
        "timeout": 1,
        "requirements": {"size": 1, "stageable_sites": ["local"]},
        "output_dir": "/scratch/out",
    }


def errors(found):
    return [d for d in found if d.severity == "error"]


def prepare(shard, workdir, binding=None):
    """Prepare the first canonical member the way the worker does, from the staged inputs."""
    from protrelay.execution.protocol import bind_shard

    members, _, _ = bind_shard(shard)
    staged = {i["role"]: str(Path(i["path"]).resolve()) for i in shard["inputs"]}
    return _prepare(
        adapter(shard["tool"]),
        members[0],
        staged,
        binding or {},
        workdir,
        shard["protocol"],
        validated_tool=shard["tool"],
    )


# -- BindCraft2: the settings document names the target structure --


@pytest.fixture
def bindcraft(tmp_path):
    target = tmp_path / "target.pdb"
    target.write_text(ATOM.format("GLY"))
    native = tmp_path / "native.json"
    native.write_text(
        json.dumps({"max_trajectories": 1, "targets": [{"target_path": str(target)}]})
    )
    return tmp_path, native, target


def bindcraft_shard(native, extra=()):
    spec = {"native": {"$artifact": "native"}, "member_id": "m", "seed": 1}
    return validated("bindcraft2", spec, [declared("native", native), *extra])


def test_a_bound_document_may_not_name_an_undeclared_file(bindcraft):
    _, native, target = bindcraft
    shard = bindcraft_shard(native)
    # The document is bound by digest, the structure it names is not: both contents of the
    # target would give one task identity.
    for residue in ("GLY", "ALA"):
        target.write_text(ATOM.format(residue))
        with pytest.raises(ValueError, match="Unbound scientific file input") as refused:
            task_identity(shard)
        assert str(target) in str(refused.value) and "native" in str(refused.value)


def test_registration_and_preflight_and_preparation_refuse_the_same_shard(bindcraft):
    root, native, target = bindcraft
    shard = bindcraft_shard(native)
    with pytest.raises(ValueError, match="Unbound scientific file input"):
        Coordinator(root / "campaign.sqlite").register(
            shard | {"requirements": {"size": 1, "stageable_sites": ["local"]}}
        )
    (error,) = errors(preflight(shard))
    assert str(target) in error.message and "native" in error.message
    # The staged document names the file too, even when the identity was never computed.
    from protrelay.execution.protocol import check_bound_spec

    with pytest.raises(ValueError, match="Unbound scientific file input"):
        check_bound_spec("bindcraft2", shard["members"][0]["spec"], {"native": str(native)})


def test_declaring_the_named_file_binds_its_content_to_the_task_identity(bindcraft):
    root, native, target = bindcraft
    keys = {}
    for residue in ("GLY", "ALA"):
        target.write_text(ATOM.format(residue))
        shard = bindcraft_shard(native, [declared("target", target)])
        assert errors(preflight(shard)) == []
        keys[residue] = task_identity(shard)
    assert keys["GLY"] != keys["ALA"]
    report = input_evidence(shard)
    row = next(r for r in report["slots"] if r.get("document") == "native")
    assert (row["role"], row["sha256"], row["state"]) == (
        "target",
        file_digest(target),
        "bound",
    )
    assert row["field"] == "native.targets[0].target_path"
    assert report["paths_named_inside_bound_documents_not_covered"] == []
    # The prepared request reads the declared bytes.
    inv = prepare(shard, root / "work", BINDING)
    assert json.loads(Path(inv.argv[inv.argv.index("--settings") + 1]).read_text())["targets"] == [
        {"target_path": str(target.resolve())}
    ]


def test_restaging_a_document_of_one_size_and_time_reads_the_bytes_that_are_there(bindcraft):
    """Each staged document is read as written, whatever another one at its path held before.

    Staging copies a file with its modification time, and the files of one release archive
    carry one time, so a path can hold documents of one size and time in turn within a process.
    """
    root, native, _ = bindcraft
    keys = {}
    for batch, residue in (("A", "GLY"), ("B", "ALA")):
        target = root / f"target{batch}.pdb"
        target.write_text(ATOM.format(residue))
        native.write_text(
            json.dumps({"max_trajectories": 1, "targets": [{"target_path": str(target)}]})
        )
        os.utime(native, (1700000000, 1700000000))
        shard = bindcraft_shard(native, [declared("target", target)])
        assert errors(preflight(shard)) == []
        slots = input_evidence(shard)["slots"]
        document = next(r for r in slots if r["field"] == "native")
        assert (document["sha256"], document["inspection"]) == (file_digest(native), "inspected")
        named = next(r for r in slots if r.get("document") == "native")
        assert (named["role"], named["sha256"]) == ("target", file_digest(target))
        inv = prepare(shard, root / f"work{batch}", BINDING)
        settings = Path(inv.argv[inv.argv.index("--settings") + 1])
        assert json.loads(settings.read_text())["targets"] == [
            {"target_path": str(target.resolve())}
        ]
        keys[batch] = task_identity(shard)
    assert native.stat().st_mtime_ns == 1700000000 * 10**9
    assert keys["A"] != keys["B"]


def test_a_document_that_the_host_cannot_inspect_is_reported_as_declared_only(bindcraft):
    root, native, _ = bindcraft
    shard = bindcraft_shard(native)
    shard["inputs"][0]["path"] = str(root / "elsewhere" / "native.json")
    assert task_identity(shard)
    assert errors(preflight(shard)) == []
    report = input_evidence(shard)
    assert report["paths_named_inside_bound_documents_not_covered"] == [
        {"scope": "members[0]", "field": "native", "reason": "absent"}
    ]
    # A local file with other bytes is not the declared document either.
    native.write_text("{}")
    shard["inputs"][0]["path"] = str(native)
    assert errors(preflight(shard)) == []
    assert input_evidence(shard)["paths_named_inside_bound_documents_not_covered"] == [
        {"scope": "members[0]", "field": "native", "reason": "digest_differs"}
    ]


def test_remote_style_preflight_opens_no_file_when_none_is_present(bindcraft, monkeypatch):
    root, native, _ = bindcraft
    shard = bindcraft_shard(native)
    shard["inputs"][0]["path"] = str(root / "remote" / "native.json")
    opened = []
    real = Path.open
    monkeypatch.setattr(
        Path, "open", lambda self, *a, **k: opened.append(self) or real(self, *a, **k)
    )
    assert errors(preflight(shard)) == []
    assert opened == []


def test_a_document_file_cannot_carry_artifact_references(bindcraft):
    _, native, target = bindcraft
    native.write_text(
        json.dumps({"max_trajectories": 1, "targets": [{"target_path": {"$artifact": "target"}}]})
    )
    shard = bindcraft_shard(native, [declared("target", target)])
    with pytest.raises(ValueError, match=r"native.*\$artifact"):
        task_identity(shard)


def test_a_document_that_is_no_settings_document_is_refused_by_every_entry(bindcraft):
    root, native, _ = bindcraft
    native.write_text("{ not json")
    shard = bindcraft_shard(native)
    # The adapter would reject the bytes, so the identity, registration and preflight refuse
    # them where they are held, with the located reason the worker gives.
    with pytest.raises(ValueError, match="cannot be inspected: unparseable"):
        task_identity(shard)
    (error,) = errors(preflight(shard))
    assert "unparseable" in error.message and "'native'" in error.message
    with pytest.raises(ValueError, match="cannot be inspected: unparseable"):
        prepare(shard, root / "work", BINDING)
    # A host that does not hold the file leaves the question to the host that runs the job.
    shard["inputs"][0]["path"] = str(root / "elsewhere" / "native.json")
    assert task_identity(shard)
    assert input_evidence(shard)["paths_named_inside_bound_documents_not_covered"] == [
        {"scope": "members[0]", "field": "native", "reason": "absent"}
    ]


def test_a_relocated_named_file_changes_the_document_and_so_the_identity(bindcraft):
    # A document file names its inputs by its own bytes, so only an inline document is portable.
    root, native, target = bindcraft
    first = task_identity(bindcraft_shard(native, [declared("target", target)]))
    moved = root / "moved.pdb"
    moved.write_bytes(target.read_bytes())
    other = root / "native-moved.json"
    other.write_text(json.dumps({"max_trajectories": 1, "targets": [{"target_path": str(moved)}]}))
    assert task_identity(bindcraft_shard(other, [declared("target", moved)])) != first


def test_an_inline_document_is_portable_across_paths_and_follows_content(bindcraft):
    root, _, _ = bindcraft
    keys = []
    for name, residue in (("a.pdb", "GLY"), ("deeper/b.pdb", "GLY"), ("c.pdb", "ALA")):
        path = root / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(ATOM.format(residue))
        spec = {
            "native": {"max_trajectories": 1, "targets": [{"target_path": {"$artifact": "t"}}]},
            "member_id": "m",
            "seed": 1,
        }
        shard = validated("bindcraft2", spec, [declared("t", path)])
        assert errors(preflight(shard)) == []
        keys.append(task_identity(shard))
    assert keys[0] == keys[1] != keys[2]


def test_direct_preparation_keeps_accepting_local_paths(bindcraft):
    root, native, target = bindcraft
    inv = adapter("bindcraft2").prepare(
        {
            "native": str(native),
            "member_id": "m",
            "seed": 1,
            "runtime": BINDING["native"],
        },
        root / "direct",
    )
    settings = json.loads(Path(inv.argv[inv.argv.index("--settings") + 1]).read_text())
    assert settings["targets"][0]["target_path"] == str(target)


def test_legacy_shards_keep_their_label_and_listing(bindcraft):
    _, native, _ = bindcraft
    shard = bindcraft_shard(native) | {"execution_mode": "legacy"}
    report = input_evidence(shard)
    assert report["content_verification"] == "no content-verification evidence"
    assert report["paths_named_inside_bound_documents_not_covered"] == [
        {"scope": "members[0]", "field": "native"}
    ]
    assert task_identity(shard)


def test_preflight_says_which_documents_it_did_not_inspect(bindcraft):
    root, native, _ = bindcraft
    shard = bindcraft_shard(native)
    shard["inputs"][0]["path"] = str(root / "remote" / "native.json")
    (note,) = [d for d in preflight(shard) if d.code == "document_not_inspected"]
    assert (note.severity, note.subject) == ("info", "members[0] native")
    assert "absent" in note.message and "'native'" in note.message
    assert [
        d for d in preflight(bindcraft_shard(native)) if d.code == "document_not_inspected"
    ] == []


# -- Every adapter whose settings document names a file --

STRUCTURE = "data_t\n#\n"


def yaml_text(content):
    import yaml

    return yaml.safe_dump(content)


DOCUMENTS = {
    # tool -> (document slot of the specification, suffix, serializer, document naming a file)
    "boltzgen": (
        "native",
        ".yaml",
        yaml_text,
        lambda p: {"entities": [{"file": {"path": p, "include": []}}]},
    ),
    "pxdesign": (
        "native",
        ".json",
        json.dumps,
        lambda p: [{"name": "t", "condition": {"structure_file": p}}],
    ),
    "rfd4": (
        "source_spec",
        ".json",
        json.dumps,
        lambda p: {"example": {"input": p, "contig": "A1-2"}},
    ),
    "bindcraft2": (
        "native",
        ".json",
        json.dumps,
        lambda p: {"max_trajectories": 1, "targets": [{"target_path": p}]},
    ),
}


def document_shard(tool, root, name, content, bound=True):
    slot, suffix, dump, build = DOCUMENTS[tool]
    target = root / name
    target.write_text(content)
    document = root / f"document-{name}{suffix}"
    document.write_text(dump(build(str(target))))
    inputs = [declared("doc", document)] + ([declared("target", target)] if bound else [])
    shard = validated(tool, {slot: {"$artifact": "doc"}}, inputs, {"dtype": "bf16"})
    return shard, target


@pytest.mark.parametrize("tool", sorted(DOCUMENTS))
def test_every_document_adapter_refuses_a_named_file_that_is_not_declared(tool, tmp_path):
    shard, target = document_shard(tool, tmp_path, "t.cif", STRUCTURE, bound=False)
    with pytest.raises(ValueError, match="Unbound scientific file input") as refused:
        task_identity(shard)
    assert str(target) in str(refused.value)
    assert errors(preflight(shard))


@pytest.mark.parametrize("tool", sorted(DOCUMENTS))
def test_every_document_adapter_binds_a_declared_named_file_by_content(tool, tmp_path):
    first, _ = document_shard(tool, tmp_path, "t.cif", STRUCTURE)
    assert errors(preflight(first)) == []
    other, _ = document_shard(tool, tmp_path, "t.cif", STRUCTURE + "# changed\n")
    # The document bytes are unchanged; the named file's bytes are not.
    assert first["inputs"][0] == other["inputs"][0]
    assert task_identity(first) != task_identity(other)
    rows = [r for r in input_evidence(first)["slots"] if r.get("document") == "doc"]
    assert [(r["role"], r["state"]) for r in rows] == [("target", "bound")]
    assert input_evidence(first)["paths_named_inside_bound_documents_not_covered"] == []

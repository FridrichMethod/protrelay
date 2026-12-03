"""A template file named in a Boltz native request is bound to the task identity.

Fixture evidence only: nothing here starts a native process. Every case enters through the
public identity, preflight or preparation entries of a validated shard.
"""

import hashlib
import json
from pathlib import Path

import pytest

from protrelay.contracts import file_digest
from protrelay.execution import preflight, task_identity
from protrelay.execution.protocol import bind_shard, input_evidence
from protrelay.execution.worker import _prepare
from protrelay.tools import adapter

SEQUENCES = [{"protein": {"id": "A", "sequence": "AGT", "msa": "empty"}}]
MOLECULE = {
    "components": [{"instance_id": "A", "role": "sample", "kind": "protein", "value": "AGT"}]
}


def declared(role, path):
    return {"role": role, "path": str(path), "sha256": file_digest(Path(path))}


def validated(spec, inputs=()):
    return {
        "schema_version": 1,
        "execution_mode": "validated",
        "tool": "boltz",
        "shard_id": "indirect",
        "members": [{"member_id": "m", "spec": spec}],
        "protocol": {"dtype": "bf16"},
        "inputs": list(inputs),
        "timeout": 1,
        "requirements": {"size": 1, "stageable_sites": ["local"]},
        "output_dir": "/scratch/out",
    }


def errors(found):
    return [d for d in found if d.severity == "error"]


def prepare(shard, workdir):
    """Prepare the canonical member the way the worker does, from the staged inputs."""
    members, _, _ = bind_shard(shard)
    staged = {i["role"]: str(Path(i["path"]).resolve()) for i in shard["inputs"]}
    return _prepare(
        adapter("boltz"), members[0], staged, {}, workdir, shard["protocol"], validated_tool="boltz"
    )


def boltz_spec(template, extra=None):
    native = {
        "version": 1,
        "sequences": SEQUENCES,
        "templates": [{"pdb": template, "chain_id": "A"}],
    }
    return {"molecule": MOLECULE, "settings": {"dtype": "bf16"}, "native": native, **(extra or {})}


@pytest.fixture
def template(tmp_path):
    path = tmp_path / "external.pdb"
    path.write_text("REMARK one\n")
    return path


def test_a_template_named_in_the_native_request_must_be_declared(template):
    shard = validated(boltz_spec(str(template)))
    with pytest.raises(
        ValueError, match=r"Unbound scientific file input.*native\.templates\[0\]\.pdb"
    ):
        task_identity(shard)
    (error,) = errors(preflight(shard))
    assert "native.templates[0].pdb" in error.message and str(template) in error.message
    relative = validated(boltz_spec("external.pdb"))
    with pytest.raises(ValueError, match=r"native\.templates\[0\]\.pdb"):
        task_identity(relative)


def test_a_declared_template_follows_its_content_and_not_its_path(template, tmp_path):
    def shard(path):
        spec = boltz_spec({"$artifact": "tmpl"})
        return validated(spec, [declared("tmpl", path)])

    first = shard(template)
    assert errors(preflight(first)) == []
    key = task_identity(first)
    moved = tmp_path / "relocated" / "other-name.pdb"
    moved.parent.mkdir()
    moved.write_bytes(template.read_bytes())
    assert task_identity(shard(moved)) == key
    template.write_text("REMARK two\n")
    assert task_identity(shard(template)) != key
    # The locator form and the reference form are one identity.
    locator = validated(boltz_spec(str(template)), [declared("tmpl", template)])
    assert task_identity(locator) == task_identity(shard(template))
    row = next(r for r in input_evidence(locator)["slots"] if "templates" in r["field"])
    assert (row["field"], row["kind"], row["state"], row["role"]) == (
        "native.templates[0].pdb",
        "template",
        "bound",
        "tmpl",
    )


def test_the_prepared_request_names_the_declared_template(template, tmp_path):
    shard = validated(boltz_spec({"$artifact": "tmpl"}), [declared("tmpl", template)])
    inv = prepare(shard, tmp_path / "work")
    request = json.loads(Path(inv.settings["resident"]["request"]["input"]).read_text())
    assert request["templates"] == [{"pdb": str(template.resolve()), "chain_id": "A"}]


def test_template_declarations_alone_need_no_file_on_the_checking_host(tmp_path):
    spec = boltz_spec({"$artifact": "tmpl"})
    shard = validated(
        spec,
        [
            {
                "role": "tmpl",
                "path": str(tmp_path / "absent.pdb"),
                "sha256": hashlib.sha256(b"x").hexdigest(),
            }
        ],
    )
    assert errors(preflight(shard)) == []
    assert task_identity(shard)


def test_legacy_shards_may_still_name_an_undeclared_template():
    shard = validated(boltz_spec("external.pdb"))
    shard["execution_mode"] = "legacy"
    assert task_identity(shard)
    assert input_evidence(shard)["content_verification"] == "no content-verification evidence"

"""Exercise scientific document relocation through a local Kit staging fixture."""

import json
import shutil
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from protrelay.contracts import Artifact
from protrelay.contracts.attempts import Assignment
from protrelay.execution.protocol import bind_shard
from protrelay.execution.worker import task_identity
from protrelay.integrations.sherlock_kit import stage_workers


def input_files(root, *, absolute=False):
    for path in ("designs", "scaffolds", "structures"):
        (root / path).mkdir(parents=True)
    root_yaml = root / "designs" / "native.yaml"
    scaffold = root / "scaffolds" / "scaffold.yaml"
    backbone = root / "structures" / "example.cif"
    locator = str(scaffold) if absolute else "../scaffolds/scaffold.yaml"
    root_yaml.write_text(f"entities: [{{file: {{path: {locator}}}}}]\n")
    scaffold.write_text("path: ../structures/example.cif\n")
    backbone.write_text("data_example\n#\n")
    return {
        "design": Artifact.from_path("design", root_yaml),
        "scaffold": Artifact.from_path("scaffold", scaffold),
        "source": Artifact.from_path("source", backbone),
    }


def assignment(native, inputs):
    shard = {
        "schema_version": 2,
        "kind": "shard",
        "shard_id": "design",
        "tool": "boltzgen",
        "protocol": {"dtype": "bf16"},
        "members": [{"member_id": "m", "spec": {"native": native}}],
        "inputs": [asdict(a) for a in inputs.values()],
    }
    return Assignment("attempt", "testsite", "design", task_identity(shard), shard, ("m",))


def stage(tmp_path, work, client):
    return stage_workers(
        client,
        work,
        remote_inputs=str(tmp_path / "remote-inputs"),
        remote_outputs="/outputs",
        local_scratch=tmp_path,
    )


def test_nested_native_documents_keep_relative_references_bytes_and_scientific_identity(tmp_path):
    source_root = tmp_path / "original"
    inputs = input_files(source_root)
    work = assignment({"$artifact": "design"}, inputs)
    client = SimpleNamespace(profile=SimpleNamespace(site="testsite"), stage=shutil.copytree)
    sent = stage(tmp_path, work, client)
    document = json.loads(Path(sent.manifests[0]).read_bytes())
    # Hide the original layout to model an independent deployment filesystem.
    source_root.rename(tmp_path / "removed-from-site")
    assert task_identity(document) == work.task_id
    _, evidence = bind_shard(document, strict=True)
    assert {(row["document"], row["role"]) for row in evidence if "document" in row} == {
        ("design", "scaffold"), ("scaffold", "source")
    }
    for row in document["inputs"]:
        assert Artifact(**row).verify().is_file()
        assert row["sha256"] == inputs[row["role"]].sha256


def test_absolute_native_reference_fails_before_transport_and_inline_role_recovers(tmp_path):
    inputs = input_files(tmp_path / "original", absolute=True)
    client = SimpleNamespace(
        profile=SimpleNamespace(site="testsite"),
        stage=lambda *args: pytest.fail("transferred a nonportable bundle"),
    )
    with pytest.raises(ValueError, match="cannot be relocated.*Unbound scientific file input"):
        stage(tmp_path, assignment({"$artifact": "design"}, inputs), client)

    # An inline root uses a role for the path that was absolute in the external YAML.
    del inputs["design"]
    native = {"entities": [{"file": {"path": {"$artifact": "scaffold"}}}]}
    work = assignment(native, inputs)
    client.stage = shutil.copytree
    sent = stage(tmp_path, work, client)
    document = json.loads(Path(sent.manifests[0]).read_bytes())
    assert task_identity(document) == work.task_id
    _, evidence = bind_shard(document, strict=True)
    assert any(row.get("document") == "scaffold" and row["role"] == "source" for row in evidence)


def test_equal_basenames_from_separate_directories_retain_distinct_role_digests(tmp_path):
    root = tmp_path / "original"
    native = {"entities": []}
    inputs = {}
    for chain in ("a", "b"):
        base = root / chain
        base.mkdir(parents=True)
        structure = base / "shape.cif"
        structure.write_text(f"data_{chain}\n#\n")
        scaffold = base / "include.yaml"
        scaffold.write_text("path: shape.cif\n")
        for role, path in ((chain + "-structure", structure), (chain + "-include", scaffold)):
            inputs[role] = Artifact.from_path(role, path)
        native["entities"].append({"file": {"path": {"$artifact": chain + "-include"}}})
    work = assignment(native, inputs)
    client = SimpleNamespace(profile=SimpleNamespace(site="testsite"), stage=shutil.copytree)
    sent = stage(tmp_path, work, client)
    document = json.loads(Path(sent.manifests[0]).read_bytes())
    assert len({row["path"] for row in document["inputs"]}) == 4
    _, slots = bind_shard(document, strict=True)
    assert {(row["document"], row["role"]) for row in slots if "document" in row} == {
        ("a-include", "a-structure"), ("b-include", "b-structure")
    }
    corrupt = next(row for row in document["inputs"] if row["role"] == "a-structure")
    Path(corrupt["path"]).write_text("different bytes")
    with pytest.raises(ValueError, match="Content changed"):
        Artifact(**corrupt).verify()


def test_relative_reference_to_undeclared_file_never_reaches_transport(tmp_path):
    root = tmp_path / "original"
    inputs = input_files(root)
    work = assignment({"$artifact": "design"}, inputs)
    # The workstation still has the file, but the controller removed its declared role.
    work.shard["inputs"] = [row for row in work.shard["inputs"] if row["role"] != "source"]
    client = SimpleNamespace(
        profile=SimpleNamespace(site="testsite"),
        stage=lambda *args: pytest.fail("transferred an undeclared input"),
    )
    with pytest.raises(ValueError, match="Unbound scientific file input"):
        stage(tmp_path, work, client)

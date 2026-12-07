"""collect_returns reads one return document from one read of its bytes.

Fixture evidence: the transfer is a local copy that follows Kit's payload contract.
"""

import json
import shutil
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from protrelay.contracts import Artifact, ToolResult, identity
from protrelay.contracts.attempts import Assignment
from protrelay.execution.checkpoints import checkpoint_return
from protrelay.integrations.sherlock_kit import ReturnLocation, collect_returns

PROTOCOL = {"dtype": "fp32"}


def scenario(tmp_path):
    assignment = Assignment(
        "a-token", "sherlock", "s", "task", {"tool": "opendde", "protocol": PROTOCOL}, ("m",)
    )
    location = ReturnLocation(str(tmp_path / "cluster"), tmp_path / "workstation")
    ((remote, _),) = location.dirs(assignment)
    head = {
        "schema_version": 2,
        "kind": "worker_result",
        "shard_id": "s",
        "task_id": "task",
        "attempt": "a-token",
        "protocol_id": identity(PROTOCOL),
    }
    result = asdict(ToolResult("m", "opendde", "complete"))
    checkpoint_return(head | {"results": [result]}, {"directory": remote, "roles": []})
    return assignment, location, head, result


def client(rewrite=None, after=None):
    """A client whose pull copies the payload; ``rewrite`` edits return.json before the receipt
    is taken and ``after`` edits it afterwards."""

    def pull(address, destination):
        source = Path(address)
        for line in (source / "SHA256SUMS").read_text().splitlines():
            _, name = line.split("  ", 1)
            target = destination / name
            target.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(source / name, target)
        if rewrite:
            with open(destination / "return.json", "wb") as stream:
                stream.write(rewrite())
        files = {}
        for path in destination.rglob("*"):
            if path.is_file():
                with open(path, "rb") as stream:
                    files[path.relative_to(destination).as_posix()] = sha256(
                        stream.read()
                    ).hexdigest()
        if after:
            with open(destination / "return.json", "wb") as stream:
                stream.write(after())
        return {"files": files}

    return SimpleNamespace(pull=pull)


def test_the_unmodified_return_joins(tmp_path):
    assignment, location, head, _ = scenario(tmp_path)
    returned = collect_returns(client(), assignment, location)
    assert [r["member_id"] for r in returned["results"]] == ["m"]
    assert returned | {"results": []} == head | {"results": []}


def test_return_json_is_read_once(tmp_path, monkeypatch):
    assignment, location, _, _ = scenario(tmp_path)
    reads = []
    read_bytes, read_text = Path.read_bytes, Path.read_text

    def note(self):
        if self.name == "return.json" and self.is_relative_to(location.local_root):
            reads.append(self)

    def counted_bytes(self):
        note(self)
        return read_bytes(self)

    def counted_text(self, *args, **kwargs):
        note(self)
        return read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_bytes", counted_bytes)
    monkeypatch.setattr(Path, "read_text", counted_text)
    collect_returns(client(), assignment, location)
    assert len(reads) == 1


def test_a_duplicate_member_is_refused(tmp_path):
    assignment, location, head, result = scenario(tmp_path)

    def duplicated():
        return json.dumps(head | {"results": [result, result]}).encode()

    with pytest.raises(ValueError, match="duplicate"):
        collect_returns(client(rewrite=duplicated), assignment, location)


def test_a_return_that_changes_after_the_pull_is_refused(tmp_path):
    assignment, location, head, result = scenario(tmp_path)

    def swapped():
        row = result | {"metadata": {"swapped": True}}
        return json.dumps(head | {"results": [row]}).encode()

    with pytest.raises(ValueError, match="return.json"):
        collect_returns(client(after=swapped), assignment, location)


@pytest.mark.parametrize(
    "document",
    [
        lambda head, row: [],
        lambda head, row: {**head, "results": {}},
        lambda head, row: {**head, "results": [{k: v for k, v in row.items() if k != "artifacts"}]},
        lambda head, row: {**head, "results": [dict(row, artifacts=[{"role": "x"}])]},
        lambda head, row: {**head, "results": [dict(row, artifacts=[1])]},
        lambda head, row: {k: v for k, v in head.items() if k != "task_id"} | {"results": [row]},
        lambda head, row: {**head, "results": [dict(row, artifacts=None)]},
    ],
)
def test_a_malformed_return_document_is_a_value_error(tmp_path, document):
    assignment, location, head, result = scenario(tmp_path)

    def rewrite():
        return json.dumps(document(head, result)).encode()

    with pytest.raises(ValueError):
        collect_returns(client(rewrite=rewrite), assignment, location)


def test_a_return_that_is_not_json_is_a_value_error(tmp_path):
    assignment, location, _, _ = scenario(tmp_path)
    with pytest.raises(ValueError):
        collect_returns(client(rewrite=lambda: b"{not json"), assignment, location)


@pytest.mark.parametrize("outside", ["native", "wrong_suffix"])
def test_an_artifact_outside_the_pulled_payload_is_refused(tmp_path, outside):
    assignment, location, head, result = scenario(tmp_path)
    ((remote, _),) = location.dirs(assignment)
    native = tmp_path / "native" / "model.cif"
    native.parent.mkdir()
    native.write_text("data_model\n")
    artifact = asdict(Artifact.from_path("structure", native))
    row = result | {"artifacts": [artifact]}
    checkpoint_return(head | {"results": [row]}, {"directory": remote, "roles": ["structure"]})
    outside_payload = {"native": str(native), "wrong_suffix": f"objects/{artifact['sha256']}.pdb"}

    def rewrite():
        document = json.loads((Path(remote) / "return.json").read_text())
        document["results"][0]["artifacts"][0]["path"] = outside_payload[outside]
        return json.dumps(document).encode()

    with pytest.raises(ValueError, match="outside the verified return payload"):
        collect_returns(client(rewrite=rewrite), assignment, location)

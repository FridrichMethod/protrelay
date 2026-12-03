"""A bound settings document is parsed and bounded the way the adapter reads it, in every entry.

Fixture evidence only: nothing here starts a native process. Every case enters through the
public registration, identity, preflight or worker-check entries of a validated shard, and the
four entries must agree on whether the shard is accepted.
"""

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
        "protocol": {"dtype": "fp32"},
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


def test_the_bound_covers_a_real_rfd4_contract():
    assert protocol_module.MAX_DOCUMENT_BYTES >= 16 << 20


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

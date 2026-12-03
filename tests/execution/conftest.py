"""Portable shard inputs shared by the dtype conformance tests."""

from dataclasses import asdict

import pytest

from protrelay.contracts import Artifact


@pytest.fixture
def precision_shard(tmp_path):
    def build(tool, spec, protocol):
        inputs = []
        if tool == "bioemu2":
            refs = {}
            for role, filename, text in (
                ("alignment", "A.a3m", ">A\nAGT\n"),
                ("chemistry_contract", "chemistry.json", "{}"),
                ("reference_structure", "reference.cif", "data_fixture\n"),
            ):
                path = tmp_path / filename
                path.write_text(text)
                inputs.append(asdict(Artifact.from_path(role, path)))
                refs[role] = {"$artifact": role}
            spec = spec | {
                "msa": {"A": refs["alignment"]},
                "chemistry_contract": refs["chemistry_contract"],
                "reference_structure": refs["reference_structure"],
            }
        elif tool == "boltzgen":
            spec = spec | {"native": {"entities": []}}
        elif tool == "pxdesign":
            spec = spec | {"native": [{"name": "fixture"}]}
        return {
            "kind": "shard",
            "schema_version": 2,
            "shard_id": "precision",
            "tool": tool,
            "members": [{"member_id": "m", "spec": spec}],
            "inputs": inputs,
            "protocol": protocol | ({"model_assets": "a" * 64} if tool == "opendde" else {}),
            "requirements": {"size": 1, "stageable_sites": ["local"]},
            "timeout": 1,
            "output_dir": str(tmp_path / "out"),
        }

    return build

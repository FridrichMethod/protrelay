import hashlib

import pytest

from protrelay.contracts import identity
from protrelay.execution import model_asset_fingerprint
from protrelay.execution.protocol import check_binding


def asset():
    data = b"offline checkpoint"
    return data, {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}


def test_records_share_a_canonical_fingerprint_whatever_their_paths(tmp_path):
    _, entry = asset()
    here = {"assets": {"checkpoint": {**entry, "path": str(tmp_path / "checkpoint")}}}
    there = {"assets": {"checkpoint": {**entry, "path": "/deployment/only/checkpoint"}}}
    digest = identity({"checkpoint": entry})
    assert model_asset_fingerprint(here) == model_asset_fingerprint(there) == digest
    check_binding(
        there,
        {"model_assets": digest, "asset_digests": {"checkpoint": entry["sha256"]}},
    )
    with pytest.raises(ValueError, match="Bound checkpoint digest conflicts"):
        check_binding(there, {"weight_sha256": "f" * 64})
    with pytest.raises(ValueError, match="Bound model assets conflict"):
        check_binding(there, {"model_assets": identity({"checkpoint": {**entry, "size": 1}})})


def test_a_deployed_check_reads_the_file_size_and_digest(tmp_path):
    data, entry = asset()
    path = tmp_path / "deployment" / "checkpoint"
    binding = {"assets": {"checkpoint": {**entry, "path": str(path)}}}
    expected = identity({"checkpoint": entry})
    check_binding(binding, {"model_assets": expected})
    with pytest.raises(FileNotFoundError):
        check_binding(binding, {"model_assets": expected}, deployed=True)
    path.parent.mkdir()
    path.write_bytes(data + b"changed")
    with pytest.raises(ValueError, match="size conflicts for checkpoint"):
        check_binding(binding, {"model_assets": expected}, deployed=True)
    path.write_bytes(data)
    check_binding(binding, {"model_assets": expected}, deployed=True)


def test_missing_or_malformed_records_and_unbound_recipes_are_rejected(tmp_path):
    _, entry = asset()
    with pytest.raises(ValueError, match="require bound asset records"):
        model_asset_fingerprint({"assets": {}})
    for record, message in (
        ("/deployment/checkpoint", "assets.checkpoint must be an object"),
        (entry, "assets.checkpoint.path is required"),
        ({**entry, "path": "checkpoint"}, "assets.checkpoint.path must be an absolute"),
        ({**entry, "path": "/a", "sha256": "A" * 64}, "assets.checkpoint.sha256 must be 64"),
        ({**entry, "path": "/a", "size": True}, "assets.checkpoint.size must be an integer"),
    ):
        with pytest.raises(ValueError, match=message):
            model_asset_fingerprint({"assets": {"checkpoint": record}})
    with pytest.raises(ValueError, match="unbound"):
        check_binding({"assets": {}}, {"binding_state": "unbound"})


def test_a_dict_protocol_model_must_match_the_bound_source():
    binding = {"source": {"model_name": "boltz2", "revision": "a" * 40}}
    check_binding(binding, {"model": {"name": "boltz2", "source_sha": "a" * 40}})
    for model, key in (({"name": "other"}, "name"), ({"source_sha": "b" * 40}, "source_sha")):
        with pytest.raises(ValueError, match=f"protocol model {key}"):
            check_binding(binding, {"model": model})
    # A key the binding does not declare is a conflict, not a pass.
    with pytest.raises(ValueError, match="protocol model name"):
        check_binding({"source": {}}, {"model": {"name": "boltz2"}})
    with pytest.raises(ValueError, match="protocol model name"):
        check_binding(binding, {"model": "other"})


def test_deployed_assets_are_verified_even_after_an_equal_size_replacement(tmp_path):
    data, entry = asset()
    path = tmp_path / "checkpoint"
    path.write_bytes(data)
    binding = {"assets": {"checkpoint": {**entry, "path": str(path)}}}
    protocol = {"model_assets": model_asset_fingerprint(binding)}
    check_binding(binding, protocol, deployed=True)
    path.write_bytes(bytes(reversed(data)))
    with pytest.raises(ValueError, match="digest conflicts"):
        check_binding(binding, protocol, deployed=True)

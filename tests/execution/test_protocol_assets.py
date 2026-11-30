import hashlib
import json

import pytest

from protrelay.contracts import identity
from protrelay.execution import model_asset_fingerprint
from protrelay.execution.protocol import check_binding


def asset():
    data = b"offline checkpoint"
    return data, {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}


@pytest.mark.parametrize("nested", [False, True])
def test_pinned_source_receipts_share_canonical_fingerprint(tmp_path, nested):
    _, entry = asset()
    inventory = {"checkpoint": entry}
    source = {"name": "model-a", "source_sha": "abc", "assets": inventory}
    receipt = tmp_path / "assets.json"
    receipt.write_text(json.dumps({"identity": source} if nested else source))
    binding = {
        "source": {
            "model_name": "model-a",
            "revision": "abc",
            "asset_receipt": str(receipt),
            "asset_receipt_sha256": hashlib.sha256(receipt.read_bytes()).hexdigest(),
        },
        "assets": {"checkpoint": "/deployment/only/checkpoint"},
    }
    digest = identity(inventory)
    assert model_asset_fingerprint(binding) == digest
    check_binding(
        binding,
        {"model_assets": digest, "asset_digests": {"checkpoint": entry["sha256"]}},
    )
    binding["source"]["revision"] = "def"
    with pytest.raises(ValueError, match="revision"):
        model_asset_fingerprint(binding)
    receipt.write_text("{}")
    with pytest.raises(ValueError, match="receipt"):
        model_asset_fingerprint(binding)


def test_site_manifest_offline_and_worker_file_size_fallback(tmp_path):
    data, entry = asset()
    path = tmp_path / "deployment" / "checkpoint"
    binding = {
        "source": {"asset_digests": {"checkpoint": entry["sha256"]}},
        "assets": {"checkpoint": str(path)},
        "native": {"asset_inventory": {"checkpoint": {**entry, "path": str(path)}}},
    }
    expected = identity({"checkpoint": entry})
    assert model_asset_fingerprint(binding) == expected
    check_binding(binding, {"weight_sha256": entry["sha256"]})
    with pytest.raises(FileNotFoundError):
        check_binding(binding, {"model_assets": expected}, deployed=True)
    path.parent.mkdir()
    path.write_bytes(data + b"changed")
    with pytest.raises(ValueError, match="size"):
        check_binding(binding, {"model_assets": expected}, deployed=True)
    path.unlink()
    with pytest.raises(ValueError, match="conflict"):
        check_binding(binding, {"weight_sha256": "f" * 64})
    binding["native"]["asset_inventory"]["checkpoint"]["path"] += ".other"
    with pytest.raises(ValueError, match="path"):
        model_asset_fingerprint(binding)
    del binding["native"]["asset_inventory"]
    with pytest.raises(FileNotFoundError):
        model_asset_fingerprint(binding)
    path.write_bytes(data)
    assert model_asset_fingerprint(binding) == expected
    path.write_bytes(data + b"changed")
    with pytest.raises(ValueError, match="conflict"):
        check_binding(binding, {"model_assets": expected})


def test_inconsistent_roles_and_unbound_recipes_are_rejected(tmp_path):
    _, entry = asset()
    binding = {
        "source": {"asset_digests": {"checkpoint": entry["sha256"]}},
        "native": {"asset_inventory": {"another": entry}},
        "assets": {"checkpoint": str(tmp_path / "checkpoint")},
    }
    with pytest.raises(ValueError, match="roles"):
        model_asset_fingerprint(binding)
    with pytest.raises(ValueError, match="unbound"):
        check_binding(binding, {"binding_state": "unbound"})
    with pytest.raises(ValueError, match="registered"):
        model_asset_fingerprint({"assets": {"checkpoint": "/missing"}})

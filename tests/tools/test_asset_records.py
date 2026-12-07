"""The vendor-side drivers check `{path, sha256, size}` records with one shared helper.

Fixture evidence only: the drivers are called on CPU and import no native package.
"""

import hashlib
import json
import runpy
from pathlib import Path

import pytest

import protrelay.tools
from protrelay.tools.design.bindcraft2 import _bindcraft2_driver as bindcraft2
from protrelay.tools.ensemble.bioemu2 import _bioemu2_driver as bioemu2


def record(path):
    data = path.read_bytes()
    return {"path": str(path), "sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}


@pytest.fixture
def weights(tmp_path):
    path = tmp_path / "weights"
    path.write_bytes(b"weights")
    return path


def test_the_shared_helper_returns_the_observed_records_and_refuses_changed_files(weights):
    shared = runpy.run_path(str(Path(protrelay.tools.__file__).with_name("_assets.py")))
    bound = record(weights)
    observed = {"w": {"size": 7, "sha256": bound["sha256"]}}
    assert shared["verify_records"]({"w": bound}, "Tool") == observed
    weights.write_bytes(b"weighty")
    with pytest.raises(ValueError, match=r"^Tool w .* has sha256 \w+ and size 7$"):
        shared["verify_records"]({"w": bound}, "Tool")
    weights.write_bytes(b"weights!")
    with pytest.raises(ValueError, match="and size 8$"):
        shared["verify_records"]({"w": bound}, "Tool")


def test_bindcraft2_checks_its_asset_document_and_refuses_an_empty_one(tmp_path, weights):
    document = tmp_path / "assets.json"
    bound = record(weights)
    document.write_text(json.dumps({"af": bound}))
    assert bindcraft2.verify_assets(document) == {"af": {"size": 7, "sha256": bound["sha256"]}}
    weights.write_bytes(b"weighty")
    with pytest.raises(ValueError, match="^BC2 af "):
        bindcraft2.verify_assets(document)
    document.write_text("{}")
    with pytest.raises(ValueError, match="explicit asset inventory"):
        bindcraft2.verify_assets(document)


def test_bioemu2_checks_consumed_files_against_the_model_identity(weights):
    bound = record(weights)
    request = {"model_identity": {"assets": {"checkpoint": {"sha256": bound["sha256"], "size": 7}}}}
    bioemu2.verify_assets(request, {"checkpoint": weights})
    with pytest.raises(ValueError, match="^BioEmu2 config "):
        bioemu2.verify_assets(request, {"config": weights})
    weights.write_bytes(b"weighty")
    with pytest.raises(ValueError, match="^BioEmu2 checkpoint "):
        bioemu2.verify_assets(request, {"checkpoint": weights})

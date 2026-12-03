"""CPU stand-in checkpoint and CCD bindings for OpenDDE producer and consumer tests."""

import copy
import json
from contextlib import contextmanager
from unittest.mock import patch

import pytest

from protrelay import revisions
from protrelay.contracts import file_digest


@pytest.fixture(scope="session")
def opendde_fixture_bindings(tmp_path_factory):
    """Temporarily register three small weights. The native source checkout is external."""

    @contextmanager
    def bindings():
        directory = tmp_path_factory.mktemp("opendde-weights")
        registry = revisions.lock
        document = copy.deepcopy(registry("opendde").raw)
        revision = document["revisions"][0]
        sites = {}
        for artifact in revision["artifacts"]:
            filename = artifact["id"]
            assets = {}
            for role in ("checkpoint", "ccd_components_file", "ccd_components_rdkit_mol_file"):
                path = directory / (filename if role == "checkpoint" else role)
                path.write_text(f"OpenDDE CPU fixture {path.name}\n")
                assets[role] = {
                    "path": str(path),
                    "size": path.stat().st_size,
                    "sha256": file_digest(path),
                }
            artifact.update({key: assets["checkpoint"][key] for key in ("size", "sha256")})
            paths = {role: entry["path"] for role, entry in assets.items()}
            sites[filename] = {
                "assets": paths,
                "native": {
                    "model_name": artifact["model"],
                    "assets": paths,
                    "asset_inventory": assets,
                },
                "source": {
                    "model_name": artifact["model"],
                    "asset_digests": {role: item["sha256"] for role, item in assets.items()},
                },
            }
        registered = revisions.parse_lock(json.dumps(document), "opendde")
        with patch.object(
            revisions, "lock", lambda tool: registered if tool == "opendde" else registry(tool)
        ):
            yield sites

    return bindings

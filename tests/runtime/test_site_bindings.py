import json

import pytest

from protrelay.contracts import NativeInvocation, file_digest
from protrelay.runtime import Binding, command, launch, load_binding


def test_bound_asset_inventory_rejects_changed_bytes(tmp_path):
    asset = tmp_path / "checkpoint"
    asset.write_bytes(b"pinned")
    profile = tmp_path / "deployment.json"
    profile.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "bindings": {
                    "model": {
                        "kind": "executable",
                        "entrypoint": "true",
                        "assets": {"model": str(asset)},
                        "source": {"asset_digests": {"model": file_digest(asset)}},
                    }
                },
            }
        )
    )
    binding = load_binding(profile, "model")
    inv = NativeInvocation("model", (), str(tmp_path))
    assert launch(binding, inv, timeout=5).returncode == 0
    asset.write_bytes(b"edited")
    with pytest.raises(ValueError, match="Changed native asset"):
        launch(binding, inv, timeout=5)


def test_sif_editable_import_overlay_checks_content(tmp_path):
    prefix = tmp_path / "prefix"
    prefix.mkdir()
    staged = tmp_path / "canonical.pth"
    staged.write_text("/native/checkout/src\n")
    image = tmp_path / "test.sif"
    image.touch()
    binding = Binding.parse(
        {
            "kind": "sif",
            "entrypoint": "python",
            "image": str(image),
            "image_sha256": file_digest(image),
            "mounts": [
                {"host": str(prefix), "guest": str(prefix)},
                {
                    "host": str(staged),
                    "guest": str(prefix / "editable.pth"),
                    "host_sha256": file_digest(staged),
                },
            ],
        }
    )
    inv = NativeInvocation("upstream", (), str(tmp_path))
    assert f"{staged}:{prefix}/editable.pth:ro" in command(binding, inv)
    staged.write_text("/unexpected/source\n")
    with pytest.raises(ValueError, match="Changed file mount"):
        command(binding, inv)


def test_conda_activation_receives_exact_prefix_and_entrypoint(tmp_path):
    prefix = tmp_path / "model prefix"
    (prefix / "bin").mkdir(parents=True)
    (prefix / "bin/env").symlink_to("/usr/bin/env")
    script = tmp_path / "activate.sh"
    script.write_text('conda() { test "$1" = activate && export MODEL_PREFIX="$2"; }\n')
    binding = Binding(
        kind="conda", entrypoint="env", prefix=str(prefix), conda_sh=str(script)
    )
    run = launch(binding, NativeInvocation("upstream", (), str(tmp_path)), timeout=5)
    assert run.returncode == 0 and f"MODEL_PREFIX={prefix}\n" in run.stdout


def test_registered_inventory_can_be_checked_without_installation(tmp_path):
    path = str(tmp_path / "remote-only" / "model")
    digest = "abc0" * 16
    inventory = {"weights": {"path": path, "sha256": digest, "size": 123}}
    binding = Binding(
        kind="executable",
        entrypoint="native",
        assets={"weights": path},
        source={"asset_digests": {"weights": digest}},
        native={"asset_inventory": inventory},
    )
    assert binding.registered_assets() == inventory
    with pytest.raises(FileNotFoundError):
        binding.check_assets()
    for field, changed in (
        ("path", path + "-stale"),
        ("sha256", "aaaa" * 16),
        ("size", -1),
    ):
        invalid = {**inventory["weights"], field: changed}
        other = Binding(
            kind="executable",
            entrypoint="native",
            assets=binding.assets,
            source=binding.source,
            native={"asset_inventory": {"weights": invalid}},
        )
        with pytest.raises(ValueError, match="Inconsistent deployment asset record"):
            other.registered_assets()


def test_physical_size_is_verified_on_site(tmp_path):
    path = tmp_path / "checkpoint"
    path.write_bytes(b"123")
    digest = file_digest(path)
    binding = Binding(
        kind="executable",
        entrypoint="native",
        assets={"weights": str(path)},
        source={"asset_digests": {"weights": digest}},
        native={
            "asset_inventory": {
                "weights": {"path": str(path), "sha256": digest, "size": 9}
            }
        },
    )
    assert binding.registered_assets()["weights"]["size"] == 9
    with pytest.raises(ValueError, match="Changed native asset size"):
        binding.check_assets()

import json

import pytest

from protrelay.contracts import NativeInvocation, file_digest
from protrelay.runtime import Binding, command, launch, load_binding


def test_bound_asset_records_reject_changed_bytes(tmp_path):
    asset = tmp_path / "checkpoint"
    asset.write_bytes(b"pinned")
    record = {"path": str(asset), "sha256": file_digest(asset), "size": 6}
    profile = tmp_path / "deployment.json"
    profile.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "bindings": {
                    "model": {
                        "kind": "executable",
                        "entrypoint": "true",
                        "assets": {"model": record},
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


def test_asset_records_are_checked_for_form_without_installation(tmp_path):
    record = {"path": str(tmp_path / "remote-only" / "model"), "sha256": "abc0" * 16, "size": 123}
    binding = Binding(kind="executable", entrypoint="native", assets={"weights": record})
    assert binding.assets == {"weights": record}
    with pytest.raises(FileNotFoundError):
        binding.check_assets()
    for field, changed, message in (
        ("path", "relative/model", "assets.weights.path must be an absolute POSIX path"),
        ("sha256", "ABC0" * 16, "assets.weights.sha256 must be 64 lowercase hex digits"),
        ("size", -1, "assets.weights.size must be an integer >= 0"),
        ("size", True, "assets.weights.size must be an integer >= 0"),
        ("role", "weights", "assets.weights.role is not a known key"),
    ):
        invalid = {"weights": record | {field: changed}}
        with pytest.raises(ValueError, match=message):
            Binding(kind="executable", entrypoint="native", assets=invalid)
    with pytest.raises(ValueError, match="assets.weights must be an object"):
        Binding(kind="executable", entrypoint="native", assets={"weights": record["path"]})


def test_physical_size_is_verified_on_site(tmp_path):
    path = tmp_path / "checkpoint"
    path.write_bytes(b"123")
    digest = file_digest(path)
    record = {"path": str(path), "sha256": digest, "size": 9}
    binding = Binding(kind="executable", entrypoint="native", assets={"weights": record})
    with pytest.raises(ValueError, match="Changed native asset size"):
        binding.check_assets()


def _object(digit, path):
    return {"path": path, "sha256": digit * 64, "size": 1}


def _deployed_profile(tmp_path, **source):
    """Write a profile whose `fold` label is deployed as a container and `plain` is not."""
    binding = {"kind": "conda", "prefix": "/opt/protrelay/fold/env/prefix", "entrypoint": "python"}
    if source:
        binding["source"] = source
    profile = tmp_path / "profile.json"
    profile.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "bindings": {
                    "fold": binding,
                    "plain": {"kind": "executable", "entrypoint": "true"},
                },
                "site_runtime": {
                    "apptainer": "/usr/bin/apptainer",
                    "sources": ["/store"],
                    "node_cache": "$TMPDIR/objects",
                    "job_dir": "$TMPDIR/job",
                },
                "controller": _object("c", "objects/controller"),
                "containers": {
                    "fold": {
                        "image": _object("a", "objects/fold-image"),
                        "bundles": [{**_object("b", "objects/fold-weights"), "guest": "/assets/fold"}],
                        "gpu": False,
                    }
                },
            }
        )
    )
    return profile


def test_load_binding_states_container_identity(tmp_path):
    from protrelay.runtime.deployment import Deployment

    profile = _deployed_profile(tmp_path, revision="r")
    binding = load_binding(profile, "fold")
    expected = Deployment.load(profile).identity("fold")
    assert binding.source["container"] == expected
    assert expected == {
        "image": "a" * 64,
        "controller": "c" * 64,
        "bundles": {"/assets/fold": "b" * 64},
    }
    assert binding.source["revision"] == "r"
    assert "container" not in load_binding(profile, "plain").source
    stated = _deployed_profile(tmp_path, container=expected)
    assert load_binding(stated, "fold").source["container"] == expected


def test_load_binding_refuses_a_conflicting_identity(tmp_path):
    other = {"image": "f" * 64, "controller": "c" * 64, "bundles": {"/assets/fold": "b" * 64}}
    profile = _deployed_profile(tmp_path, container=other)
    with pytest.raises(ValueError, match="container"):
        load_binding(profile, "fold")


def test_load_binding_without_sections_is_unchanged(tmp_path):
    profile = tmp_path / "profile.json"
    stated = {"kind": "executable", "entrypoint": "true", "source": {"revision": "r"}}
    profile.write_text(json.dumps({"schema_version": 1, "bindings": {"fold": stated}}))
    binding = load_binding(profile, "fold")
    assert "container" not in binding.source
    assert binding == Binding.parse(stated)

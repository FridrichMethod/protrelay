import copy
import re
from pathlib import Path

import pytest

from protrelay.runtime.deployment import Deployment, gpu_model_token


def _object(digit: str, path: str) -> dict:
    return {"path": path, "sha256": digit * 64, "size": 1}


def profile(**changes) -> dict:
    """Return a valid profile; each change is merged into the named top-level section."""
    payload = {
        "schema_version": 1,
        "bindings": {
            "fold": {
                "kind": "conda",
                "prefix": "/opt/protrelay/fold/env/prefix",
                "entrypoint": "python",
            }
        },
        "site_runtime": {
            "apptainer": "/usr/bin/apptainer",
            "sources": ["$STORE_ROOT", "/store"],
            "node_cache": "$NODE_TMP/objects",
            "job_dir": "${JOB_TMP}/run",
            "binds": ["/scratch"],
            "pass_env": ["CUDA_VISIBLE_DEVICES", "LC_*"],
        },
        "controller": {**_object("c", "objects/controller"), "inputs": {"wheel": "x"}},
        "containers": {
            "fold": {
                "image": _object("a", "objects/fold-image"),
                "bundles": [{**_object("b", "objects/fold-weights"), "guest": "/assets/fold"}],
                "kernels": {"NVIDIA_A100-SXM4-80GB": _object("d", "objects/fold-kernels")},
                "gpu": True,
                "compute_capabilities": ["7.0", "8.0", "9.0"],
            }
        },
    }
    for section, value in changes.items():
        if isinstance(payload.get(section), dict) and isinstance(value, dict):
            payload[section] = {**payload[section], **value}
        else:
            payload[section] = value
    return copy.deepcopy(payload)


def test_valid_profile_parses():
    d = Deployment.parse(profile())
    fold = d.containers["fold"]
    assert d.site_runtime.sources == ("$STORE_ROOT", "/store")
    assert d.site_runtime.pass_env == ("CUDA_VISIBLE_DEVICES", "LC_*")
    assert d.controller.sha256 == "c" * 64
    assert d.controller_inputs == {"wheel": "x"}
    assert fold.image.path == "objects/fold-image"
    assert fold.bundles[0].guest == "/assets/fold"
    assert fold.kernels["NVIDIA_A100-SXM4-80GB"].size == 1
    assert fold.gpu is True
    assert fold.compute_capabilities == ("7.0", "8.0", "9.0")


def test_absent_sections_mean_no_deployment():
    assert Deployment.parse({"schema_version": 1, "bindings": {}}) is None


def test_partial_sections_are_refused():
    payload = profile()
    del payload["controller"]
    with pytest.raises(ValueError, match="controller"):
        Deployment.parse(payload)


@pytest.mark.parametrize(
    ("section", "key"),
    [
        ("site_runtime", "extra"),
        ("controller", "extra"),
        ("containers.fold", "extra"),
        ("containers.fold.bundles[0]", "extra"),
    ],
)
def test_unknown_keys_are_refused(section, key):
    payload = profile()
    target = {
        "site_runtime": payload["site_runtime"],
        "controller": payload["controller"],
        "containers.fold": payload["containers"]["fold"],
        "containers.fold.bundles[0]": payload["containers"]["fold"]["bundles"][0],
    }[section]
    target[key] = 1
    with pytest.raises(ValueError, match=re.escape(f"{section}.{key}")):
        Deployment.parse(payload)


def test_identity_names_image_controller_and_bundles():
    payload = profile()
    d = Deployment.parse(payload)
    assert d.identity("fold") == {
        "image": payload["containers"]["fold"]["image"]["sha256"],
        "controller": payload["controller"]["sha256"],
        "bundles": {"/assets/fold": payload["containers"]["fold"]["bundles"][0]["sha256"]},
    }


@pytest.mark.parametrize(
    "value",
    ["$(id)", "`id`", "/a b", "/a;b", "/a'b", '/a"b', "relative", "/a/../b", "$1", "/a\nb", ""],
)
def test_site_expressions_refuse_shell_syntax(value):
    for key in ("node_cache", "job_dir"):
        with pytest.raises(ValueError, match=f"site_runtime.{key}"):
            Deployment.parse(profile(site_runtime={key: value}))
    with pytest.raises(ValueError, match=r"site_runtime.sources\[0\]"):
        Deployment.parse(profile(site_runtime={"sources": [value]}))


def test_site_runtime_paths_and_sources():
    with pytest.raises(ValueError, match=r"site_runtime.sources"):
        Deployment.parse(profile(site_runtime={"sources": []}))
    for value in ("apptainer", "/a/../apptainer"):
        with pytest.raises(ValueError, match="site_runtime.apptainer"):
            Deployment.parse(profile(site_runtime={"apptainer": value}))
        with pytest.raises(ValueError, match=r"site_runtime.binds\[1\]"):
            Deployment.parse(profile(site_runtime={"binds": ["/scratch", value]}))


def test_project_is_an_optional_site_expression():
    assert Deployment.parse(profile()).site_runtime.project is None
    d = Deployment.parse(profile(site_runtime={"project": "$PROJECT_ROOT/demo/repo"}))
    assert d.site_runtime.project == "$PROJECT_ROOT/demo/repo"
    for value in ("relative", "/a/../b", "$(id)", "/a b", "", None, 3):
        with pytest.raises(ValueError, match="site_runtime.project"):
            Deployment.parse(profile(site_runtime={"project": value}))


@pytest.mark.parametrize(
    "guest",
    [
        "/",
        "/ctl",
        "/ctl/x",
        "/cache",
        "/cache/x",
        "/tmp",
        "/tmp/x",
        "/project",
        "/project/data",
        "assets",
        "/a/../b",
        "/assets/fold/",
    ],
)
def test_bundle_guests_are_confined(guest):
    payload = profile()
    payload["containers"]["fold"]["bundles"][0]["guest"] = guest
    with pytest.raises(
        ValueError,
        match=r"containers\.fold\.bundles\[0\]\.guest must be an absolute normalized "
        r"path outside /, /ctl, /cache, /tmp and /project: ",
    ):
        Deployment.parse(payload)


def test_nested_or_duplicate_guests_are_refused():
    for second in ("/assets/fold/ccd", "/assets/fold"):
        payload = profile()
        bundles = payload["containers"]["fold"]["bundles"]
        bundles.append({**_object("e", "objects/fold-extra"), "guest": second})
        with pytest.raises(ValueError, match=r"containers.fold.bundles\[1\].guest"):
            Deployment.parse(payload)
    payload = profile()
    payload["containers"]["fold"]["bundles"].append(
        {**_object("e", "objects/fold-extra"), "guest": "/assets/foldx"}
    )
    assert len(Deployment.parse(payload).containers["fold"].bundles) == 2


@pytest.mark.parametrize(
    "change",
    [
        {"size": 0},
        {"size": True},
        {"sha256": "A" * 64},
        {"sha256": "0" * 63},
        {"path": "/abs"},
        {"path": "a/../b"},
        {"path": ".hidden"},
        {"extra": 1},
    ],
)
def test_objects_are_strict(change):
    payload = profile()
    payload["containers"]["fold"]["image"].update(change)
    with pytest.raises(ValueError, match="containers.fold.image"):
        Deployment.parse(payload)


def test_container_needs_a_non_sif_binding():
    payload = profile()
    del payload["bindings"]["fold"]
    with pytest.raises(ValueError, match="containers.fold"):
        Deployment.parse(payload)
    payload = profile(
        bindings={
            "fold": {
                "kind": "sif",
                "entrypoint": "python",
                "image": "/images/fold.sif",
                "image_sha256": "a" * 64,
            }
        }
    )
    with pytest.raises(ValueError, match="containers.fold"):
        Deployment.parse(payload)


def test_capabilities_are_required_for_gpu_and_ascending():
    for capabilities in ([], ["8.0", "7.0"], ["8.0", "8.0"], ["8"]):
        payload = profile()
        payload["containers"]["fold"]["compute_capabilities"] = capabilities
        with pytest.raises(ValueError, match="containers.fold.compute_capabilities"):
            Deployment.parse(payload)
    payload = profile()
    payload["containers"]["fold"]["compute_capabilities"] = ["8.0", "10.0", "12.0"]
    assert Deployment.parse(payload).containers["fold"].compute_capabilities == (
        "8.0",
        "10.0",
        "12.0",
    )
    payload = profile()
    payload["containers"]["fold"].update(gpu=False, compute_capabilities=[])
    assert Deployment.parse(payload).containers["fold"].gpu is False


def test_kernel_keys_are_gpu_model_tokens():
    payload = profile()
    kernels = payload["containers"]["fold"]["kernels"]
    kernels["NVIDIA A100-SXM4-80GB"] = kernels.pop("NVIDIA_A100-SXM4-80GB")
    with pytest.raises(ValueError, match="containers.fold.kernels"):
        Deployment.parse(payload)


def test_pass_env_refuses_reserved_names():
    for name in ("PROTRELAY_CONTAINER_IMAGE", "APPTAINERENV_X", "SINGULARITY_BIND", "A-B"):
        with pytest.raises(ValueError, match=r"site_runtime.pass_env\[0\]"):
            Deployment.parse(profile(site_runtime={"pass_env": [name]}))


def test_gpu_model_token():
    assert gpu_model_token("NVIDIA A100-SXM4-80GB") == "NVIDIA_A100-SXM4-80GB"
    assert gpu_model_token("a/b:c.d_e") == "a_b_c.d_e"


def test_example_profile_parses():
    path = Path(__file__).parents[2] / "examples/containers/profile.json"
    assert Deployment.load(path).containers.keys() == {"opendde"}

"""Fixture evidence for the `protrelay container` commands.

The commands render launchers and mirror scripts from a profile written to a temporary
directory and export kernel seeds from a temporary job cache. Nothing here runs a
launcher, starts a container or touches a GPU.
"""

import hashlib
import json
import os
import re
import stat
import tarfile
from pathlib import Path
from unittest import mock

import pytest

from protrelay.cli import main
from protrelay.runtime.deployment import Deployment
from protrelay.runtime.launcher import ENTRIES, render_mirror_fill, render_mirror_remove

ROOT = Path(__file__).parents[2]
EXAMPLE = ROOT / "examples/containers/profile.json"
IMAGE = "a" * 64
MODEL = "NVIDIA_A100-SXM4-80GB"
IDENTITY = (
    "PROTRELAY_CONTAINER_LABEL",
    "PROTRELAY_CONTAINER_IMAGE",
    "PROTRELAY_CONTAINER_GPU_MODEL",
)


def _object(digit: str, path: str, size: int) -> dict:
    return {"path": path, "sha256": digit * 64, "size": size}


def write_profile(tmp_path: Path) -> Path:
    """Write a profile deploying `fold` and `design`, which share the controller and a bundle."""
    shared = {**_object("b", "objects/weights", 200), "guest": "/assets/weights"}
    payload = {
        "schema_version": 1,
        "bindings": {
            label: {
                "kind": "conda",
                "prefix": f"/opt/protrelay/{label}/env/prefix",
                "entrypoint": "python",
            }
            for label in ("fold", "design")
        },
        "site_runtime": {
            "apptainer": "/usr/bin/apptainer",
            "sources": ["$STORE_ROOT", "/store"],
            "node_cache": "$NODE_TMP/objects",
            "job_dir": "${JOB_TMP}/run",
            "binds": ["/work"],
            "pass_env": ["CUDA_VISIBLE_DEVICES"],
        },
        "controller": _object("c", "objects/controller", 10),
        "containers": {
            "fold": {
                "image": _object("a", "objects/fold-image", 3000),
                "bundles": [shared],
                "kernels": {MODEL: _object("d", "objects/fold-kernels", 40000)},
                "gpu": True,
                "compute_capabilities": ["8.0", "9.0"],
            },
            "design": {
                "image": _object("e", "objects/design-image", 500000),
                "bundles": [shared],
                "kernels": {},
                "gpu": False,
                "compute_capabilities": [],
            },
        },
    }
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(payload, indent=2))
    return path


def run(capsys, argv: list[str]) -> dict:
    """Run a command that succeeds and return the one JSON object it prints."""
    assert main(argv) in (None, 0)
    return json.loads(capsys.readouterr().out)


def usage_error(capsys, argv: list[str]) -> str:
    """Run a command that must stop with status 2 and return what it wrote to stderr."""
    with pytest.raises(SystemExit) as stopped:
        main(argv)
    assert stopped.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    return captured.err


def job_cache(tmp_path: Path) -> Path:
    cache = tmp_path / "cache"
    for name, data in {
        "home/.triton/cache/abc/kernel.cubin": b"\x7fELF cubin",
        "home/.cache/torch/kernels/entry.bin": b"torch",
        "tmp/scratch.txt": b"scratch",
    }.items():
        path = cache / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return cache


def seed_manifest(path: Path) -> dict:
    with tarfile.open(path) as archive:
        assert archive.getnames()[0] == "seed.json"
        return json.loads(archive.extractfile("seed.json").read())


def test_launchers_command_writes_three_executables(tmp_path, capsys):
    profile = write_profile(tmp_path)
    output = tmp_path / "launchers"

    result = run(
        capsys,
        [
            "container",
            "launchers",
            str(profile),
            "fold",
            "--output",
            str(output),
            "--mirror",
            "/campaign/mirror",
        ],
    )

    assert result["label"] == "fold"
    assert set(result["launchers"]) == set(ENTRIES) == {"protrelay", "python", "shk"}
    for entry, words in ENTRIES.items():
        path = Path(result["launchers"][entry])
        assert path.is_absolute()
        assert path == output / entry
        assert stat.S_IMODE(path.stat().st_mode) == 0o755
        text = path.read_text()
        assert text.startswith("#!/bin/bash\nset -euo pipefail\n")
        assert "PR_LABEL=fold\n" in text
        assert f"PR_ENTRY=( {' '.join(words)} )\n" in text
        sources = re.search(r"^PR_SOURCES=\( (.*) \)$", text, re.MULTILINE).group(1)
        assert sources.split()[0] == "/campaign/mirror"

    without_mirror = run(
        capsys, ["container", "launchers", str(profile), "design", "--output", str(output)]
    )
    text = Path(without_mirror["launchers"]["python"]).read_text()
    assert "PR_LABEL=design\n" in text
    assert "/campaign/mirror" not in text
    assert "PR_GPU=0\n" in text

    error = usage_error(
        capsys, ["container", "launchers", str(profile), "relax", "--output", str(output)]
    )
    assert error.startswith("protrelay: ")
    assert "relax" in error


def test_mirror_command_reports_object_count_and_bytes(tmp_path, capsys):
    profile = write_profile(tmp_path)
    output = tmp_path / "scripts"
    mirror = "/campaign/mirror"

    result = run(
        capsys,
        [
            "container",
            "mirror",
            str(profile),
            "fold",
            "design",
            "--mirror",
            mirror,
            "--output",
            str(output),
        ],
    )

    # controller, shared bundle, two images and one kernel seed, each counted once
    assert result == {
        "fill": str(output / "fill.sh"),
        "remove": str(output / "remove.sh"),
        "objects": 5,
        "bytes": 10 + 200 + 3000 + 40000 + 500000,
    }
    deployment = Deployment.load(profile)
    fill = output / "fill.sh"
    remove = output / "remove.sh"
    assert fill.read_text() == render_mirror_fill(deployment, ["fold", "design"], mirror)
    assert remove.read_text() == render_mirror_remove(deployment, ["fold", "design"], mirror)
    assert stat.S_IMODE(fill.stat().st_mode) == 0o755
    assert stat.S_IMODE(remove.stat().st_mode) == 0o755

    one = run(
        capsys,
        [
            "container",
            "mirror",
            str(profile),
            "design",
            "--mirror",
            mirror,
            "--output",
            str(tmp_path / "design"),
        ],
    )
    assert (one["objects"], one["bytes"]) == (3, 10 + 200 + 500000)

    error = usage_error(
        capsys,
        [
            "container",
            "mirror",
            str(profile),
            "fold",
            "--mirror",
            "relative/mirror",
            "--output",
            str(tmp_path / "refused"),
        ],
    )
    assert error.startswith("protrelay: ")
    assert "mirror" in error


def test_kernel_seed_command(tmp_path, capsys):
    cache = job_cache(tmp_path)
    output = tmp_path / "seed.tar"

    result = run(
        capsys,
        [
            "container",
            "kernel-seed",
            str(cache),
            "--output",
            str(output),
            "--label",
            "fold",
            "--image-sha256",
            IMAGE,
            "--gpu-model",
            MODEL,
            "--include",
            "home/.triton",
        ],
    )

    data = output.read_bytes()
    assert result == {
        "path": "seed.tar",
        "sha256": hashlib.sha256(data).hexdigest(),
        "size": len(data),
        "gpu_model": MODEL,
    }
    manifest = seed_manifest(output)
    assert (manifest["label"], manifest["image_sha256"], manifest["gpu_model"]) == (
        "fold",
        IMAGE,
        MODEL,
    )
    assert list(manifest["files"]) == ["home/.triton/cache/abc/kernel.cubin"]

    whole_home = run(
        capsys,
        [
            "container",
            "kernel-seed",
            str(cache),
            "--output",
            str(tmp_path / "home.tar"),
            "--label",
            "fold",
            "--image-sha256",
            IMAGE,
            "--gpu-model",
            MODEL,
        ],
    )
    assert sorted(seed_manifest(tmp_path / whole_home["path"])["files"]) == [
        "home/.cache/torch/kernels/entry.bin",
        "home/.triton/cache/abc/kernel.cubin",
    ]

    error = usage_error(
        capsys,
        [
            "container",
            "kernel-seed",
            str(cache),
            "--output",
            str(tmp_path / "bad.tar"),
            "--label",
            "fold",
            "--image-sha256",
            "not-a-digest",
            "--gpu-model",
            MODEL,
        ],
    )
    assert error.startswith("protrelay: ")
    assert "image_sha256" in error
    assert not (tmp_path / "bad.tar").exists()


def test_kernel_seed_reads_identity_from_the_launcher_environment(tmp_path, capsys, monkeypatch):
    cache = job_cache(tmp_path)
    output = tmp_path / "seed.tar"
    monkeypatch.setenv("PROTRELAY_CONTAINER_LABEL", "design")
    monkeypatch.setenv("PROTRELAY_CONTAINER_IMAGE", "f" * 64)
    monkeypatch.setenv("PROTRELAY_CONTAINER_GPU_MODEL", "Example_GPU-2")

    result = run(capsys, ["container", "kernel-seed", str(cache), "--output", str(output)])

    assert result["gpu_model"] == "Example_GPU-2"
    manifest = seed_manifest(output)
    assert (manifest["label"], manifest["image_sha256"], manifest["gpu_model"]) == (
        "design",
        "f" * 64,
        "Example_GPU-2",
    )

    # A flag takes precedence over the environment.
    flagged = run(
        capsys,
        [
            "container",
            "kernel-seed",
            str(cache),
            "--output",
            str(tmp_path / "flagged.tar"),
            "--label",
            "fold",
        ],
    )
    assert seed_manifest(tmp_path / flagged["path"])["label"] == "fold"


def test_kernel_seed_without_a_gpu_model_is_a_usage_error(tmp_path, capsys):
    cache = job_cache(tmp_path)
    output = tmp_path / "seed.tar"
    identity = ["--label", "fold", "--image-sha256", IMAGE]
    with mock.patch.dict(os.environ):
        for name in IDENTITY:
            os.environ.pop(name, None)

        # Neither given nor in the environment.
        error = usage_error(
            capsys, ["container", "kernel-seed", str(cache), "--output", str(output), *identity]
        )
        assert error.startswith("protrelay: ")
        assert "GPU model" in error

        # An empty flag, as a launcher reports on a node without nvidia-smi.
        error = usage_error(
            capsys,
            [
                "container",
                "kernel-seed",
                str(cache),
                "--output",
                str(output),
                *identity,
                "--gpu-model",
                "",
            ],
        )
        assert "GPU model" in error

        # An empty launcher variable.
        os.environ["PROTRELAY_CONTAINER_GPU_MODEL"] = ""
        error = usage_error(
            capsys, ["container", "kernel-seed", str(cache), "--output", str(output), *identity]
        )
        assert "GPU model" in error

        # Neither a label nor an image digest.
        os.environ["PROTRELAY_CONTAINER_GPU_MODEL"] = MODEL
        error = usage_error(
            capsys, ["container", "kernel-seed", str(cache), "--output", str(output)]
        )
        assert error.startswith("protrelay: ")
        assert "label" in error
    assert not output.exists()


def test_profile_without_sections_is_a_usage_error(tmp_path, capsys):
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps({"schema_version": 1, "bindings": {}}))
    output = tmp_path / "out"

    for argv in (
        ["container", "launchers", str(profile), "fold", "--output", str(output)],
        ["container", "mirror", str(profile), "fold", "--mirror", "/m", "--output", str(output)],
    ):
        error = usage_error(capsys, argv)
        assert error.startswith("protrelay: ")
        assert "no container deployment" in error
        assert str(profile) in error
    assert not output.exists()

    missing = usage_error(
        capsys,
        ["container", "launchers", str(tmp_path / "absent.json"), "fold", "--output", str(output)],
    )
    assert missing.startswith("protrelay: ")
    assert "absent.json" in missing


def test_documented_profile_example_is_the_packaged_example():
    text = (ROOT / "docs/slurm.md").read_text()
    section = re.search(
        r"^## Container deployment\n(.*?)(?=^## |\Z)", text, re.MULTILINE | re.DOTALL
    )
    assert section is not None, "docs/slurm.md has no 'Container deployment' section"
    block = re.search(r"^```json\n(.*?)^```$", section.group(1), re.MULTILINE | re.DOTALL)
    assert block is not None, "the section shows no JSON block"
    assert json.loads(block.group(1)) == json.loads(EXAMPLE.read_text())

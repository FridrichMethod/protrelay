import hashlib
import json
import os
import subprocess
import tarfile
from pathlib import Path

import pytest

from protrelay.runtime.deployment import Deployment, gpu_model_token
from protrelay.runtime.launcher import write_launchers
from protrelay.runtime.seeds import export_seed

IMAGE = "a" * 64
MODEL = "NVIDIA_A100-SXM4-80GB"
GPU_NAME = "NVIDIA A100-SXM4-80GB"


def _write(path: Path, data: bytes, mtime: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    os.utime(path, (mtime, mtime))


def job_cache(tmp_path: Path) -> Path:
    """Return a job cache with kernel files under home/ and scratch under tmp/."""
    cache = tmp_path / "cache"
    _write(cache / "home/.triton/cache/abc/kernel.cubin", b"\x7fELF cubin", 1_700_000_000)
    _write(cache / "home/.triton/cache/abc/kernel.json", b'{"name": "k"}', 1_700_000_100)
    _write(cache / "home/.cache/torch/kernels/entry.bin", b"torch", 1_700_000_200)
    _write(cache / "tmp/scratch.txt", b"scratch", 1_700_000_300)
    return cache


def export(cache: Path, output: Path, **changes) -> dict:
    arguments = {"label": "fold", "image_sha256": IMAGE, "gpu_model": MODEL, **changes}
    return export_seed(cache, output, **arguments)


def test_seed_holds_cache_files_and_a_manifest(tmp_path):
    cache = job_cache(tmp_path)
    output = tmp_path / "out" / "seed.tar"
    output.parent.mkdir()

    result = export(cache, output)

    data = output.read_bytes()
    assert result == {
        "path": "seed.tar",
        "sha256": hashlib.sha256(data).hexdigest(),
        "size": len(data),
        "gpu_model": MODEL,
    }
    with tarfile.open(output) as archive:
        members = archive.getmembers()
        names = [member.name for member in members]
        assert names == [
            "seed.json",
            "home",
            "home/.cache",
            "home/.cache/torch",
            "home/.cache/torch/kernels",
            "home/.cache/torch/kernels/entry.bin",
            "home/.triton",
            "home/.triton/cache",
            "home/.triton/cache/abc",
            "home/.triton/cache/abc/kernel.cubin",
            "home/.triton/cache/abc/kernel.json",
        ]
        for member in members:
            assert (member.uid, member.gid, member.uname, member.gname) == (0, 0, "", "")
            assert member.isfile() or member.isdir()
        manifest = json.loads(archive.extractfile("seed.json").read())
        assert manifest["schema_version"] == 1
        assert manifest["label"] == "fold"
        assert manifest["image_sha256"] == IMAGE
        assert manifest["gpu_model"] == MODEL
        files = {
            member.name: archive.extractfile(member).read()
            for member in members
            if member.isfile() and member.name != "seed.json"
        }
        assert manifest["files"] == {
            name: {"size": len(content), "sha256": hashlib.sha256(content).hexdigest()}
            for name, content in files.items()
        }
        assert files["home/.triton/cache/abc/kernel.cubin"] == b"\x7fELF cubin"
        assert archive.getmember("home/.triton/cache/abc/kernel.cubin").mtime == 1_700_000_000
        assert archive.getmember("home/.cache/torch/kernels/entry.bin").mtime == 1_700_000_200


def test_seed_is_reproducible(tmp_path):
    cache = job_cache(tmp_path)
    first = tmp_path / "first.tar"
    second = tmp_path / "second.tar"

    one = export(cache, first)
    two = export(cache, second)

    assert first.read_bytes() == second.read_bytes()
    assert one["sha256"] == two["sha256"]
    assert one["size"] == two["size"]


def test_tmp_and_outside_symlinks_are_left_out(tmp_path):
    cache = job_cache(tmp_path)
    outside = tmp_path / "outside"
    _write(outside / "secret.txt", b"secret", 1_700_000_400)
    home = cache / "home"
    (home / "secret-file").symlink_to(outside / "secret.txt")
    (home / "secret-dir").symlink_to(outside, target_is_directory=True)
    (home / "relative-escape").symlink_to("../../outside/secret.txt")
    (home / "into-tmp").symlink_to(cache / "tmp", target_is_directory=True)
    (home / "dangling").symlink_to(home / "missing")
    (home / "inside").symlink_to(home / ".cache/torch/kernels/entry.bin")
    os.mkfifo(home / "pipe")

    export(cache, tmp_path / "seed.tar", include=("home", "tmp"))

    with tarfile.open(tmp_path / "seed.tar") as archive:
        names = archive.getnames()
        manifest = json.loads(archive.extractfile("seed.json").read())
        inside = archive.getmember("home/inside")
        assert inside.isfile()
        assert archive.extractfile(inside).read() == b"torch"
    assert not any(name == "tmp" or name.startswith("tmp/") for name in names)
    for left_out in (
        "secret-file",
        "secret-dir",
        "relative-escape",
        "into-tmp",
        "dangling",
        "pipe",
    ):
        assert not any(name.startswith(f"home/{left_out}") for name in names), left_out
    assert not any("secret" in name for name in manifest["files"])
    assert "home/inside" in manifest["files"]


def test_include_must_stay_inside_the_cache(tmp_path):
    cache = job_cache(tmp_path)
    _write(tmp_path / "x" / "kernel.bin", b"outside", 1_700_000_000)

    for include in ("../x", "/abs", str(tmp_path / "x"), "home/../../x"):
        with pytest.raises(ValueError, match="inside the cache"):
            export(cache, tmp_path / "seed.tar", include=(include,))
    assert not (tmp_path / "seed.tar").exists()


def test_gpu_model_must_be_a_token(tmp_path):
    cache = job_cache(tmp_path)

    for model in ("NVIDIA A100", "NVIDIA/A100", ""):
        with pytest.raises(ValueError, match="GPU model token"):
            export(cache, tmp_path / "seed.tar", gpu_model=model)
    assert not (tmp_path / "seed.tar").exists()


def test_empty_selection_is_refused(tmp_path):
    cache = job_cache(tmp_path)
    (cache / "empty" / "nested").mkdir(parents=True)

    for include in (("missing",), ("tmp",), ("empty",)):
        with pytest.raises(ValueError, match="No kernel cache files"):
            export(cache, tmp_path / "seed.tar", include=include)
    assert not (tmp_path / "seed.tar").exists()


def _executable(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)
    return path


def _stored(store: Path, path: str, data: bytes) -> dict:
    target = store / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return {"path": path, "sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}


def test_launcher_unpacks_an_exported_seed(tmp_path):
    """Fixture evidence: a stub Apptainer and a stub `nvidia-smi`; no container or GPU."""
    cache = job_cache(tmp_path)
    store = tmp_path / "store"
    (store / "kernels/fold").mkdir(parents=True)
    seed = export(cache, store / "kernels/fold/seed.tar")
    stubs = tmp_path / "stub-bin"
    _executable(stubs / "nvidia-smi", f"#!/bin/bash\necho '{GPU_NAME}'\n")
    apptainer = _executable(
        tmp_path / "stub-apptainer/apptainer",
        f"#!/bin/bash\nprintf '%s\\n' \"$@\" > {tmp_path / 'apptainer-argv'}\nexit 0\n",
    )
    deployment = Deployment.parse(
        {
            "schema_version": 1,
            "bindings": {"fold": {"kind": "conda", "prefix": "/opt/protrelay/fold/env/prefix"}},
            "site_runtime": {
                "apptainer": str(apptainer),
                "sources": ["$STORE_ROOT"],
                "node_cache": "$NODE_TMP/objects",
                "job_dir": "$JOB_TMP/run",
                "binds": [],
                "pass_env": [],
            },
            "controller": _stored(store, "controllers/ctl.squashfs", b"controller"),
            "containers": {
                "fold": {
                    "image": _stored(store, "images/fold.sif", b"image"),
                    "kernels": {
                        gpu_model_token(GPU_NAME): {
                            "path": f"kernels/fold/{seed['path']}",
                            "sha256": seed["sha256"],
                            "size": seed["size"],
                        }
                    },
                    "gpu": True,
                    "compute_capabilities": ["8.0"],
                }
            },
        }
    )
    launcher = write_launchers(deployment, "fold", tmp_path / "launchers")["protrelay"]

    done = subprocess.run(
        [str(launcher), "worker"],
        env={
            "PATH": f"{stubs}{os.pathsep}{os.environ['PATH']}",
            "STORE_ROOT": str(store),
            "NODE_TMP": str(tmp_path / "node"),
            "JOB_TMP": str(tmp_path / "job"),
        },
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert done.returncode == 0, done.stderr
    assert (tmp_path / "apptainer-argv").exists()
    unpacked = tmp_path / "job/run/cache"
    for name in (
        "home/.triton/cache/abc/kernel.cubin",
        "home/.triton/cache/abc/kernel.json",
        "home/.cache/torch/kernels/entry.bin",
    ):
        assert (unpacked / name).read_bytes() == (cache / name).read_bytes(), name
    assert (unpacked / f".seed-{seed['sha256']}").exists()
    assert not (unpacked / "tmp/scratch.txt").exists()

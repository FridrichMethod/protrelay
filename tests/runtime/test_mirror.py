"""Fixture evidence for the scripts that fill and remove a campaign mirror.

Objects are random bytes in temporary source roots and a stub `cp` logs every copy.
Nothing here touches a shared filesystem or starts a container.
"""

import hashlib
import os
import shutil
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path

import pytest

from protrelay.runtime.deployment import Deployment, StoredObject
from protrelay.runtime.launcher import mirror_objects, render_mirror_fill, render_mirror_remove

LABELS = ("fold", "design")
MARKER = ".protrelay-mirror"


def file_digest(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _executable(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)
    return path


def _put(root: Path, path: str, data: bytes) -> StoredObject:
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return StoredObject(path, hashlib.sha256(data).hexdigest(), len(data))


def _entry(obj: StoredObject) -> dict:
    return {"path": obj.path, "sha256": obj.sha256, "size": obj.size}


@dataclass
class Campaign:
    root: Path
    deployment: Deployment
    shared_image: StoredObject
    relax_image: StoredObject
    controller: StoredObject
    bundle: StoredObject
    fold_a100: StoredObject
    fold_b: StoredObject
    design_a100: StoredObject

    @property
    def store(self) -> Path:
        return self.root / "store"

    @property
    def near(self) -> Path:
        return self.root / "near"

    @property
    def mirror(self) -> Path:
        return self.root / "mirror"

    def listed(self) -> list[StoredObject]:
        return mirror_objects(self.deployment, LABELS)

    def script(self, name: str, text: str) -> Path:
        return _executable(self.root / "scripts" / name, text)

    def run(self, script: Path) -> subprocess.CompletedProcess:
        env = {
            "PATH": f"{self.root / 'stub-bin'}{os.pathsep}{os.environ['PATH']}",
            "NEAR_ROOT": str(self.near),
            "STORE_ROOT": str(self.store),
        }
        return subprocess.run(
            [str(script)],
            env=env,
            cwd=self.root,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )

    def fill(self) -> subprocess.CompletedProcess:
        text = render_mirror_fill(self.deployment, LABELS, str(self.mirror))
        return self.run(self.script("fill", text))

    def remove(self) -> subprocess.CompletedProcess:
        text = render_mirror_remove(self.deployment, LABELS, str(self.mirror))
        return self.run(self.script("remove", text))

    def copy_log(self) -> list[str]:
        log = self.root / "cp.log"
        return log.read_text().splitlines() if log.exists() else []

    def tree(self) -> dict[str, bytes]:
        return {
            str(path.relative_to(self.mirror)): path.read_bytes()
            for path in sorted(self.mirror.rglob("*"))
            if path.is_file()
        }


@pytest.fixture
def campaign(tmp_path):
    store, near = tmp_path / "store", tmp_path / "near"
    shared_image = _put(store, "images/shared.sif", os.urandom(4096))
    relax_image = _put(store, "images/relax.sif", os.urandom(2048))
    controller = _put(store, "controllers/ctl.squashfs", os.urandom(3072))
    # The first source root holds the controller too; the fill must copy it from there.
    shutil.copytree(store / "controllers", near / "controllers")
    bundle = _put(store, "assets/fold.squashfs", os.urandom(1024))
    fold_a100 = _put(store, "kernels/fold/a100.tar", os.urandom(512))
    fold_b = _put(store, "kernels/fold/b.tar", os.urandom(640))
    design_a100 = _put(store, "kernels/design/a100.tar", os.urandom(768))
    real_cp = shutil.which("cp")
    _executable(
        tmp_path / "stub-bin" / "cp",
        f'#!/bin/bash\nprintf \'%s\\n\' "$*" >> {tmp_path / "cp.log"}\nexec {real_cp} "$@"\n',
    )
    binding = {"kind": "conda", "prefix": "/opt/protrelay/fold/env/prefix", "entrypoint": "python"}
    deployment = Deployment.parse(
        {
            "schema_version": 1,
            "bindings": {label: dict(binding) for label in ("fold", "design", "relax")},
            "site_runtime": {
                "apptainer": "/usr/bin/apptainer",
                "sources": ["$NEAR_ROOT", "${STORE_ROOT}"],
                "node_cache": "$NODE_TMP/objects",
                "job_dir": "$JOB_TMP/run",
                "binds": [],
                "pass_env": [],
            },
            "controller": _entry(controller),
            "containers": {
                "fold": {
                    "image": _entry(shared_image),
                    "bundles": [{**_entry(bundle), "guest": "/assets/fold"}],
                    "kernels": {
                        "NVIDIA_A100-SXM4-80GB": _entry(fold_a100),
                        "GPU_MODEL_B": _entry(fold_b),
                    },
                    "gpu": True,
                    "compute_capabilities": ["8.0", "9.0"],
                },
                "design": {
                    "image": _entry(shared_image),
                    "kernels": {"NVIDIA_A100-SXM4-80GB": _entry(design_a100)},
                    "gpu": True,
                    "compute_capabilities": ["8.0"],
                },
                "relax": {"image": _entry(relax_image), "gpu": False},
            },
        }
    )
    return Campaign(
        tmp_path,
        deployment,
        shared_image,
        relax_image,
        controller,
        bundle,
        fold_a100,
        fold_b,
        design_a100,
    )


def test_mirror_objects_are_unique_and_sorted(campaign):
    objects = mirror_objects(campaign.deployment, ["fold", "design"])
    assert objects == [
        campaign.bundle,
        campaign.controller,
        campaign.shared_image,
        campaign.design_a100,
        campaign.fold_a100,
        campaign.fold_b,
    ]
    assert [obj.path for obj in objects] == sorted(obj.path for obj in objects)
    assert [obj.path for obj in objects].count(campaign.shared_image.path) == 1
    assert campaign.relax_image not in objects
    assert mirror_objects(campaign.deployment, ["design", "fold", "fold"]) == objects
    assert mirror_objects(campaign.deployment, []) == [campaign.controller]
    with pytest.raises(ValueError, match="missing"):
        mirror_objects(campaign.deployment, ["fold", "missing"])


def test_mirror_objects_refuse_one_path_with_two_digests(campaign):
    clash = StoredObject(campaign.shared_image.path, "0" * 64, campaign.shared_image.size)
    design = campaign.deployment.containers["design"]
    containers = {**campaign.deployment.containers, "design": replace(design, image=clash)}
    deployment = replace(campaign.deployment, containers=containers)
    with pytest.raises(ValueError, match=campaign.shared_image.path):
        mirror_objects(deployment, LABELS)


def test_fill_copies_and_verifies(campaign):
    done = campaign.fill()
    assert done.returncode == 0, done.stderr
    assert (campaign.mirror / MARKER).is_file()
    listed = campaign.listed()
    for obj in listed:
        target = campaign.mirror / obj.path
        assert target.is_file() and target.stat().st_size == obj.size
        assert file_digest(target) == obj.sha256
        assert not (campaign.mirror / f"{obj.path}.partial").exists()
    assert not (campaign.mirror / campaign.relax_image.path).exists()
    copies = campaign.copy_log()
    assert len(copies) == len(listed)
    for obj in listed:
        assert sum(obj.path in line for line in copies) == 1
    controller_copy = next(line for line in copies if campaign.controller.path in line)
    assert str(campaign.near / campaign.controller.path) in controller_copy
    assert str(campaign.store / campaign.controller.path) not in controller_copy

    again = campaign.fill()
    assert again.returncode == 0, again.stderr
    assert campaign.copy_log() == copies
    for obj in listed:
        assert file_digest(campaign.mirror / obj.path) == obj.sha256


def test_fill_refuses_wrong_bytes(campaign):
    source = campaign.store / campaign.shared_image.path
    source.write_bytes(bytes(b ^ 0xFF for b in source.read_bytes()))
    done = campaign.fill()
    assert done.returncode == 66
    assert campaign.shared_image.path in done.stderr
    assert not (campaign.mirror / campaign.shared_image.path).exists()
    assert not (campaign.mirror / f"{campaign.shared_image.path}.partial").exists()
    assert (campaign.mirror / MARKER).is_file()


def test_fill_refuses_a_missing_object(campaign):
    (campaign.store / campaign.fold_b.path).unlink()
    done = campaign.fill()
    assert done.returncode == 66
    assert campaign.fold_b.path in done.stderr
    assert not (campaign.mirror / campaign.fold_b.path).exists()


def test_fill_repairs_a_wrong_mirror_file(campaign):
    assert campaign.fill().returncode == 0
    image = campaign.mirror / campaign.shared_image.path
    image.write_bytes(bytes(b ^ 0xFF for b in image.read_bytes()))
    seed = campaign.mirror / campaign.fold_a100.path
    seed.write_bytes(seed.read_bytes()[:-1])
    copies = campaign.copy_log()
    done = campaign.fill()
    assert done.returncode == 0, done.stderr
    assert file_digest(image) == campaign.shared_image.sha256
    assert file_digest(seed) == campaign.fold_a100.sha256
    repaired = campaign.copy_log()[len(copies) :]
    assert len(repaired) == 2
    assert any(campaign.shared_image.path in line for line in repaired)
    assert any(campaign.fold_a100.path in line for line in repaired)


def test_fill_replaces_a_planted_partial_link(campaign):
    # The image lives only in the second source root, so a refused copy has no fallback.
    victim = campaign.root / "outside" / "victim"
    victim.parent.mkdir()
    victim.write_bytes(b"precious")
    partial = campaign.mirror / f"{campaign.shared_image.path}.partial"
    partial.parent.mkdir(parents=True)
    partial.symlink_to(victim)
    done = campaign.fill()
    assert done.returncode == 0, done.stderr
    assert victim.read_bytes() == b"precious"
    assert not partial.exists() and not partial.is_symlink()
    image = campaign.mirror / campaign.shared_image.path
    assert image.is_file() and not image.is_symlink()
    assert file_digest(image) == campaign.shared_image.sha256


def test_fill_replaces_a_stale_partial_file(campaign):
    partial = campaign.mirror / f"{campaign.fold_b.path}.partial"
    partial.parent.mkdir(parents=True)
    partial.write_bytes(b"left by an interrupted run" * 100)
    done = campaign.fill()
    assert done.returncode == 0, done.stderr
    assert not partial.exists()
    assert file_digest(campaign.mirror / campaign.fold_b.path) == campaign.fold_b.sha256


def test_fill_refuses_a_linked_directory(campaign):
    # A directory inside the mirror that is a symbolic link would carry the copy outside.
    victim = campaign.root / "outside"
    victim.mkdir()
    (victim / "shared.sif").write_bytes(b"victim file named like the object")
    (victim / "shared.sif.partial").write_bytes(b"victim partial")
    before = {path.name: path.read_bytes() for path in victim.iterdir()}
    campaign.mirror.mkdir()
    (campaign.mirror / "images").symlink_to(victim, target_is_directory=True)
    done = campaign.fill()
    assert done.returncode == 66
    assert campaign.shared_image.path in done.stderr
    assert {path.name: path.read_bytes() for path in victim.iterdir()} == before
    assert not any(campaign.shared_image.path in line for line in campaign.copy_log())


def test_fill_refuses_a_dangling_marker_link(campaign):
    outside = campaign.root / "outside-created"
    campaign.mirror.mkdir()
    (campaign.mirror / MARKER).symlink_to(outside)
    done = campaign.fill()
    assert done.returncode == 66
    assert "protrelay mirror:" in done.stderr and MARKER in done.stderr
    assert not outside.exists()
    assert (campaign.mirror / MARKER).is_symlink()
    assert campaign.copy_log() == []


def test_fill_refuses_a_marker_link_to_a_file(campaign):
    victim = campaign.root / "outside"
    victim.write_bytes(b"precious")
    campaign.mirror.mkdir()
    (campaign.mirror / MARKER).symlink_to(victim)
    done = campaign.fill()
    assert done.returncode == 66
    assert "protrelay mirror:" in done.stderr and MARKER in done.stderr
    assert victim.read_bytes() == b"precious"
    assert campaign.copy_log() == []


def test_fill_refuses_a_marker_directory(campaign):
    (campaign.mirror / MARKER).mkdir(parents=True)
    done = campaign.fill()
    assert done.returncode == 66
    assert "protrelay mirror:" in done.stderr and MARKER in done.stderr
    assert campaign.copy_log() == []


def test_fill_reports_a_mirror_it_cannot_create(campaign):
    blocker = campaign.root / "blocker"
    blocker.write_bytes(b"a file where the mirror's parent should be")
    text = render_mirror_fill(campaign.deployment, LABELS, str(blocker / "mirror"))
    done = campaign.run(campaign.script("fill", text))
    assert done.returncode == 66
    assert "protrelay mirror:" in done.stderr
    assert blocker.read_bytes() == b"a file where the mirror's parent should be"


def test_fill_reports_a_partial_directory(campaign):
    partial = campaign.mirror / f"{campaign.shared_image.path}.partial"
    partial.mkdir(parents=True)
    (partial / "inside").write_bytes(b"kept")
    done = campaign.fill()
    assert done.returncode == 66
    assert "protrelay mirror:" in done.stderr
    assert campaign.shared_image.path in done.stderr
    assert (partial / "inside").read_bytes() == b"kept"
    assert not (campaign.mirror / campaign.shared_image.path).exists()


def test_fill_reports_a_file_in_place_of_a_directory(campaign):
    campaign.mirror.mkdir()
    (campaign.mirror / "images").write_bytes(b"a file where a directory belongs")
    done = campaign.fill()
    assert done.returncode == 66
    assert "protrelay mirror:" in done.stderr
    assert campaign.shared_image.path in done.stderr
    assert (campaign.mirror / "images").read_bytes() == b"a file where a directory belongs"


def test_fill_replaces_an_object_link_without_writing_through_it(campaign):
    victim = campaign.root / "outside"
    victim.write_bytes(b"precious")
    image = campaign.mirror / campaign.shared_image.path
    image.parent.mkdir(parents=True)
    image.symlink_to(victim)
    done = campaign.fill()
    assert done.returncode == 0, done.stderr
    assert victim.read_bytes() == b"precious"
    assert image.is_file() and not image.is_symlink()
    assert file_digest(image) == campaign.shared_image.sha256


def test_remove_deletes_only_listed_paths(campaign):
    assert campaign.fill().returncode == 0
    foreign = {
        "images/foreign.sif": b"foreign image",
        "notes.txt": b"kept",
        "kernels/fold/a100.tar.bak": b"kept too",
        "images/relax.sif": b"not listed for these labels",
    }
    for path, data in foreign.items():
        (campaign.mirror / path).write_bytes(data)
    partial = campaign.mirror / f"{campaign.bundle.path}.partial"
    partial.write_bytes(b"interrupted copy")
    done = campaign.remove()
    assert done.returncode == 0, done.stderr
    assert campaign.tree() == foreign
    for obj in campaign.listed():
        assert not (campaign.mirror / obj.path).exists()
    assert not partial.exists()
    assert not (campaign.mirror / MARKER).exists()
    # Directories the removal left empty are gone; directories still holding files stay.
    assert not (campaign.mirror / "assets").exists()
    assert not (campaign.mirror / "controllers").exists()
    assert not (campaign.mirror / "kernels" / "design").exists()
    assert (campaign.mirror / "kernels" / "fold").is_dir()
    assert (campaign.mirror / "images").is_dir()


def test_remove_deletes_an_emptied_mirror(campaign):
    assert campaign.fill().returncode == 0
    done = campaign.remove()
    assert done.returncode == 0, done.stderr
    assert not campaign.mirror.exists()


def test_remove_refuses_an_unmarked_directory(campaign):
    assert campaign.fill().returncode == 0
    (campaign.mirror / MARKER).unlink()
    before = campaign.tree()
    done = campaign.remove()
    assert done.returncode == 78
    assert MARKER in done.stderr
    assert campaign.tree() == before
    assert len(before) == len(campaign.listed())


def test_remove_refuses_a_linked_directory(campaign):
    assert campaign.fill().returncode == 0
    victim = campaign.root / "outside"
    victim.mkdir()
    (victim / "a100.tar").write_bytes(b"victim seed")
    (victim / "a100.tar.partial").write_bytes(b"victim partial")
    before = {path.name: path.read_bytes() for path in victim.iterdir()}
    fold = campaign.mirror / "kernels" / "fold"
    shutil.rmtree(fold)
    fold.symlink_to(victim, target_is_directory=True)
    kept = [obj for obj in campaign.listed() if not obj.path.startswith("kernels/fold/")]
    done = campaign.remove()
    assert done.returncode == 78
    assert campaign.fold_a100.path in done.stderr
    assert {path.name: path.read_bytes() for path in victim.iterdir()} == before
    assert fold.is_symlink()
    assert (campaign.mirror / MARKER).is_file()
    for obj in kept:
        assert file_digest(campaign.mirror / obj.path) == obj.sha256


@pytest.mark.parametrize("suffix", ["", ".partial"])
def test_remove_refuses_a_directory_at_a_listed_path(campaign, suffix):
    assert campaign.fill().returncode == 0
    name = f"{campaign.fold_b.path}{suffix}"
    if not suffix:
        (campaign.mirror / name).unlink()
    (campaign.mirror / name).mkdir()
    (campaign.mirror / name / "inside").write_bytes(b"kept")
    before = campaign.tree()
    done = campaign.remove()
    assert done.returncode == 78
    assert "protrelay mirror:" in done.stderr and name in done.stderr
    assert campaign.tree() == before
    assert (campaign.mirror / MARKER).is_file()


def test_remove_unlinks_an_object_link_without_following_it(campaign):
    assert campaign.fill().returncode == 0
    victim = campaign.root / "outside"
    victim.write_bytes(b"precious")
    image = campaign.mirror / campaign.shared_image.path
    image.unlink()
    image.symlink_to(victim)
    done = campaign.remove()
    assert done.returncode == 0, done.stderr
    assert victim.read_bytes() == b"precious"
    assert not image.is_symlink()


@pytest.mark.skipif(os.geteuid() == 0, reason="root removes files from read-only directories")
def test_remove_reports_a_path_it_cannot_remove(campaign):
    assert campaign.fill().returncode == 0
    locked = campaign.mirror / "kernels" / "fold"
    locked.chmod(0o555)
    try:
        done = campaign.remove()
    finally:
        locked.chmod(0o755)
    assert done.returncode == 78
    assert "protrelay mirror:" in done.stderr
    assert campaign.fold_a100.path in done.stderr
    # The marker stays, so the removal can run again once the path is removable.
    assert (campaign.mirror / MARKER).is_file()


def test_mirror_path_must_be_absolute(campaign):
    for render in (render_mirror_fill, render_mirror_remove):
        for mirror in ("relative", "/a/../b"):
            with pytest.raises(ValueError, match="mirror"):
                render(campaign.deployment, LABELS, mirror)

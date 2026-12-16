"""Fixture evidence for rendered container launchers.

A stub Apptainer records its argv and environment; stub `nvidia-smi`, `cp` and `df`
stand in for the host tools. Nothing here starts a container or touches a GPU.
"""

import hashlib
import io
import os
import re
import shutil
import socket
import stat
import subprocess
import sys
import tarfile
from dataclasses import dataclass, replace
from pathlib import Path

import pytest

from protrelay.runtime.deployment import Bundle, Deployment, StoredObject
from protrelay.runtime.launcher import (
    ENTRIES,
    render_launcher,
    render_mirror_fill,
    render_mirror_remove,
    write_launchers,
)

GPU_NAME = "NVIDIA A100-SXM4-80GB"
GPU_TOKEN = "NVIDIA_A100-SXM4-80GB"
SEED_MEMBER = "kernels/route.bin"


def file_digest(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _executable(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)
    return path


def _seed_archive() -> bytes:
    payload = os.urandom(512)
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        info = tarfile.TarInfo(SEED_MEMBER)
        info.size = len(payload)
        info.mtime = 1234
        archive.addfile(info, io.BytesIO(payload))
    return buffer.getvalue()


@dataclass
class Site:
    root: Path
    deployment: Deployment
    image: StoredObject
    controller: StoredObject
    bundle: StoredObject
    seed: StoredObject
    relax_image: StoredObject

    @property
    def store(self) -> Path:
        return self.root / "store"

    @property
    def stub_bin(self) -> Path:
        return self.root / "stub-bin"

    @property
    def work(self) -> Path:
        return self.root / "work"

    @property
    def node_cache(self) -> Path:
        return self.root / "node" / "objects"

    @property
    def job_dir(self) -> Path:
        return self.root / "job" / "run"

    @property
    def job_cache(self) -> Path:
        return self.job_dir / "cache"

    def launcher(self, entry: str, *, label: str = "fold", mirror: str | None = None) -> Path:
        directory = self.root / "launchers" / label / ("mirror" if mirror else "plain")
        return write_launchers(self.deployment, label, directory, mirror=mirror)[entry]

    def stub(self, name: str, text: str) -> Path:
        return _executable(self.stub_bin / name, text)

    def corrupt(self, obj: StoredObject, root: Path | None = None) -> None:
        target = (root or self.store) / obj.path
        data = target.read_bytes()
        target.write_bytes(bytes(b ^ 0xFF for b in data))

    def recorded_argv(self) -> list[str]:
        return (self.root / "apptainer-argv").read_text().split("\n")[:-1]

    def recorded_env(self) -> dict[str, str]:
        prefix = "APPTAINERENV_"
        env = {}
        for item in (self.root / "apptainer-env").read_bytes().split(b"\0"):
            name, _, value = item.decode().partition("=")
            if name.startswith(prefix):
                env[name[len(prefix) :]] = value
        return env

    def copy_log(self) -> str:
        log = self.root / "cp.log"
        return log.read_text() if log.exists() else ""

    def environment(self, env: dict[str, str] | None = None) -> dict[str, str]:
        values = {
            "PATH": f"{self.stub_bin}{os.pathsep}{os.environ['PATH']}",
            "STORE_ROOT": str(self.store),
            "NODE_TMP": str(self.root / "node"),
            "JOB_TMP": str(self.root / "job"),
        }
        values.update(env or {})
        return values


def run(launcher: Path, *argv: str, env: dict[str, str] | None = None, cwd: Path | None = None):
    site = _SITES[launcher.parents[2]]
    values = site.environment(env)
    directory = cwd or site.root
    values["PWD"] = str(directory)
    return subprocess.run(
        [str(launcher), *argv],
        env=values,
        cwd=directory,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


_SITES: dict[Path, Site] = {}


def _put(store: Path, path: str, data: bytes) -> StoredObject:
    target = store / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return StoredObject(path, hashlib.sha256(data).hexdigest(), len(data))


def _entry(obj: StoredObject) -> dict:
    return {"path": obj.path, "sha256": obj.sha256, "size": obj.size}


@pytest.fixture
def site(tmp_path):
    store = tmp_path / "store"
    image = _put(store, "images/fold.sif", os.urandom(4096))
    relax_image = _put(store, "images/relax.sif", os.urandom(2048))
    controller = _put(store, "controllers/ctl.squashfs", os.urandom(3072))
    bundle = _put(store, "assets/fold.squashfs", os.urandom(1024))
    seed = _put(store, "kernels/fold/a100.tar", _seed_archive())
    (tmp_path / "work" / "sub").mkdir(parents=True)
    apptainer = _executable(
        tmp_path / "stub-apptainer" / "apptainer",
        "#!/bin/bash\n"
        f"printf '%s\\n' \"$@\" > {tmp_path / 'apptainer-argv'}\n"
        f"env -0 > {tmp_path / 'apptainer-env'}\n"
        "exit 0\n",
    )
    real_cp = shutil.which("cp")
    stubs = tmp_path / "stub-bin"
    _executable(stubs / "nvidia-smi", f"#!/bin/bash\necho '{GPU_NAME}'\n")
    _executable(
        stubs / "cp",
        "#!/bin/bash\n"
        f"printf '%s\\n' \"$*\" >> {tmp_path / 'cp.log'}\n"
        'sleep "${STUB_CP_DELAY:-0}"\n'
        f'exec {real_cp} "$@"\n',
    )
    binding = {"kind": "conda", "prefix": "/opt/protrelay/fold/env/prefix", "entrypoint": "python"}
    deployment = Deployment.parse(
        {
            "schema_version": 1,
            "bindings": {"fold": binding, "relax": dict(binding)},
            "site_runtime": {
                "apptainer": str(apptainer),
                "sources": ["$STORE_ROOT"],
                "node_cache": "$NODE_TMP/objects",
                "job_dir": "$JOB_TMP/run",
                "binds": [str(tmp_path / "work")],
                "pass_env": ["SLURM_*", "CUDA_VISIBLE_DEVICES"],
            },
            "controller": _entry(controller),
            "containers": {
                "fold": {
                    "image": _entry(image),
                    "bundles": [{**_entry(bundle), "guest": "/assets/fold"}],
                    "kernels": {GPU_TOKEN: _entry(seed)},
                    "gpu": True,
                    "compute_capabilities": ["8.0"],
                },
                "relax": {"image": _entry(relax_image), "gpu": False},
            },
        }
    )
    built = Site(tmp_path, deployment, image, controller, bundle, seed, relax_image)
    _SITES[tmp_path / "launchers"] = built
    yield built
    _SITES.pop(tmp_path / "launchers", None)


def test_launcher_runs_the_entry_inside_the_image(site):
    done = run(site.launcher("protrelay"), "worker", "shard.json")
    argv = site.recorded_argv()
    assert done.returncode == 0, done.stderr
    assert argv[:4] == ["exec", "--containall", "--cleanenv", "--nv"]
    assert argv[-5:] == ["/ctl/venv/bin/python", "-m", "protrelay", "worker", "shard.json"]
    cache = site.node_cache
    assert f"{cache / site.bundle.sha256}:/assets/fold:image-src=/,ro" in argv
    assert f"{cache / site.controller.sha256}:/ctl:image-src=/,ro" in argv
    assert argv[-6] == str(cache / site.image.sha256)
    assert f"{site.job_cache}:/cache" in argv
    assert f"{site.work}:{site.work}" in argv
    assert not any(arg.startswith("--env") for arg in argv)


def test_the_protrelay_entry_runs_the_installed_command_line():
    # The entry's interpreter is the controller's; any interpreter with ProtRelay installed
    # must run the rest of the entry as the ProtRelay command line.
    interpreter, *rest = ENTRIES["protrelay"]
    assert interpreter == "/ctl/venv/bin/python"
    done = subprocess.run(
        [sys.executable, "-I", *rest, "--help"], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith("usage: protrelay")


def test_identity_reaches_the_container(site):
    done = run(site.launcher("protrelay"))
    assert done.returncode == 0, done.stderr
    env = site.recorded_env()
    assert env["PROTRELAY_CONTAINER_LABEL"] == "fold"
    assert env["PROTRELAY_CONTAINER_IMAGE"] == site.image.sha256
    assert env["PROTRELAY_CONTAINER_CONTROLLER"] == site.controller.sha256
    assert env["PROTRELAY_CONTAINER_BUNDLES"] == f"/assets/fold={site.bundle.sha256}"
    assert env["PROTRELAY_CONTAINER_GPU_MODEL"] == "NVIDIA_A100-SXM4-80GB"
    assert env["PROTRELAY_CONTAINER_SEED"] == site.seed.sha256
    assert env["PROTRELAY_CONTAINER_NODE"]
    assert "HOME" not in env and env["TMPDIR"] == "/cache/tmp"
    assert env["XDG_CACHE_HOME"] == "/cache/home/.cache"
    argv, job = site.recorded_argv(), site.job_dir
    # Apptainer refuses APPTAINERENV_HOME, so the home travels as --home.
    assert argv[argv.index("--home") + 1] == f"{job}/cache/home:/cache/home"
    # Under --containall /tmp is a small tmpfs, so the job's tmp directory backs it.
    assert f"{job}/cache/tmp:/tmp" in argv
    assert (site.job_cache / "home").is_dir() and (site.job_cache / "tmp").is_dir()


def test_node_is_the_kernel_hostname_not_an_inherited_variable(site):
    done = run(site.launcher("protrelay"), env={"HOSTNAME": "submit-host.example"})
    assert done.returncode == 0, done.stderr
    assert site.recorded_env()["PROTRELAY_CONTAINER_NODE"] == socket.gethostname()


def _relaunch(site: Site, name: str, **changes) -> Path:
    """Write the `protrelay` launcher of `fold` after replacing deployment fields."""
    container = site.deployment.containers["fold"]
    bundles = changes.pop("bundles", container.bundles)
    runtime = replace(site.deployment.site_runtime, **changes)
    containers = {**site.deployment.containers, "fold": replace(container, bundles=bundles)}
    deployment = replace(site.deployment, site_runtime=runtime, containers=containers)
    return write_launchers(deployment, "fold", site.root / "launchers" / "fold" / name)["protrelay"]


def _project(site, expression="$PROJECT_ROOT/repo", root=None):
    """Create ROOT/repo/scripts and return (launcher, directory, env) for that project."""
    root = root or site.root / "checkout"
    directory = root / "repo"
    (directory / "scripts").mkdir(parents=True)
    launcher = _relaunch(site, "project", project=expression)
    return launcher, directory, {"PROJECT_ROOT": str(root)}


def _pwd(site):
    argv = site.recorded_argv()
    return argv[argv.index("--pwd") + 1]


@pytest.mark.parametrize("guest", ["/assets/fold ", "/assets/fold\nbeta", "/assets/a b"])
def test_bundle_guest_is_bound_verbatim(site, guest):
    launcher = _relaunch(site, "guest", bundles=(Bundle(site.bundle, guest),))
    done = run(launcher)
    assert done.returncode == 0, done.stderr
    if "\n" not in guest:  # the stub records one argument per line
        bind = f"{site.node_cache / site.bundle.sha256}:{guest}:image-src=/,ro"
        assert bind in site.recorded_argv()
    bundles = site.recorded_env()["PROTRELAY_CONTAINER_BUNDLES"]
    assert bundles == f"{guest}={site.bundle.sha256}"


@pytest.mark.parametrize(
    ("changes", "env"),
    [
        ({"bundles": "/assets/a,b"}, None),
        ({"bundles": "/assets/a:b"}, None),
        ({"binds": ("/data,/secret",)}, None),
        ({"binds": ("/data:/secret",)}, None),
        ({}, {"JOB_TMP": "job,x"}),
        ({}, {"NODE_TMP": "node:x"}),
    ],
)
def test_bind_field_separators_are_refused(site, changes, env):
    if "bundles" in changes:
        changes = {"bundles": (Bundle(site.bundle, changes["bundles"]),)}
    if env is not None:
        env = {name: str(site.root / value) for name, value in env.items()}
    done = run(_relaunch(site, "separators", **changes), env=env)
    assert done.returncode == 78, done.stderr
    assert "Apptainer bind" in done.stderr
    assert not (site.root / "apptainer-argv").exists()


def test_seed_is_unpacked_once(site):
    launcher = site.launcher("protrelay")
    assert run(launcher).returncode == 0
    member = site.job_cache / SEED_MEMBER
    assert member.is_file()
    assert (site.job_cache / f".seed-{site.seed.sha256}").exists()
    os.utime(member, (1_000_000, 1_000_000))
    member.write_bytes(b"edited by the first task")
    os.utime(member, (1_000_000, 1_000_000))
    assert run(launcher).returncode == 0
    assert member.stat().st_mtime == 1_000_000
    assert member.read_bytes() == b"edited by the first task"
    assert site.recorded_env()["PROTRELAY_CONTAINER_SEED"] == site.seed.sha256


def test_cached_object_is_not_copied_again(site):
    launcher = site.launcher("protrelay")
    assert run(launcher).returncode == 0
    copies = site.copy_log()
    assert copies.count(site.image.path) == 1
    shutil.rmtree(site.store)
    done = run(launcher)
    assert done.returncode == 0, done.stderr
    assert site.copy_log() == copies
    assert site.recorded_argv()[-4] == str(site.node_cache / site.image.sha256)


def test_outside_an_allocation_is_refused(site):
    done = run(site.launcher("protrelay"), env={"JOB_TMP": ""})
    assert done.returncode == 78 and "requires an allocation" in done.stderr
    assert not (site.root / "apptainer-argv").exists()


def test_unset_node_variable_is_refused(site):
    values = site.environment()
    del values["NODE_TMP"]
    launcher = site.launcher("protrelay")
    done = subprocess.run(
        [str(launcher)], env=values, cwd=site.root, capture_output=True, text=True, check=False
    )
    assert done.returncode == 78 and "requires an allocation" in done.stderr


def test_same_size_wrong_bytes_is_refused(site):
    site.corrupt(site.image)
    done = run(site.launcher("protrelay"))
    assert done.returncode == 66 and site.image.path in done.stderr
    assert not (site.node_cache / site.image.sha256).exists()
    assert not list(site.node_cache.glob(f"{site.image.sha256}.partial.*"))
    assert not (site.root / "apptainer-argv").exists()


def test_partial_copy_is_never_used(site):
    (site.node_cache).mkdir(parents=True)
    (site.node_cache / f"{site.image.sha256}.partial.999").write_bytes(b"x" * site.image.size)
    assert run(site.launcher("protrelay")).returncode == 0
    assert file_digest(site.node_cache / site.image.sha256) == site.image.sha256


def test_stale_partial_copies_are_removed(site):
    site.node_cache.mkdir(parents=True)
    stale = site.node_cache / f"{site.image.sha256}.partial.998"
    fresh = site.node_cache / f"{site.image.sha256}.partial.997"
    stale.write_bytes(b"x")
    fresh.write_bytes(b"x")
    os.utime(stale, (1_000_000, 1_000_000))
    assert run(site.launcher("protrelay")).returncode == 0
    assert not stale.exists() and fresh.exists()


def test_mirror_is_read_before_the_store(site):
    mirror = site.root / "mirror"
    (mirror / site.image.path).parent.mkdir(parents=True)
    shutil.copy2(site.store / site.image.path, mirror / site.image.path)
    site.corrupt(site.image)
    done = run(site.launcher("protrelay", mirror=str(mirror)))
    assert done.returncode == 0, done.stderr
    assert file_digest(site.node_cache / site.image.sha256) == site.image.sha256
    copies = site.copy_log()
    assert str(mirror / site.image.path) in copies
    assert str(site.store / site.image.path) not in copies


def test_missing_mirror_object_falls_back_to_the_store(site):
    mirror = site.root / "mirror"
    mirror.mkdir()
    done = run(site.launcher("protrelay", mirror=str(mirror)))
    assert done.returncode == 0, done.stderr
    assert file_digest(site.node_cache / site.image.sha256) == site.image.sha256
    assert str(site.store / site.image.path) in site.copy_log()


def test_low_space_binds_the_verified_source(site):
    site.stub("df", "#!/bin/bash\necho 0\n")
    done = run(site.launcher("protrelay"))
    assert done.returncode == 0, done.stderr
    argv = site.recorded_argv()
    assert argv[-4] == str(site.store / site.image.path)
    assert f"{site.store / site.bundle.path}:/assets/fold:image-src=/,ro" in argv
    assert f"{site.store / site.controller.path}:/ctl:image-src=/,ro" in argv
    assert (site.job_cache / SEED_MEMBER).is_file()
    assert [p.name for p in site.node_cache.iterdir() if not p.name.endswith(".lock")] == []
    assert site.copy_log() == ""


def test_low_space_still_refuses_wrong_bytes(site):
    site.stub("df", "#!/bin/bash\necho 0\n")
    site.corrupt(site.controller)
    done = run(site.launcher("protrelay"))
    assert done.returncode == 66 and site.controller.path in done.stderr


def test_concurrent_launchers_copy_once(site):
    launcher = site.launcher("protrelay")
    values = site.environment({"STUB_CP_DELAY": "0.3"})
    procs = [
        subprocess.Popen(
            [str(launcher)],
            env=values,
            cwd=site.root,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        for _ in range(4)
    ]
    codes = [proc.wait(timeout=60) for proc in procs]
    for proc in procs:
        proc.stderr.close()
    assert all(code == 0 for code in codes) and site.copy_log().count(site.image.path) == 1
    assert file_digest(site.node_cache / site.image.sha256) == site.image.sha256


def test_environment_values_pass_verbatim(site):
    value = "n[01-02],m03 x"
    done = run(
        site.launcher("protrelay"),
        env={"SLURM_JOB_NODELIST": value, "CUDA_VISIBLE_DEVICES": "0,1", "UNLISTED": "1"},
    )
    assert done.returncode == 0, done.stderr
    env = site.recorded_env()
    assert env["SLURM_JOB_NODELIST"] == value and "UNLISTED" not in env
    assert env["CUDA_VISIBLE_DEVICES"] == "0,1"


def test_foreign_container_environment_is_dropped(site):
    done = run(site.launcher("protrelay"), env={"APPTAINERENV_STRAY": "1"})
    assert done.returncode == 0, done.stderr
    assert "STRAY" not in site.recorded_env()


def test_working_directory_outside_binds_falls_back(site):
    launcher = site.launcher("protrelay")
    assert run(launcher, cwd=site.root).returncode == 0
    argv = site.recorded_argv()
    assert argv[argv.index("--pwd") + 1] == "/cache/home"
    inside = site.work / "sub"
    assert run(launcher, cwd=inside).returncode == 0
    argv = site.recorded_argv()
    assert argv[argv.index("--pwd") + 1] == str(inside)
    assert run(launcher, cwd=site.work).returncode == 0
    argv = site.recorded_argv()
    assert argv[argv.index("--pwd") + 1] == str(site.work)


def test_project_directory_is_bound_read_only_and_reported(site):
    launcher, directory, env = _project(site)
    done = run(launcher, env=env)
    assert done.returncode == 0, done.stderr
    assert f"{directory}:/project:ro" in site.recorded_argv()
    assert site.recorded_env()["PROTRELAY_CONTAINER_PROJECT"] == str(directory)


def test_launcher_without_a_project_binds_nothing_there(site):
    launcher = site.launcher("protrelay")
    done = run(launcher)
    assert done.returncode == 0, done.stderr
    assert not any(":/project" in arg for arg in site.recorded_argv())
    assert site.recorded_env()["PROTRELAY_CONTAINER_PROJECT"] == ""
    assert "PR_PROJECT=()" in launcher.read_text().splitlines()


@pytest.mark.parametrize("case", ["empty", "relative", "missing", "file", "root"])
def test_project_that_is_not_a_directory_is_refused(site, case):
    expression = "$PROJECT_ROOT" if case == "root" else "$PROJECT_ROOT/repo"
    launcher, directory, env = _project(site, expression=expression)
    cwd = None
    if case == "empty":
        env = {"PROJECT_ROOT": ""}
    elif case == "root":
        # A directory, but nothing is left of it once its slash is dropped.
        env = {"PROJECT_ROOT": "/"}
    elif case == "relative":
        # checkout/repo exists below the working directory, but it is not absolute.
        env, cwd = {"PROJECT_ROOT": "checkout"}, site.root
    elif case == "missing":
        shutil.rmtree(directory)
    else:
        shutil.rmtree(directory)
        directory.write_text("a file, not a directory\n")
    done = run(launcher, env=env, cwd=cwd)
    assert done.returncode == 78, done.stderr
    assert "site_runtime.project" in done.stderr
    assert not (site.root / "apptainer-argv").exists()
    assert site.copy_log() == ""


def test_working_directory_in_the_project_maps_to_the_guest(site):
    launcher, directory, env = _project(site)
    sibling = directory.parent / "repo2"
    sibling.mkdir()
    for cwd, expected in (
        (directory, "/project"),
        (directory / "scripts", "/project/scripts"),
        (sibling, "/cache/home"),
    ):
        done = run(launcher, env=env, cwd=cwd)
        assert done.returncode == 0, done.stderr
        assert _pwd(site) == expected, cwd


def test_project_under_a_bind_keeps_the_guest_working_directory(site):
    launcher, directory, env = _project(site, expression=str(site.work / "repo"), root=site.work)
    for cwd, expected in (
        (directory / "scripts", "/project/scripts"),
        (site.work / "sub", str(site.work / "sub")),
    ):
        done = run(launcher, env=env, cwd=cwd)
        assert done.returncode == 0, done.stderr
        assert _pwd(site) == expected, cwd
    # Read-only at /project, and writable at its own host path through the binds entry.
    argv = site.recorded_argv()
    assert f"{directory}:/project:ro" in argv and f"{site.work}:{site.work}" in argv


def test_project_with_a_trailing_slash_is_the_same_directory(site):
    launcher, directory, env = _project(site, expression="$PROJECT_ROOT/repo/")
    done = run(launcher, env=env, cwd=directory / "scripts")
    assert done.returncode == 0, done.stderr
    assert f"{directory}:/project:ro" in site.recorded_argv()
    assert site.recorded_env()["PROTRELAY_CONTAINER_PROJECT"] == str(directory)
    assert _pwd(site) == "/project/scripts"


@pytest.mark.parametrize(
    ("expression", "value"),
    [
        ("$PROJECT_ROOT/repo", "{root}/"),
        ("$PROJECT_ROOT/repo", "{parent}/./checkout"),
        ("$PROJECT_ROOT/.//repo/.", "{root}"),
    ],
)
def test_project_path_with_repeated_slashes_or_dot_segments_is_the_same_directory(
    site, expression, value
):
    launcher, directory, _ = _project(site, expression=expression)
    root = directory.parent
    env = {"PROJECT_ROOT": value.format(root=root, parent=root.parent)}
    done = run(launcher, env=env, cwd=directory / "scripts")
    assert done.returncode == 0, done.stderr
    assert f"{directory}:/project:ro" in site.recorded_argv()
    assert site.recorded_env()["PROTRELAY_CONTAINER_PROJECT"] == str(directory)
    assert _pwd(site) == "/project/scripts"


def test_project_path_with_a_bind_separator_is_refused(site):
    launcher, _, env = _project(site, root=site.root / "a:b")
    done = run(launcher, env=env)
    assert done.returncode == 78, done.stderr
    assert "cannot pass" in done.stderr
    assert not (site.root / "apptainer-argv").exists()


def test_cpu_label_has_no_nv_and_no_seed(site):
    done = run(site.launcher("protrelay", label="relax"), "worker")
    assert done.returncode == 0, done.stderr
    argv = site.recorded_argv()
    assert "--nv" not in argv
    assert argv[-5] == str(site.node_cache / site.relax_image.sha256)
    env = site.recorded_env()
    assert env["PROTRELAY_CONTAINER_LABEL"] == "relax"
    assert env["PROTRELAY_CONTAINER_GPU_MODEL"] == ""
    assert env["PROTRELAY_CONTAINER_SEED"] == ""
    assert env["PROTRELAY_CONTAINER_BUNDLES"] == ""
    assert not list(site.job_cache.glob(".seed-*"))
    assert not (site.job_cache / SEED_MEMBER).exists()


def test_worker_and_python_launchers_need_no_kit(site):
    directory = site.root / "launchers" / "fold" / "plain"
    paths = write_launchers(site.deployment, "fold", directory)
    assert paths == {name: directory / name for name in ENTRIES}
    assert set(paths) == {"protrelay", "python"}
    for path in paths.values():
        assert stat.S_IMODE(path.stat().st_mode) == 0o755
        assert path.read_text().startswith("#!/bin/bash\nset -euo pipefail\n")
    assert run(paths["python"], "-c", "x").returncode == 0
    assert site.recorded_argv()[-3:] == ["/ctl/venv/bin/python", "-c", "x"]
    assert run(paths["protrelay"], "worker", "shard.json").returncode == 0
    assert site.recorded_argv()[-5:] == [
        "/ctl/venv/bin/python", "-m", "protrelay", "worker", "shard.json"
    ]


def test_unknown_label_or_entry_is_refused(site):
    with pytest.raises(ValueError, match="missing"):
        render_launcher(site.deployment, "missing", "protrelay")
    with pytest.raises(ValueError, match="bash"):
        render_launcher(site.deployment, "fold", "bash")
    for mirror in ("relative/mirror", "/mirror/../store"):
        with pytest.raises(ValueError, match="mirror"):
            render_launcher(site.deployment, "fold", "protrelay", mirror=mirror)


def test_a_list_rendered_empty_is_expanded_with_a_guard(site):
    """Under `set -u`, bash before 4.4 reads `"${name[@]}"` of an empty array as unbound.

    Compute nodes run the system bash, which on Sherlock is 4.2.46, so a launcher that
    expands a list the header rendered empty, such as the kernel seeds of a GPU label
    that has none yet, would exit before it reached the image.
    """
    container = replace(site.deployment.containers["fold"], bundles=(), kernels={})
    bare = replace(site.deployment, containers={**site.deployment.containers, "fold": container})
    scripts = [render_launcher(bare, "fold", entry) for entry in ENTRIES]
    scripts += [render_launcher(site.deployment, "relax", "protrelay")]
    scripts += [
        render_mirror_fill(site.deployment, ["relax"], "/mirror"),
        render_mirror_remove(site.deployment, ["relax"], "/mirror"),
    ]
    seen = set()
    for text in scripts:
        for name in re.findall(r"^(PR_\w+)=\(\)$", text, re.MULTILINE):
            seen.add(name)
            guard = f'${{{name}[@]+"${{{name}[@]}}"}}'
            assert f'"${{{name}[@]}}"' not in text.replace(guard, ""), (
                f"{name} can be rendered empty and is expanded without the guard"
            )
    assert {"PR_KERNELS", "PR_BUNDLES"} <= seen, seen

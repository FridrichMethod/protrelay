"""Fixture evidence for controller builds.

The build script is rendered from a git repository written to a temporary directory and
run against a stub Apptainer and a stub `mksquashfs` that record their argv; the stub
runs the receipt code of the script with stand-in package versions. Nothing here builds a
controller, starts a container or touches a GPU.
"""

import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
from importlib.resources import files
from pathlib import Path

import pytest

from protrelay.cli import main
from protrelay.runtime.controller import controller_inputs, inputs_id, render_controller_script
from protrelay.runtime.deployment import Deployment

EXAMPLE = Path(__file__).resolve().parents[2] / "examples/containers/profile.json"
NAME = "demo-ctl"
INPUTS = (".python-version", "pyproject.toml", "uv.lock")
HEADER = [
    "PR_NAME",
    "PR_COMMIT",
    "PR_REPO",
    "PR_PYTHON",
    "PR_ID",
    "PR_INPUTS",
    "PR_BASE",
    "PR_BASE_SHA256",
    "PR_STORE",
    "PR_WORK",
    "PR_APPTAINER",
    "PR_MKSQUASHFS",
]
RECEIPT_KEYS = {
    "schema_version",
    "name",
    "commit",
    "inputs",
    "inputs_id",
    "python",
    "base_image_sha256",
    "protrelay",
    "shk",
    "package",
}
# The repository's git runs without the user's or the system's configuration.
GIT_ENV = {
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_AUTHOR_NAME": "Test",
    "GIT_AUTHOR_EMAIL": "test@example.org",
    "GIT_COMMITTER_NAME": "Test",
    "GIT_COMMITTER_EMAIL": "test@example.org",
}

# Records each call as one JSON line. The install writes a stand-in interpreter and
# environment into the directory bound at /ctl; the receipt code of the read-back runs with
# stand-in package versions, one stand-in editable distribution per entry of STUB_EDITABLE
# ({name: url}) beside a registry distribution without direct_url.json and a non-editable
# install of a directory outside /project, and records the modules it imports, each of
# which has the file STUB_FILE.
APPTAINER_STUB = r"""
import importlib, importlib.metadata, json, os, sys, types
from pathlib import Path

def record(entry):
    with open(os.environ["STUB_LOG"], "a") as log:
        log.write(json.dumps(entry) + "\n")

args = sys.argv[1:]
record(["apptainer", *args])
index, binds = 1, {}
while args[index].startswith("--"):
    if args[index] in ("--containall", "--cleanenv"):
        index += 1
        continue
    if args[index] == "--bind":
        source, target = args[index + 1].split(":")[:2]
        binds[target] = Path(source)
    index += 2
command = args[index + 1:]
if command[:2] == ["uv", "sync"]:
    ctl = binds["/ctl"]
    (ctl / "python/cpython-3.12/bin").mkdir(parents=True)
    (ctl / "python/cpython-3.12/bin/python3.12").write_text("python\n")
    (ctl / "venv/bin").mkdir(parents=True)
    (ctl / "venv/bin/python").write_text(os.environ.get("STUB_PYTHON", "python\n"))
elif os.environ.get("STUB_FAIL") in command:
    sys.exit(1)
elif command == ["/ctl/venv/bin/shk", "--version"]:
    print("shk 0.17.0")
elif command[:3] == ["/ctl/venv/bin/python", "-I", "-c"]:
    versions = {"protrelay": "0.2.0", "sherlock-kit": "0.17.0", "demo-ctl": "1.0"}
    importlib.metadata.version = versions.__getitem__

    class Distribution:
        def __init__(self, name, direct):
            self.name, self.direct = name, direct

        def read_text(self, filename):
            if filename != "direct_url.json" or self.direct is None:
                return None
            return json.dumps(self.direct)

    # The receipt code runs with these globals: the stand-ins bind what they use as defaults.
    stub_editable = json.loads(
        os.environ.get("STUB_EDITABLE", '{"demo-ctl": "file:///project"}')
    )
    entries = {
        "registry-dep": None,
        "local-dep": {"url": "file:///elsewhere/local-dep", "dir_info": {}},
        **{
            key: {"url": url, "dir_info": {"editable": True}}
            for key, url in stub_editable.items()
        },
    }
    importlib.metadata.distributions = lambda entries=entries, cls=Distribution: (
        cls(key, direct) for key, direct in entries.items()
    )
    location = os.environ.get("STUB_FILE", "/project/src/demo_ctl/__init__.py")

    def import_module(name, log=record, location=location):
        log(["import", name])
        return types.SimpleNamespace(__file__=location)

    importlib.import_module = import_module
    sys.argv = ["-c", *command[4:]]
    exec(command[3])
"""

# Packs the listing of the source tree, so the same tree gives the same bytes.
MKSQUASHFS_STUB = r"""
import json, os, sys
from pathlib import Path

with open(os.environ["STUB_LOG"], "a") as log:
    log.write(json.dumps(["mksquashfs", *sys.argv[1:]]) + "\n")
source = Path(sys.argv[1])
listing = sorted(str(path.relative_to(source)) for path in source.rglob("*"))
Path(sys.argv[2]).write_text("squashfs\n" + "\n".join(listing) + "\n")
"""

# Stands in for `nproc`: the number of processors the allocation grants the script.
PROCESSORS = "3"


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(repo: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(repo), *args],
        env={**os.environ, **GIT_ENV},
        check=True,
        capture_output=True,
        text=True,
    )
    return done.stdout.strip()


def commit(repo: Path) -> str:
    git(repo, "add", "--all")
    git(repo, "commit", "--quiet", "--message", "state")
    return git(repo, "rev-parse", "HEAD")


def make_repo(path: Path, *, python: str | None = "3.12\n", name: str = NAME) -> Path:
    """Write and commit a consuming repository with the files a controller build reads."""
    (path / "src/demo_ctl").mkdir(parents=True)
    (path / "src/demo_ctl/__init__.py").write_text("")
    (path / "pyproject.toml").write_text(f'[project]\nname = "{name}"\nversion = "1.0"\n')
    (path / "uv.lock").write_text("version = 1\n")
    (path / "README.md").write_text("demo\n")
    if python is not None:
        (path / ".python-version").write_text(python)
    git(path, "init", "--quiet")
    commit(path)
    return path


def write_profile(tmp_path: Path, inputs=INPUTS) -> Path:
    """Write the portable example profile with `inputs` as its controller inputs.

    The recorded ids are stale on purpose: a render reads only the paths.
    """
    payload = json.loads(EXAMPLE.read_text())
    if inputs is not None:
        payload["controller"]["inputs"] = {path: "0" * 40 for path in inputs}
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(payload))
    return path


def render(profile: Path, checkout: Path, **changes) -> str:
    arguments = {
        "repo": str(checkout),
        "base": "/inputs/base.sif",
        "base_sha256": "1" * 64,
        "store": "/store",
        "work": "/work",
        **changes,
    }
    return render_controller_script(profile, **arguments)


def header(text: str) -> dict[str, str]:
    """Return the PR_* assignments of a rendered script, in order, unquoted."""
    lines = text.split("\n")
    assert lines[:2] == ["#!/bin/bash", "set -euo pipefail"]
    values = {}
    for line in lines[2:]:
        if not line.startswith("PR_"):
            break
        name, _, value = line.partition("=")
        values[name] = shlex.split(value)[0]
    return values


def test_inputs_id_is_the_sha256_of_sorted_path_lines():
    inputs = {"uv.lock": "1" * 40, "pyproject.toml": "2" * 40, "src/demo": "3" * 40}
    # printf 'pyproject.toml 22..2\nsrc/demo 33..3\nuv.lock 11..1\n' | sha256sum | cut -c1-12
    assert inputs_id(inputs) == "a5dbad9e4411"
    assert inputs_id(dict(reversed(list(inputs.items())))) == "a5dbad9e4411"
    assert inputs_id({**inputs, "uv.lock": "4" * 40}) != "a5dbad9e4411"


def test_controller_inputs_are_the_git_object_ids_of_the_paths(tmp_path):
    repo = make_repo(tmp_path / "repo")
    paths = ("uv.lock", "pyproject.toml", "src/demo_ctl")
    first = git(repo, "rev-parse", "HEAD")
    inputs = controller_inputs(repo, paths, "HEAD")
    assert list(inputs) == sorted(paths)
    assert inputs == {path: git(repo, "rev-parse", f"HEAD:{path}") for path in paths}
    # A directory is identified by its tree, a file by its blob.
    assert git(repo, "cat-file", "-t", inputs["src/demo_ctl"]) == "tree"
    assert git(repo, "cat-file", "-t", inputs["uv.lock"]) == "blob"

    # A change outside the inputs keeps the id; a change to an input moves it.
    (repo / "README.md").write_text("changed\n")
    commit(repo)
    assert controller_inputs(repo, paths, "HEAD") == inputs
    (repo / "src/demo_ctl/core.py").write_text("x = 1\n")
    commit(repo)
    moved = controller_inputs(str(repo), paths, "HEAD")
    assert moved["src/demo_ctl"] != inputs["src/demo_ctl"]
    assert inputs_id(moved) != inputs_id(inputs)
    assert controller_inputs(repo, paths, first) == inputs


def test_controller_inputs_refuse_a_missing_or_unnormalized_path(tmp_path):
    repo = make_repo(tmp_path / "repo")
    with pytest.raises(ValueError, match="src/missing"):
        controller_inputs(repo, ["pyproject.toml", "src/missing"], "HEAD")
    for path in ("./src/demo_ctl", "src/demo_ctl/", "/pyproject.toml", "src/../uv.lock", ".", ""):
        with pytest.raises(ValueError, match="normalized relative path"):
            controller_inputs(repo, [path], "HEAD")


def test_render_states_the_build_in_the_header(tmp_path):
    repo = make_repo(tmp_path / "repo")
    head = git(repo, "rev-parse", "HEAD")
    text = render(write_profile(tmp_path), repo, apptainer="/usr/bin/apptainer")
    values = header(text)
    assert list(values) == HEADER
    inputs = {path: git(repo, "rev-parse", f"HEAD:{path}") for path in sorted(INPUTS)}
    assert values == {
        "PR_NAME": NAME,
        "PR_COMMIT": head,
        "PR_REPO": str(repo),
        "PR_PYTHON": "3.12",
        "PR_ID": inputs_id(inputs),
        "PR_INPUTS": json.dumps(inputs),
        "PR_BASE": "/inputs/base.sif",
        "PR_BASE_SHA256": "1" * 64,
        "PR_STORE": "/store",
        "PR_WORK": "/work",
        "PR_APPTAINER": "/usr/bin/apptainer",
        "PR_MKSQUASHFS": "mksquashfs",
    }
    # The full commit sha, not an abbreviation.
    assert re.fullmatch(r"[0-9a-f]{40}", values["PR_COMMIT"])
    body = files("protrelay.runtime").joinpath("controller_build.sh").read_text()
    assert text.endswith("\n" + body)

    script = tmp_path / "build.sh"
    script.write_text(text)
    done = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr


def test_render_refuses_a_repository_with_changes(tmp_path):
    repo = make_repo(tmp_path / "repo")
    profile = write_profile(tmp_path)
    (repo / "README.md").write_text("changed\n")
    with pytest.raises(ValueError, match="has uncommitted changes"):
        render(profile, repo)
    git(repo, "checkout", "--", "README.md")
    (repo / "untracked.txt").write_text("new\n")
    with pytest.raises(ValueError, match="has uncommitted changes"):
        render(profile, repo)


def test_render_refuses_a_commit_without_python_version_or_project_name(tmp_path):
    profile = write_profile(tmp_path)
    with pytest.raises(ValueError, match="holds no file .python-version"):
        render(profile, make_repo(tmp_path / "no-python", python=None))
    with pytest.raises(ValueError, match="names no single interpreter"):
        render(profile, make_repo(tmp_path / "two-pythons", python="3.12\n3.13\n"))
    with pytest.raises(ValueError, match="states no valid \\[project\\] name"):
        render(profile, make_repo(tmp_path / "bad-name", name="-demo"))
    unnamed = make_repo(tmp_path / "unnamed")
    (unnamed / "pyproject.toml").write_text("[tool.x]\n")
    commit(unnamed)
    with pytest.raises(ValueError, match="states no valid \\[project\\] name: None"):
        render(profile, unnamed)


def test_render_refuses_missing_or_empty_inputs(tmp_path):
    repo = make_repo(tmp_path / "repo")
    with pytest.raises(ValueError, match="src/missing"):
        render(write_profile(tmp_path, inputs=[*INPUTS, "src/missing"]), repo)
    for inputs in ([], None):
        with pytest.raises(ValueError, match="controller.inputs of the profile .* names no path"):
            render(write_profile(tmp_path, inputs=inputs), repo)
    bare = tmp_path / "bare.json"
    bare.write_text(json.dumps({"schema_version": 1, "bindings": {}}))
    with pytest.raises(ValueError, match="controller.inputs of the profile .* names no path"):
        render(bare, repo)
    for controller, where in (([], "controller"), ({"inputs": ["uv.lock"]}, "controller.inputs")):
        bare.write_text(json.dumps({"controller": controller}))
        with pytest.raises(ValueError, match=f"{where} must be an object"):
            render(bare, repo)


@pytest.mark.parametrize("missing", [".python-version", "pyproject.toml", "uv.lock"])
def test_render_refuses_inputs_without_a_required_file(tmp_path, missing):
    repo = make_repo(tmp_path / "repo")
    inputs = [path for path in INPUTS if path != missing] + ["README.md"]
    with pytest.raises(ValueError, match=f"controller.inputs of the profile .* lacks {missing}"):
        render(write_profile(tmp_path, inputs=inputs), repo)


def test_render_reads_only_the_input_paths_of_the_profile(tmp_path):
    # The first build of a deployment starts from a profile whose controller holds only the
    # input paths; the build prints the record that completes it.
    repo = make_repo(tmp_path / "repo")
    first = tmp_path / "first.json"
    first.write_text(json.dumps({"controller": {"inputs": dict.fromkeys(INPUTS, "")}}))
    assert render(first, repo) == render(write_profile(tmp_path), repo)


def test_render_refuses_a_directory_below_the_top_of_the_checkout(tmp_path):
    repo = make_repo(tmp_path / "repo")
    with pytest.raises(ValueError, match="repo/src is not the top level of its checkout"):
        render(write_profile(tmp_path), repo / "src")


def test_render_refuses_a_malformed_digest(tmp_path):
    repo = make_repo(tmp_path / "repo")
    profile = write_profile(tmp_path)
    for value in ("1" * 63, "A" * 64, None):
        with pytest.raises(ValueError, match="base_sha256 must be 64 lowercase hex digits"):
            render(profile, repo, base_sha256=value)


@pytest.mark.parametrize("name", ["repo", "base", "store", "work"])
def test_render_refuses_a_path_that_is_not_an_absolute_string(tmp_path, name):
    repo = make_repo(tmp_path / "repo")
    profile = write_profile(tmp_path)
    for value in ("relative/path", f"{repo}/../repo"):
        with pytest.raises(ValueError, match=f"{name} must be an absolute POSIX path"):
            render(profile, repo, **{name: value})
    with pytest.raises(ValueError, match=f"{name} must be a string"):
        render(profile, repo, **{name: Path("/inputs")})


def test_render_refuses_a_work_directory_that_cannot_be_bound(tmp_path):
    repo = make_repo(tmp_path / "repo")
    for work in ("/work,x", "/work:x"):
        with pytest.raises(ValueError, match="work must not contain ',' or ':'"):
            render(write_profile(tmp_path), repo, work=work)


def test_command_writes_an_executable_script(tmp_path, capsys):
    repo = make_repo(tmp_path / "repo")
    profile = write_profile(tmp_path)
    output = tmp_path / "out/controller.sh"
    argv = [
        "container", "controller-script", str(profile), str(repo),
        "--base", "/inputs/base.sif", "--base-sha256", "1" * 64,
        "--store", "/store", "--work", "/work", "--output", str(output),
    ]  # fmt: skip
    assert main(argv) in (None, 0)
    identity = inputs_id(controller_inputs(repo, INPUTS, "HEAD"))
    printed = json.loads(capsys.readouterr().out)
    assert printed == {"name": NAME, "id": identity, "script": str(output)}
    assert output.stat().st_mode & 0o777 == 0o755
    assert output.read_text() == render(profile, repo)

    # A refused repository ends the command with status 2 before anything is written.
    (repo / "README.md").write_text("changed\n")
    refused = tmp_path / "refused.sh"
    with pytest.raises(SystemExit) as stopped:
        main([*argv[:-1], str(refused)])
    assert stopped.value.code == 2
    assert f"protrelay: The repository {repo} has uncommitted changes" in capsys.readouterr().err
    assert not refused.exists()


def test_no_site_string_in_the_code_or_the_tests():
    runtime = files("protrelay.runtime")
    texts = {
        "controller.py": runtime.joinpath("controller.py").read_text(),
        "controller_build.sh": runtime.joinpath("controller_build.sh").read_text(),
        "test_controller.py": Path(__file__).read_text(),
    }
    for name, text in texts.items():
        assert not re.search(r"\$\{?(OAK|GROUP_HOME|L_SCRATCH_JOB)\b", text), name


def _stub(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!{sys.executable}\n{body}")
    path.chmod(0o755)
    return path


class Site:
    """A repository, its profile, a base image, a store and the stubs of controller builds."""

    def __init__(self, tmp_path: Path):
        self.root = tmp_path
        self.repo = make_repo(tmp_path / "repo")
        self.profile = write_profile(tmp_path)
        self.base = tmp_path / "inputs/base.sif"
        self.base.parent.mkdir(parents=True)
        self.base.write_bytes(os.urandom(256))
        self.store = tmp_path / "store"
        self.log = tmp_path / "calls.jsonl"
        self.apptainer = _stub(tmp_path / "stub-bin/apptainer", APPTAINER_STUB)
        self.mksquashfs = _stub(tmp_path / "stub-bin/mksquashfs", MKSQUASHFS_STUB)
        self.path = tmp_path / "stub-path"
        _stub(self.path / "nproc", f"print({PROCESSORS})\n")
        self.inputs = controller_inputs(self.repo, INPUTS, "HEAD")
        self.stem = f"{NAME}-{inputs_id(self.inputs)}"

    def script(self, work: str = "work", base_sha256: str | None = None) -> Path:
        text = render_controller_script(
            self.profile,
            str(self.repo),
            base=str(self.base),
            base_sha256=base_sha256 or sha256(self.base),
            store=str(self.store),
            work=str(self.root / work),
            apptainer=str(self.apptainer),
            mksquashfs=str(self.mksquashfs),
        )
        path = self.root / f"{work}.sh"
        path.write_text(text)
        return path

    def run(self, script: Path, **env: str) -> subprocess.CompletedProcess:
        variables = {**os.environ, "STUB_LOG": str(self.log), **env}
        variables["PATH"] = f"{self.path}{os.pathsep}{os.environ.get('PATH', os.defpath)}"
        return subprocess.run(
            ["bash", str(script)], env=variables, capture_output=True, text=True, check=False
        )

    def calls(self) -> list[list[str]]:
        if not self.log.exists():
            return []
        return [json.loads(line) for line in self.log.read_text().splitlines()]


def _exec(call: list[str]) -> tuple[list[tuple[str, str]], str, list[str]]:
    """Split an `apptainer exec` call into (option pairs, image, command)."""
    assert call[:2] == ["apptainer", "exec"], call
    pairs, index = [], 2
    while call[index].startswith("--"):
        if call[index] in ("--containall", "--cleanenv"):
            pairs.append((call[index], ""))
            index += 1
        else:
            pairs.append((call[index], call[index + 1]))
            index += 2
    return pairs, call[index], call[index + 1 :]


def test_build_script_installs_packs_reads_back_and_stores(tmp_path):
    site = Site(tmp_path)
    done = site.run(site.script())
    assert done.returncode == 0, done.stderr
    work = tmp_path / "work" / site.stem
    squashfs = work / f"{site.stem}.squashfs"
    calls = site.calls()
    assert [call[0] for call in calls] == [
        "apptainer", "mksquashfs", "apptainer", "apptainer", "apptainer", "import", "import",
    ]  # fmt: skip

    # The install runs in the base image with nothing of the host but the work directory,
    # and in the tree bound at /project, so that the editable links point there.
    pairs, image, command = _exec(calls[0])
    assert image == str(site.base)
    assert command == ["uv", "sync", "--frozen", "--no-dev", "--python", "3.12"]
    for pair in (
        ("--containall", ""),
        ("--cleanenv", ""),
        ("--home", f"{work}/home:/home/ctl"),
        ("--bind", f"{work}/ctl:/ctl"),
        ("--bind", f"{work}/build:/build"),
        ("--bind", f"{work}/build/src:/project"),
        ("--bind", f"{work}/tmp:/tmp"),
        ("--pwd", "/project"),
        ("--env", "UV_PYTHON_INSTALL_DIR=/ctl/python"),
        ("--env", "UV_PROJECT_ENVIRONMENT=/ctl/venv"),
        ("--env", "UV_PYTHON_PREFERENCE=only-managed"),
        ("--env", "UV_COMPILE_BYTECODE=1"),
    ):
        assert pair in pairs, pair
    assert ("--pwd", "/build/src") not in pairs
    for option, value in pairs:
        if option in ("--bind", "--home"):
            assert value.startswith(f"{work}/"), (option, value)
    # The install read the tree of the commit, every tracked file of it.
    exported = sorted(
        str(path.relative_to(work / "build/src"))
        for path in (work / "build/src").rglob("*")
        if path.is_file()
    )
    assert exported == sorted(git(site.repo, "ls-files").splitlines())

    # The pack uses the processors of the allocation.
    assert calls[1] == [
        "mksquashfs", f"{work}/ctl", str(squashfs), "-noappend", "-all-root", "-no-xattrs",
        "-processors", PROCESSORS,
    ]  # fmt: skip

    # The read-back mounts the packed file at /ctl as a launcher does. The first two runs
    # have nothing at /project; the third has the tree bound there read-only.
    commands = []
    for call in calls[2:5]:
        pairs, image, command = _exec(call)
        assert image == str(site.base)
        assert ("--bind", f"{squashfs}:/ctl:image-src=/,ro") in pairs
        assert ("--containall", "") in pairs and ("--cleanenv", "") in pairs
        assert ("--home", f"{work}/check/home:/cache/home") in pairs
        assert ("--bind", f"{work}/check/tmp:/tmp") in pairs
        commands.append((pairs, command))
    assert commands[0][1] == ["/ctl/venv/bin/python", "-I", "-m", "protrelay", "--help"]
    assert commands[1][1] == ["/ctl/venv/bin/shk", "--version"]
    assert commands[2][1][:3] == ["/ctl/venv/bin/python", "-I", "-c"]
    for pairs, _ in commands[:2]:
        for _, value in pairs:
            assert not value.endswith((":/project", ":/project:ro")), value
    assert ("--bind", f"{work}/build/src:/project:ro") in commands[2][0]
    assert calls[5:] == [["import", "protrelay"], ["import", "demo_ctl"]]

    # stdout is one JSON line; without receipt_sha256 it is the profile's controller record.
    lines = done.stdout.splitlines()
    assert len(lines) == 1
    result = json.loads(lines[0])
    assert list(result) == ["path", "sha256", "size", "inputs", "receipt_sha256"]
    assert result["path"] == f"controllers/{NAME}/{site.stem}.squashfs"
    assert result["inputs"] == site.inputs
    assert list(result["inputs"]) == sorted(INPUTS)
    stored = site.store / result["path"]
    assert stored.read_bytes() == squashfs.read_bytes()
    assert (sha256(stored), stored.stat().st_size) == (result["sha256"], result["size"])
    receipt = stored.with_name(f"{site.stem}.receipt.json")
    assert sha256(receipt) == result["receipt_sha256"]
    for path in (stored, receipt):
        assert path.stat().st_mode & 0o777 == 0o444
    assert not list(site.store.rglob("*.partial"))
    payload = json.loads(EXAMPLE.read_text())
    payload["controller"] = {key: value for key, value in result.items() if key != "receipt_sha256"}
    deployment = Deployment.parse(payload)
    assert deployment.controller.sha256 == result["sha256"]
    assert deployment.controller_inputs == site.inputs

    record = json.loads(receipt.read_text())
    assert set(record) == RECEIPT_KEYS
    assert record == {
        "schema_version": 1,
        "name": NAME,
        "commit": git(site.repo, "rev-parse", "HEAD"),
        "inputs": site.inputs,
        "inputs_id": inputs_id(site.inputs),
        "python": record["python"],
        "base_image_sha256": sha256(site.base),
        "protrelay": "0.2.0",
        "shk": "0.17.0",
        "package": "1.0",
    }
    assert re.fullmatch(r"\d+\.\d+\.\d+\S*", record["python"])


def test_build_script_refuses_a_work_directory_of_an_earlier_run(tmp_path):
    site = Site(tmp_path)
    (tmp_path / "work" / site.stem).mkdir(parents=True)
    done = site.run(site.script())
    assert done.returncode == 1
    assert f"{tmp_path}/work/{site.stem} exists; use a fresh work directory" in done.stderr
    assert site.calls() == []


def test_build_script_refuses_a_wrong_base_digest(tmp_path):
    site = Site(tmp_path)
    done = site.run(site.script(base_sha256="0" * 64))
    assert done.returncode == 1
    assert "0" * 64 in done.stderr and sha256(site.base) in done.stderr
    assert site.calls() == []
    assert not (tmp_path / "work").exists()


def test_gate_refuses_a_controller_that_names_the_work_directory(tmp_path):
    site = Site(tmp_path)
    done = site.run(site.script(), STUB_PYTHON=f"#!{tmp_path}/work/x/bin/python\n")
    assert done.returncode == 1
    assert f"files under /ctl name {tmp_path}/work: /ctl/venv/bin/python" in done.stderr
    assert [call[0] for call in site.calls()] == ["apptainer"]
    assert done.stdout == ""


@pytest.mark.parametrize("url", ["file:///elsewhere/other", "file:///projectx/other"])
def test_gate_refuses_an_editable_install_outside_the_project(tmp_path, url):
    site = Site(tmp_path)
    editable = json.dumps({NAME: "file:///project", "other": url})
    done = site.run(site.script(), STUB_EDITABLE=editable)
    assert done.returncode == 1
    assert f"the editable install of other points outside /project: {url}" in done.stderr
    assert done.stdout == ""
    assert not site.store.exists()


def test_gate_refuses_a_project_that_is_not_editable(tmp_path):
    site = Site(tmp_path)
    done = site.run(site.script(), STUB_EDITABLE="{}")
    assert done.returncode == 1
    assert f"{NAME} is not installed editable" in done.stderr
    assert done.stdout == ""
    assert not site.store.exists()


def test_read_back_refuses_a_package_imported_from_elsewhere(tmp_path):
    site = Site(tmp_path)
    done = site.run(site.script(), STUB_FILE="/ctl/venv/lib/demo_ctl/__init__.py")
    assert done.returncode == 1
    assert "was imported from /ctl/venv/lib/demo_ctl/__init__.py, not from /project" in done.stderr
    assert done.stdout == ""
    assert not site.store.exists()


def test_an_editable_path_source_below_the_project_is_accepted(tmp_path):
    site = Site(tmp_path)
    editable = json.dumps({NAME: "file:///project", "vend": "file:///project/vendor/vend"})
    done = site.run(site.script(), STUB_EDITABLE=editable)
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize("spelling", ["Demo_Ctl", "demo.ctl"])
def test_gate_compares_distribution_names_after_normalization(tmp_path, spelling):
    site = Site(tmp_path)
    done = site.run(site.script(), STUB_EDITABLE=json.dumps({spelling: "file:///project"}))
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize(
    "step,message",
    [
        ("--help", "python -m protrelay fails from the packed controller"),
        ("--version", "shk --version fails from the packed controller"),
        ("-c", f"the packed controller cannot import protrelay and the {NAME} package"),
    ],
)
def test_read_back_failure_stores_nothing(tmp_path, step, message):
    site = Site(tmp_path)
    done = site.run(site.script(), STUB_FAIL=step)
    assert done.returncode == 1
    assert message in done.stderr
    assert not site.store.exists()
    assert done.stdout == ""


def test_store_keeps_the_same_digest_and_refuses_another(tmp_path):
    site = Site(tmp_path)
    first = site.run(site.script("work-1"))
    assert first.returncode == 0, first.stderr
    # A second build of the same inputs that packs the same bytes keeps the stored files.
    second = site.run(site.script("work-2"))
    assert second.returncode == 0, second.stderr
    assert second.stdout == first.stdout
    stored = site.store / json.loads(first.stdout)["path"]
    # A stored file of the same name with other bytes is refused before anything is copied.
    stored.unlink()
    stored.write_bytes(b"another controller\n")
    receipt = stored.with_name(f"{site.stem}.receipt.json")
    receipt.unlink()
    third = site.run(site.script("work-3"))
    assert third.returncode == 1
    assert f"{stored} exists with sha256 {sha256(stored)}" in third.stderr
    assert not receipt.exists()
    assert third.stdout == ""

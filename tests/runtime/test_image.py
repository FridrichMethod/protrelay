"""Fixture evidence for tool image builds.

The build script runs against a stub Apptainer and a stub `mksquashfs` that record their
argv; the receipt is written from a fake installation with a stand-in python. The base
image check reads the example Dockerfile as text. Nothing here builds an image, starts a
container or touches a GPU.
"""

import hashlib
import json
import os
import re
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import pytest

from protrelay import revisions
from protrelay.cli import main
from protrelay.runtime.image import render_build_script, served, write_receipt

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
DOCKERFILE = EXAMPLES / "containers/base/Dockerfile"
RESOLUTION = EXAMPLES / "resolutions/rfd4/v0.0.3-26-gdb115af/cuda12"
HEX64 = re.compile(r"[0-9a-f]{64}")
REVISION = revisions.lock("rfd4").by_id("v0.0.3-26-gdb115af")
REVISION_IDS = {r.sha: r.id for r in revisions.lock("rfd4").revisions}
# The tool facts that `protrelay container build-script` looks up for the rfd4 resolution.
FACTS = {
    "directory": "rfd4",
    "revision_id": REVISION.id,
    "source_url": REVISION.source_url,
    "source_sha": REVISION.sha,
    "profile": "cuda12",
    "module": "rfd4_proteina",
}
TOOL = "/opt/protrelay/rfd4"
PYTHON = f"{TOOL}/env/prefix/bin/python"
WHEEL_NAME = "protrelay-0.2.0-py3-none-any.whl"

# Records each call as one JSON line and stands in for the effects the script reads back.
APPTAINER_STUB = r"""
import json, os, sys
from pathlib import Path

args = sys.argv[1:]
with open(os.environ["STUB_LOG"], "a") as log:
    log.write(json.dumps(["apptainer", *args]) + "\n")
if args[:2] == ["build", "--sandbox"]:
    sandbox = Path(args[2])
    for name in ("root", "home", "tmp", "opt/protrelay", "build", "etc"):
        (sandbox / name).mkdir(parents=True)
    (sandbox / "root/.bashrc").write_text("# present in the base image\n")
elif args[:2] == ["sif", "new"]:
    Path(args[2]).write_bytes(b"SIF\n")
elif args[:2] == ["sif", "add"]:
    with open(args[-2], "ab") as sif:
        sif.write(Path(args[-1]).read_bytes())
elif args[0] == "exec":
    index = 1
    while args[index].startswith("--"):
        index += 1 if args[index] in ("--writable", "--no-home", "--cleanenv", "--containall") else 2
    image, command = Path(args[index]), args[index + 1:]
    if command == ["env"]:
        sys.stdout.write(os.environ["STUB_ENV"])
    elif command[:2] == ["git", "clone"]:
        source = image / command[-1].lstrip("/")
        source.mkdir(parents=True)
        (source / "README").write_text("source\n")
    elif command[:2] == ["/build/venv/bin/protrelay", "install"]:
        destination = image / command[command.index("--destination") + 1].lstrip("/")
        (destination / "prefix/bin").mkdir(parents=True)
        (destination / "prefix/bin/python").write_text(os.environ.get("STUB_PREFIX", "python\n"))
        if os.environ.get("STUB_STRAY"):
            stray = image / os.environ["STUB_STRAY"]
            stray.parent.mkdir(parents=True, exist_ok=True)
            stray.write_text("stray\n")
    elif command[1:3] == ["container", "receipt"]:
        output = image / command[command.index("--output") + 1].lstrip("/")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps({"label": command[3]}) + "\n")
"""

MKSQUASHFS_STUB = r"""
import json, os, sys
from pathlib import Path

with open(os.environ["STUB_LOG"], "a") as log:
    log.write(json.dumps(["mksquashfs", *sys.argv[1:]]) + "\n")
Path(sys.argv[2]).write_bytes(b"squashfs of " + sys.argv[1].encode() + b"\n")
"""

# Stands in for `nproc`: the number of processors the allocation grants the script.
PROCESSORS = "3"
NPROC_STUB = f"print({PROCESSORS})\n"


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _stub(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!{sys.executable}\n{body}")
    path.chmod(0o755)
    return path


class Build:
    """One rendered build script with its stubs, inputs and recorded calls."""

    def __init__(self, tmp_path: Path, *, prebuild: bool = True, base_sha256: str | None = None):
        self.root = tmp_path
        self.work = tmp_path / "work"
        self.store = tmp_path / "store"
        self.log = tmp_path / "calls.jsonl"
        self.base = tmp_path / "inputs/base.sif"
        self.base.parent.mkdir(parents=True)
        self.base.write_bytes(os.urandom(256))
        self.wheel = tmp_path / "inputs" / WHEEL_NAME
        self.wheel.write_bytes(b"wheel\n")
        self.prebuild = tmp_path / "inputs/prebuild.sh"
        self.prebuild.write_text("echo prebuild\n")
        apptainer = _stub(tmp_path / "stub-bin/apptainer", APPTAINER_STUB)
        mksquashfs = _stub(tmp_path / "stub-bin/mksquashfs", MKSQUASHFS_STUB)
        self.path = tmp_path / "stub-path"
        _stub(self.path / "nproc", NPROC_STUB)
        self.script = tmp_path / "build.sh"
        self.script.write_text(
            render_build_script(
                "rfd4",
                **FACTS,
                resolution=str(RESOLUTION),
                resolution_sha256=sha256(RESOLUTION / "resolution.json"),
                base=str(self.base),
                base_sha256=base_sha256 or sha256(self.base),
                protrelay_wheel=str(self.wheel),
                store=str(self.store),
                work=str(self.work),
                apptainer=str(apptainer),
                mksquashfs=str(mksquashfs),
                prebuild=str(self.prebuild) if prebuild else None,
            )
        )

    def run(self, *, env: str = "PATH=/usr/bin\nLD_LIBRARY_PATH=/.singularity.d/libs\n",
            stray: str | None = None, prefix: str | None = None) -> subprocess.CompletedProcess:
        variables = {**os.environ, "STUB_LOG": str(self.log), "STUB_ENV": env}
        variables["PATH"] = f"{self.path}{os.pathsep}{os.environ.get('PATH', os.defpath)}"
        for name, value in (("STUB_STRAY", stray), ("STUB_PREFIX", prefix)):
            variables.pop(name, None)
            if value is not None:
                variables[name] = value
        return subprocess.run(
            ["bash", str(self.script)], env=variables, capture_output=True, text=True, check=False
        )

    def calls(self) -> list[list[str]]:
        if not self.log.exists():
            return []
        return [json.loads(line) for line in self.log.read_text().splitlines()]


def _exec(call: list[str]) -> tuple[list[str], str, list[str]] | None:
    """Split an `apptainer exec` call into (options, image, command); None for other calls."""
    if call[:2] != ["apptainer", "exec"]:
        return None
    index = 2
    while call[index].startswith("--"):
        index += 1 if call[index] in ("--writable", "--no-home", "--cleanenv", "--containall") else 2
    return call[2:index], call[index], call[index + 1 :]


def _pairs(options: list[str]) -> list[tuple[str, str]]:
    pairs, index = [], 0
    while index < len(options):
        if options[index] in ("--writable", "--no-home", "--cleanenv", "--containall"):
            pairs.append((options[index], ""))
            index += 1
        else:
            pairs.append((options[index], options[index + 1]))
            index += 2
    return pairs


def _instructions(text: str) -> list[tuple[str, str]]:
    """Return (KEYWORD, arguments) per instruction, with continuations joined."""
    joined = re.sub(r"\\\n", " ", text)
    result = []
    for line in joined.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        keyword, _, rest = line.partition(" ")
        result.append((keyword.upper(), rest.strip()))
    return result


def _args(instructions: list[tuple[str, str]]) -> dict[str, str]:
    values = {}
    for keyword, rest in instructions:
        if keyword == "ARG" and "=" in rest:
            name, _, value = rest.partition("=")
            values[name.strip()] = value.strip().strip('"')
    return values


def test_base_dockerfile_sets_no_python_or_conda_environment():
    text = DOCKERFILE.read_text()
    assert text.isascii()
    instructions = _instructions(text)
    args = _args(instructions)
    runs = " ".join(rest for keyword, rest in instructions if keyword == "RUN")

    # The upstream tag is an argument whose default is the Ubuntu 24.04 CUDA image.
    assert args["BASE"] == "nvidia/cuda:12.9.2-devel-ubuntu24.04"
    froms = [rest for keyword, rest in instructions if keyword == "FROM"]
    assert froms in (["${BASE}"], ["$BASE"])
    assert [keyword for keyword, _ in instructions].index("FROM") > 0

    # No ENV names Python or Conda, and none puts a library path under /opt/protrelay.
    for keyword, rest in instructions:
        if keyword == "ENV":
            assert not re.search(r"python|conda|mamba", rest, re.IGNORECASE), rest
            assert "/opt/protrelay" not in rest, rest

    # The build tools and the runtime libraries that wheels bundled in tool
    # environments link against (absent from the upstream CUDA image) come from apt.
    install = re.search(r"apt-get install ([^&;]*)", runs)
    assert install, runs
    packages = set(install.group(1).split())
    for package in (
        "git",
        "ca-certificates",
        "curl",
        "build-essential",
        "cmake",
        "ninja-build",
        "squashfs-tools",
        "libxrender1",
        "libxext6",
        "libx11-6",
        "libexpat1",
        "ocl-icd-libopencl1",
    ):
        assert package in packages, package

    # uv and micromamba are pinned by version and SHA-256, verified at build time,
    # and installed into /usr/local/bin.
    for tool in ("UV", "MICROMAMBA"):
        version = args[f"{tool}_VERSION"]
        assert re.fullmatch(r"\d+\.\d+\.\d+(-\d+)?", version), version
        assert HEX64.fullmatch(args[f"{tool}_SHA256"]), tool
        assert re.search(rf"\$\{{{tool}_SHA256\}}\s+\S+\"?\s*\|\s*sha256sum (-c|--check)", runs), (
            tool
        )
        assert re.search(rf"\$\{{{tool}_VERSION\}}", runs), tool
    assert "/usr/local/bin/micromamba" in runs
    assert re.search(r"-C /usr/local/bin\b", runs) or "/usr/local/bin/uv" in runs
    assert "uv --version" in runs and "micromamba --version" in runs

    # /opt/protrelay and /build exist as empty directories (bind targets of a
    # writable sandbox) that the unprivileged user who expands the image can write:
    # created with an explicit mode that grants the owner rwx and everyone r-x.
    made = re.search(r"install -d -m (0?[0-7]{3,4}) ((?:/\S+\s*)+)", runs)
    assert made, runs
    mode = int(made.group(1), 8)
    assert mode & 0o755 == 0o755, oct(mode)
    assert {"/opt/protrelay", "/build"} <= set(made.group(2).split())
    for keyword, rest in instructions:
        assert not re.search(r"/opt/protrelay/|/build/", rest), (keyword, rest)
        if keyword in ("COPY", "ADD", "VOLUME", "USER"):
            raise AssertionError(f"{keyword} {rest}")
    assert not re.search(r"chmod\b[^&;]*(/opt/protrelay|/build)\b", runs)
    assert not re.search(r"chown\b", runs)


@pytest.mark.parametrize(
    "arch,capability,expected",
    [
        (["sm_70", "sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"], "7.0", True),
        (["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"], "7.0", False),
        (["sm_75", "sm_80"], "7.5", True),
        (["sm_80"], "8.9", True),
        (["sm_80"], "9.0", False),
        (["sm_100"], "9.0", False),
        ([], "8.0", False),
        (["sm_90a"], "9.0", True),
        (["sm_80a"], "8.6", False),
        (["compute_80"], "8.0", False),
    ],
)
def test_served(arch, capability, expected):
    assert served(arch, capability) is expected


# The steps of the build, each a predicate over one recorded call, in the order they run.
def _steps(build: Build) -> list[tuple[str, object]]:
    sandbox, sif = str(build.work / "sandbox"), str(build.work / "rfd4.sif")

    def in_sandbox(prefix):
        def match(call):
            split = _exec(call)
            return split is not None and split[1] == sandbox and split[2][: len(prefix)] == prefix

        return match

    return [
        ("build", lambda c: c == ["apptainer", "build", "--sandbox", sandbox, str(build.base)]),
        # One Python minor version: a range would take the newest interpreter uv offers.
        ("venv", lambda c: (s := _exec(c)) is not None and s[1] == sandbox
         and s[2] == ["uv", "venv", "/build/venv", "--python", "3.12"]),
        ("wheel", in_sandbox(["uv", "pip", "install", "--python", "/build/venv/bin/python",
                              f"/build/{WHEEL_NAME}"])),
        ("clone", in_sandbox(["git", "clone", "--", REVISION.source_url, f"{TOOL}/src"])),
        ("checkout", lambda c: in_sandbox(["git", "-C", f"{TOOL}/src"])(c)
         and c[-2:] == ["--detach", REVISION.sha]),
        ("safe", in_sandbox(["git", "config", "--system", "--add", "safe.directory",
                             f"{TOOL}/src"])),
        ("install", in_sandbox(["/build/venv/bin/protrelay", "install", "rfd4",
                                "--resolution", "/build/resolution", "--resolution-sha256",
                                sha256(RESOLUTION / "resolution.json"), "--source",
                                f"{TOOL}/src", "--destination", f"{TOOL}/env", "--conda",
                                "micromamba", "--apply"])),
        ("prebuild", lambda c: in_sandbox(["bash", "-c"])(c)
         and c[-2:] == [f"{TOOL}/env/prefix/bin", "/build/prebuild.sh"]),
        ("env", in_sandbox(["env"])),
        ("status", in_sandbox(["git", "-C", f"{TOOL}/src", "status", "--porcelain",
                               "--untracked-files=no"])),
        ("import", in_sandbox([PYTHON, "-I", "-c", "import rfd4_proteina"])),
        ("receipt", in_sandbox(["/build/venv/bin/protrelay", "container", "receipt", "rfd4",
                                "--root", TOOL, "--base-sha256", sha256(build.base),
                                "--resolution-location", str(RESOLUTION), "--output",
                                f"{TOOL}/receipt.json"])),
        ("mksquashfs", lambda c: c[0] == "mksquashfs"),
        ("sif new", lambda c: c[:3] == ["apptainer", "sif", "new"]),
        ("sif add", lambda c: c[:3] == ["apptainer", "sif", "add"]),
        ("readback", lambda c: (s := _exec(c)) is not None and s[1] == sif
         and s[2] == [PYTHON, "-c", "import sys"]),
    ]


def test_build_script_runs_the_steps_in_order(tmp_path):
    build = Build(tmp_path)
    done = build.run()
    assert done.returncode == 0, done.stderr
    calls = build.calls()
    steps = _steps(build)
    # Every call is exactly one step, and the steps occur once each, in order.
    matched = []
    for call in calls:
        names = [name for name, match in steps if match(call)]
        assert len(names) == 1, (call, names)
        matched.append(names[0])
    assert matched == [name for name, _ in steps]

    # The writing steps change the sandbox; the gates and the read-back read it.
    writable = {name for name, call in zip(matched, calls, strict=True)
                if (s := _exec(call)) and "--writable" in s[0]}
    assert writable == {"clone", "checkout", "safe", "install", "prebuild", "receipt"}

    # The resolution and the wheel reach the build through /build, copied from the host.
    for name in ("resolution.json", "requirements.txt", "conda-explicit.txt"):
        assert sha256(build.work / "build/resolution" / name) == sha256(RESOLUTION / name)
    assert (build.work / f"build/{WHEEL_NAME}").read_bytes() == b"wheel\n"
    assert (build.work / "build/prebuild.sh").read_text() == "echo prebuild\n"

    # stdout is one JSON line naming the stored image, relative to the store.
    lines = done.stdout.splitlines()
    assert len(lines) == 1
    result = json.loads(lines[0])
    assert set(result) == {"path", "sha256", "size", "receipt_sha256"}
    image = build.store / result["path"]
    assert result["path"] == (
        f"images/rfd4/rfd4-{REVISION.id}-cuda12-{result['sha256'][:12]}.sif"
    )
    assert sha256(image) == result["sha256"]
    assert image.stat().st_size == result["size"]
    assert image.read_bytes() == (build.work / "rfd4.sif").read_bytes()
    receipt = image.with_name(image.name.removesuffix(".sif") + ".receipt.json")
    assert sha256(receipt) == result["receipt_sha256"]
    assert json.loads(receipt.read_text()) == {"label": "rfd4"}
    assert not list(build.store.rglob("*.partial"))


def test_build_steps_run_isolated_under_work(tmp_path):
    build = Build(tmp_path)
    done = build.run()
    assert done.returncode == 0, done.stderr
    isolated = {"venv", "wheel", "clone", "checkout", "safe", "install", "prebuild", "receipt"}
    steps = _steps(build)
    seen = set()
    for call in build.calls():
        name = next(name for name, match in steps if match(call))
        if name not in isolated:
            continue
        seen.add(name)
        options, _, _ = _exec(call)
        pairs = _pairs(options)
        assert ("--no-home", "") in pairs and ("--cleanenv", "") in pairs, (name, options)
        assert ("--bind", f"{build.work}/build:/build") in pairs, (name, options)
        assert ("--pwd", "/build") in pairs, (name, options)
        # Apptainer refuses HOME through --env; --home sets it, and --no-home mounts nothing.
        assert ("--home", "/build/home") in pairs, (name, options)
        variables = dict(value.split("=", 1) for option, value in pairs if option == "--env")
        for variable in ("XDG_CACHE_HOME", "UV_CACHE_DIR", "MAMBA_ROOT_PREFIX", "TMPDIR"):
            assert variables[variable].startswith("/build/"), (name, variable)
        for directory in ("/build/home", *variables.values()):
            relative = directory.removeprefix("/build/")
            assert (build.work / "build" / relative).is_dir(), directory
    assert seen == isolated


@pytest.mark.parametrize("leftover", ["sandbox", "build", "gate"])
def test_build_script_refuses_a_work_directory_of_an_earlier_run(tmp_path, leftover):
    build = Build(tmp_path)
    (build.work / leftover).mkdir(parents=True)
    done = build.run()
    assert done.returncode == 1
    assert f"{build.work}/{leftover} exists; use a fresh work directory" in done.stderr
    assert build.calls() == []


def test_read_only_gates_run_contained_with_a_home_under_work(tmp_path):
    # As the launcher runs a tool: no host directory is mounted, and a tool that writes a
    # cache under its home while it is imported writes it under WORK/gate.
    build = Build(tmp_path)
    done = build.run()
    assert done.returncode == 0, done.stderr
    gates = {"env", "status", "import"}
    steps = _steps(build)
    seen = set()
    for call in build.calls():
        name = next(name for name, match in steps if match(call))
        if name not in gates:
            continue
        seen.add(name)
        pairs = _pairs(_exec(call)[0])
        assert ("--containall", "") in pairs and ("--cleanenv", "") in pairs, (name, pairs)
        assert ("--home", f"{build.work}/gate/home:/cache/home") in pairs, (name, pairs)
        assert ("--env", "XDG_CACHE_HOME=/cache/home/.cache") in pairs, (name, pairs)
        assert ("--writable", "") not in pairs and ("--no-home", "") not in pairs, (name, pairs)
        assert not any(option == "--bind" for option, _ in pairs), (name, pairs)
    assert seen == gates
    assert (build.work / "gate/home").is_dir()


@pytest.mark.parametrize("stray", ["root/.cache/uv/stray.txt", "home/someone/.condarc", "tmp/x"])
def test_gate_refuses_a_stray_file_outside_build(tmp_path, stray):
    build = Build(tmp_path)
    done = build.run(stray=stray)
    assert done.returncode != 0
    assert f"/{stray}" in done.stderr
    # The pre-existing /root/.bashrc of the base image is not reported.
    assert ".bashrc" not in done.stderr
    assert not [call for call in build.calls() if call[0] == "mksquashfs"]
    assert done.stdout == ""


def test_gate_refuses_an_installation_that_names_the_work_directory(tmp_path):
    build = Build(tmp_path)
    done = build.run(prefix=f"#!{build.work}/build/venv/bin/python\n")
    assert done.returncode != 0
    assert f"{TOOL}/env/prefix/bin/python" in done.stderr and str(build.work) in done.stderr
    assert not [call for call in build.calls() if call[0] == "mksquashfs"]


def test_pack_wraps_a_squashfs_and_never_builds_a_sif(tmp_path):
    build = Build(tmp_path, prebuild=False)
    done = build.run()
    assert done.returncode == 0, done.stderr
    calls = build.calls()
    squashfs = str(build.work / "rfd4.squashfs")
    sif = str(build.work / "rfd4.sif")
    # mksquashfs packs with the processors of the allocation, as `nproc` prints them.
    assert [
        "mksquashfs", str(build.work / "sandbox"), squashfs, "-noappend", "-all-root",
        "-processors", PROCESSORS,
    ] in calls
    assert ["apptainer", "sif", "new", sif] in calls
    assert [
        "apptainer", "sif", "add", "--datatype", "4", "--partfs", "1", "--parttype", "2",
        "--partarch", "2", "--groupid", "1", sif, squashfs,
    ] in calls
    builds = [call for call in calls if call[1] == "build"]
    assert builds and all("--sandbox" in call for call in builds)
    assert not os.path.exists(squashfs)
    # Without a prebuild file no prebuild step runs.
    assert not [call for call in calls if (s := _exec(call)) and s[2][:2] == ["bash", "-c"]]


def test_build_script_refuses_a_wrong_base_digest(tmp_path):
    build = Build(tmp_path, base_sha256="0" * 64)
    done = build.run()
    assert done.returncode != 0
    assert "0" * 64 in done.stderr and sha256(build.base) in done.stderr
    assert build.calls() == []
    assert not (build.work / "sandbox").exists()


def _render(**changes) -> str:
    arguments = {
        **FACTS,
        "resolution": str(RESOLUTION),
        "resolution_sha256": sha256(RESOLUTION / "resolution.json"),
        "base": "/inputs/base.sif",
        "base_sha256": "1" * 64,
        "protrelay_wheel": f"/inputs/{WHEEL_NAME}",
        "store": "/store",
        "work": "/work",
        **changes,
    }
    return render_build_script("rfd4", **arguments)


@pytest.mark.parametrize("name", ["resolution_sha256", "base_sha256"])
def test_build_script_refuses_a_malformed_digest(name):
    assert _render().startswith("#!/bin/bash\nset -euo pipefail\nPR_LABEL=rfd4\n")
    for value in ("1" * 63, "A" * 64, None):
        with pytest.raises(ValueError, match=f"{name} must be 64 lowercase hex digits"):
            _render(**{name: value})


@pytest.mark.parametrize("name", ["base", "protrelay_wheel", "store", "work", "prebuild"])
def test_build_script_refuses_a_path_that_is_not_an_absolute_string(name):
    for value in ("inputs/relative.whl", "/inputs/../relative.whl"):
        with pytest.raises(ValueError, match=f"{name} must be an absolute POSIX path"):
            _render(**{name: value})
    with pytest.raises(ValueError, match=f"{name} must be a string"):
        _render(**{name: Path("/inputs") / WHEEL_NAME})


@pytest.mark.parametrize("variable", ["PYTHONPATH", "PYTHONHOME", "CONDA_PREFIX"])
def test_gate_refuses_a_python_variable_in_the_image_environment(tmp_path, variable):
    build = Build(tmp_path)
    done = build.run(env=f"PATH=/usr/bin\n{variable}=/x\n")
    assert done.returncode != 0
    assert variable in done.stderr
    assert not [call for call in build.calls() if call[0] == "mksquashfs"]


def test_gate_accepts_the_base_library_path(tmp_path):
    build = Build(tmp_path)
    done = build.run(env="PATH=/usr/bin\nLD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64\n")
    assert done.returncode == 0, done.stderr
    # The value inside a CUDA base image, with the entry Apptainer appends.
    appended = Build(tmp_path / "appended")
    done = appended.run(env=(
        "PATH=/usr/bin\nLD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64"
        ":/usr/local/cuda/lib64:/.singularity.d/libs\n"
    ))
    assert done.returncode == 0, done.stderr
    refused = Build(tmp_path / "refused")
    done = refused.run(env="LD_LIBRARY_PATH=/usr/local/nvidia/lib:/opt/protrelay/x/lib\n")
    assert done.returncode != 0
    assert "LD_LIBRARY_PATH" in done.stderr and "/opt/protrelay/x/lib" in done.stderr
    assert not [call for call in refused.calls() if call[0] == "mksquashfs"]


def _installation(root: Path, packages: dict[str, str], arch: str = "sm_70 sm_80 sm_90") -> str:
    """Write the three install files of a fake installation; return its resolution digest."""
    env = root / "env"
    (env / "prefix/bin").mkdir(parents=True)
    digest = sha256(RESOLUTION / "resolution.json")
    (env / "installation.json").write_text(json.dumps(
        {"source": f"{root}/src", "resolution": digest, "profile": "cuda12"}
    ))
    (env / "binding.json").write_text(json.dumps({
        "kind": "conda",
        "entrypoint": "python",
        "prefix": str(env / "prefix"),
        "source": {
            "checkout": f"{root}/src",
            "revision": REVISION.sha,
            "resolution": {"profile": "cuda12", "sha256": digest},
        },
    }))
    (env / "installed.json").write_text(json.dumps({
        "python": "3.12.7 | packaged by conda-forge | (main, Oct  4 2024) [GCC 13.3.0]",
        "packages": [{"name": name, "version": value, "direct_url": None}
                     for name, value in packages.items()],
    }))
    # The stand-in python prints the architecture list only for the exact torch query.
    python = env / "prefix/bin/python"
    python.write_text(
        "#!/bin/bash\n"
        '[[ $* == "-I -c import torch; print(torch._C._cuda_getArchFlags())" ]] || exit 3\n'
        f"echo '{arch}'\n"
    )
    python.chmod(0o755)
    return digest


def _write(root: Path, output: Path, **changes) -> dict:
    """Write the rfd4 receipt of the installation under `root` with stand-in inputs."""
    arguments = {
        "revision_ids": REVISION_IDS,
        "base_sha256": "b" * 64,
        "resolution_location": "x",
        "output": output,
        **changes,
    }
    return write_receipt("rfd4", root, **arguments)


def test_receipt_records_resolution_revision_and_architectures(tmp_path, capsys):
    root = tmp_path / "opt/protrelay/rfd4"
    digest = _installation(root, {"torch": "2.11.0+cu128", "PyYAML": "6.0.2", "numpy": "2.1.0"})
    base = "a" * 64
    location = "https://example.org/resolutions/rfd4/cuda12/resolution.json"
    output = tmp_path / "receipt.json"
    record = _write(root, output, base_sha256=base, resolution_location=location)
    assert record == {
        "schema_version": 1,
        "label": "rfd4",
        "directory": "rfd4",
        "revision": {"id": REVISION.id, "sha": REVISION.sha},
        "resolution": {"profile": "cuda12", "sha256": digest, "location": location},
        "base_image_sha256": base,
        "python": "3.12.7",
        "accelerator": {"framework": "torch", "version": "2.11.0+cu128",
                        "arch_list": ["sm_70", "sm_80", "sm_90"]},
        "protrelay": {"version": version("protrelay")},
        "packages": {"torch": "2.11.0+cu128", "pyyaml": "6.0.2", "numpy": "2.1.0"},
    }
    assert output.read_text() == json.dumps(record, indent=2) + "\n"

    # The command writes the same receipt and prints it.
    cli_output = tmp_path / "cli/receipt.json"
    assert main(["container", "receipt", "rfd4", "--root", str(root), "--base-sha256", base,
                 "--resolution-location", location, "--output", str(cli_output)]) in (None, 0)
    assert json.loads(capsys.readouterr().out) == record
    assert json.loads(cli_output.read_text()) == record


def test_receipt_records_jax_or_no_accelerator(tmp_path):
    jax_root = tmp_path / "jax"
    _installation(jax_root, {"jax": "0.6.2", "numpy": "2.1.0"})
    record = _write(jax_root, tmp_path / "jax.json")
    assert record["accelerator"] == {"framework": "jax", "version": "0.6.2"}
    plain = tmp_path / "plain"
    _installation(plain, {"numpy": "2.1.0"})
    record = _write(plain, tmp_path / "plain.json")
    assert record["accelerator"] is None


def test_receipt_refuses_an_installation_of_another_resolution(tmp_path):
    root = tmp_path / "rfd4"
    _installation(root, {"numpy": "2.1.0"})
    marker = root / "env/installation.json"
    marker.write_text(json.dumps({**json.loads(marker.read_text()), "resolution": "c" * 64}))
    with pytest.raises(ValueError, match="resolution"):
        _write(root, tmp_path / "r.json")
    assert not (tmp_path / "r.json").exists()


def test_receipt_directory_is_the_last_component_of_the_root(tmp_path):
    root = tmp_path / "opt/protrelay/absolute-stability"
    _installation(root, {"numpy": "2.1.0"})
    assert _write(root, tmp_path / "r.json")["directory"] == "absolute-stability"


def test_receipt_refuses_a_bad_base_digest_revision_or_architecture(tmp_path):
    root = tmp_path / "rfd4"
    _installation(root, {"torch": "2.11.0"}, arch="sm_80 nonsense")
    output = tmp_path / "r.json"
    for digest in ("B" * 64, "b" * 63, None):
        with pytest.raises(ValueError, match="base_sha256 must be 64 lowercase hex digits"):
            _write(root, output, base_sha256=digest)
    other = {sha: rid for sha, rid in REVISION_IDS.items() if sha != REVISION.sha}
    with pytest.raises(ValueError, match=f"rfd4 source revision '{REVISION.sha}' is not"):
        _write(root, output, revision_ids=other)
    with pytest.raises(ValueError, match="architecture list names 'nonsense'"):
        _write(root, output)
    assert not output.exists()


def test_receipt_command_refuses_a_label_that_registers_no_revision(tmp_path, capsys):
    root = tmp_path / "opt/protrelay/colabfold"
    _installation(root, {"numpy": "2.1.0"})
    output = tmp_path / "receipt.json"
    argv = [
        "container", "receipt", "colabfold", "--root", str(root), "--base-sha256", "b" * 64,
        "--resolution-location", "x", "--output", str(output),
    ]  # fmt: skip
    with pytest.raises(SystemExit) as stopped:
        main(argv)
    assert stopped.value.code == 2
    assert f"colabfold source revision '{REVISION.sha}' is not registered" in (
        capsys.readouterr().err
    )
    assert not output.exists()


def test_build_script_command_writes_an_executable_script(tmp_path, capsys):
    base = tmp_path / "base.sif"
    base.write_bytes(b"base")
    wheel = tmp_path / WHEEL_NAME
    wheel.write_bytes(b"wheel")
    output = tmp_path / "out/build.sh"
    argv = [
        "container", "build-script", "rfd4", "--resolution", str(RESOLUTION),
        "--resolution-sha256", sha256(RESOLUTION / "resolution.json"), "--base", str(base),
        "--base-sha256", sha256(base), "--protrelay-wheel", str(wheel),
        "--store", str(tmp_path / "store"), "--work", str(tmp_path / "work"),
        "--output", str(output),
    ]
    assert main(argv) in (None, 0)
    assert json.loads(capsys.readouterr().out) == {"label": "rfd4", "script": str(output)}
    assert output.stat().st_mode & 0o777 == 0o755
    text = output.read_text()
    assert text.startswith("#!/bin/bash\nset -euo pipefail\n")
    assert "PR_MKSQUASHFS=mksquashfs" in text and "PR_APPTAINER=apptainer" in text
    # A resolution digest that does not match is refused before anything is written.
    bad = [*argv[:6], "0" * 64, *argv[7:-1], str(tmp_path / "bad.sh")]
    with pytest.raises(SystemExit) as stopped:
        main(bad)
    assert stopped.value.code == 2
    assert "sha256" in capsys.readouterr().err
    assert not (tmp_path / "bad.sh").exists()


def _command(label: str, resolution: Path, output: Path, *extra: str) -> list[str]:
    return [
        "container", "build-script", label, "--resolution", str(resolution),
        "--resolution-sha256", sha256(resolution / "resolution.json"),
        "--base", "/inputs/base.sif", "--base-sha256", "1" * 64,
        "--protrelay-wheel", f"/inputs/{WHEEL_NAME}", "--store", "/store", "--work", "/work",
        "--output", str(output), *extra,
    ]  # fmt: skip


@pytest.mark.parametrize(
    "label,resolution,directory,module",
    [
        ("esmfold2-fast", "esmfold2-fast/v3.5.0/cuda12", "esmfold2", "esm"),
        ("esmfold2-full", "esmfold2-full/v3.5.0/cuda12", "esmfold2", "esm"),
        ("esm3dg", "esm3dg/gace72f0/cuda12", "absolute-stability", "model_utils"),
        ("saprotdg", "saprotdg/gace72f0/cuda12", "absolute-stability", "model_utils"),
        # A backend without an importable module renders an empty, quoted value.
        ("ligandmpnn", "ligandmpnn/g26ec57a/cuda12", "ligandmpnn", "''"),
    ],
)
def test_build_script_command_states_the_tool_facts(tmp_path, label, resolution, directory, module):
    # The labels of one family share the directory of their adapter package.
    folder = EXAMPLES / "resolutions" / resolution
    record = json.loads((folder / "resolution.json").read_text())
    revision = revisions.lock(label).select(record["source_sha"])
    output = tmp_path / "build.sh"
    main(_command(label, folder, output, "--prebuild", "/inputs/prebuild.sh"))
    text = output.read_text()
    for line in (
        f"PR_LABEL={label}",
        f"PR_DIR={directory}",
        f"PR_REVISION_ID={revision.id}",
        f"PR_SOURCE_URL={revision.source_url}",
        f"PR_SOURCE_SHA={revision.sha}",
        f"PR_PROFILE={record['profile']}",
        f"PR_MODULE={module}",
    ):
        assert f"\n{line}\n" in text, line


def test_build_script_command_refuses_a_label_without_a_resolution_build(tmp_path, capsys):
    output = tmp_path / "build.sh"
    with pytest.raises(SystemExit) as stopped:
        main(_command("colabfold", RESOLUTION, output))
    assert stopped.value.code == 2
    assert "No resolution build is registered for 'colabfold'" in capsys.readouterr().err
    assert not output.exists()


def test_build_script_requires_the_prebuild_file_its_resolution_declares(tmp_path, capsys):
    # The OpenDDE cuda12 wheels hold no CUDA 12 core or sm80 member; the cuda12.9 ones need none.
    family = EXAMPLES / "resolutions/opendde/v2.0.0-2-gc6e3cdb"

    def argv(profile: str, *extra: str) -> list[str]:
        return [
            "container", "build-script", "opendde", "--resolution", str(family / profile),
            "--resolution-sha256", sha256(family / profile / "resolution.json"),
            "--base", "/inputs/base.sif", "--base-sha256", "1" * 64,
            "--protrelay-wheel", f"/inputs/{WHEEL_NAME}", "--store", "/store", "--work", "/work",
            "--output", str(tmp_path / f"{profile}.sh"), *extra,
        ]

    with pytest.raises(SystemExit) as stopped:
        main(argv("cuda12"))
    assert stopped.value.code == 2
    error = capsys.readouterr().err
    assert "opendde resolution 'cuda12' records policy.requires_prebuild" in error
    assert "--prebuild" in error
    assert not (tmp_path / "cuda12.sh").exists()
    main(argv("cuda12", "--prebuild", "/inputs/prebuild.sh"))
    assert "PR_PREBUILD=/inputs/prebuild.sh\n" in (tmp_path / "cuda12.sh").read_text()
    main(argv("cuda12.9"))
    assert "PR_PREBUILD=''\n" in (tmp_path / "cuda12.9.sh").read_text()

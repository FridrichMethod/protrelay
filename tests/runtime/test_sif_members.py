"""Each member's working and output paths are checked in the container view before launch.

A fake container wrapper stands in for Apptainer: it records every call and runs the command
with the bind mounts applied as path translations. Only the last test needs a real runtime.
"""

import json
import os
import shutil
import sys
from pathlib import Path

import pytest

from protrelay.contracts import NativeInvocation, file_digest
from protrelay.runtime import Binding, Mount, launch, run_resident
from protrelay.runtime.container import check_writable

FAKE = """\
import json, os, sys
args = sys.argv[1:]
with open({log!r}, "a") as stream:
    stream.write(json.dumps(args) + "\\n")
binds, i = [], 1
while args[i].startswith("--"):
    if args[i] == "--bind":
        binds.append(args[i + 1].split(":"))
    i += 2 if args[i] in ("--bind", "--env", "--pwd") else 1
command = args[i + 1:]
def host(path):
    for source, guest, _ in sorted(binds, key=lambda b: -len(b[1])):
        if path == guest or path.startswith(guest + "/"):
            return source + path[len(guest):]
    return path
os.execv(command[0], [host(c) if c.startswith("/") else c for c in command])
"""


@pytest.fixture
def container(tmp_path):
    log = tmp_path / "calls.log"
    fake = tmp_path / "apptainer"
    fake.write_text(f"#!{sys.executable}\n" + FAKE.format(log=str(log)))
    fake.chmod(0o755)
    image = tmp_path / "fixture.sif"
    image.write_bytes(b"stand-in")
    work = tmp_path / "work"
    (work / "cache").mkdir(parents=True)
    (tmp_path / "frozen").mkdir()

    def binding(*mounts):
        return Binding(
            kind="sif",
            entrypoint=sys.executable,
            image=str(image),
            image_sha256=file_digest(image),
            apptainer=str(fake),
            mounts=tuple(mounts),
        )

    def calls():
        return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []

    return type("Container", (), {"work": work, "frozen": tmp_path / "frozen", "binding": staticmethod(binding), "calls": staticmethod(calls)})


def member(cwd, output, code="print('ran')"):
    return NativeInvocation("t", ("-c", code), str(cwd), {"result": str(output)})


def nested_readonly(container):
    """A writable working tree with a read-only cache mounted below it."""
    return container.binding(
        Mount(str(container.work), str(container.work), True),
        Mount(str(container.work / "cache"), str(container.work / "cache")),
    )


def test_nested_read_only_mount_is_found_below_a_writable_working_path(container):
    binding = nested_readonly(container)
    check_writable(binding, member(container.work, container.work / "out.json"))
    with pytest.raises(ValueError, match=r"'result' needs a writable mount.*cache is mounted read-only"):
        check_writable(binding, member(container.work, container.work / "cache" / "out.json"))


def test_a_writable_mount_below_a_read_only_one_is_accepted(container):
    inner = container.frozen / "out"
    inner.mkdir()
    binding = container.binding(
        Mount(str(container.frozen), str(container.frozen)),
        Mount(str(inner), str(inner), True),
    )
    cwd = container.work
    check_writable(binding, member(cwd, inner / "out.json"))
    with pytest.raises(ValueError, match="needs a writable mount"):
        check_writable(binding, member(cwd, container.frozen / "out.json"))


def test_relative_outputs_resolve_below_the_working_path(container):
    binding = nested_readonly(container)
    check_writable(binding, member(container.work, "out.json"))
    with pytest.raises(ValueError, match="mounted read-only"):
        check_writable(binding, member(container.work, "cache/out.json"))


def test_a_working_path_in_a_read_only_mount_is_found(container):
    binding = container.binding(Mount(str(container.frozen), str(container.frozen)))
    with pytest.raises(ValueError, match="Working path is read-only"):
        check_writable(binding, member(container.frozen, container.frozen / "out"))


def test_other_kinds_are_not_checked(container):
    binding = Binding(kind="executable", entrypoint=sys.executable)
    check_writable(binding, member(container.work, "/nowhere/out.json"))


def test_single_launch_keeps_its_refusal(container):
    binding = nested_readonly(container)
    with pytest.raises(ValueError, match="mounted read-only"):
        launch(binding, member(container.work, container.work / "cache" / "out.json"), timeout=20)
    assert container.calls() == []


def test_a_refused_member_does_not_stop_the_others(container):
    binding = nested_readonly(container)
    good = member(container.work, container.work / "a.json")
    bad = member(container.work, container.work / "cache" / "b.json")
    last = member(container.work, container.work / "c.json")
    seen = []
    runs = run_resident(binding, [good, bad, last], timeout=30, on_result=lambda i, r: seen.append(i))
    assert [r.returncode for r in runs] == [0, 1, 0]
    assert runs[0].stdout.strip() == runs[2].stdout.strip() == "ran"
    assert "needs a writable mount" in runs[1].stderr and "mounted read-only" in runs[1].stderr
    assert runs[1].provenance["launched"] is False
    assert runs[1].provenance["refusal"] == "container_write_check"
    assert sorted(seen) == [0, 1, 2]
    # Only the two writable members reached the container.
    assert len(container.calls()) == 2


def test_a_refused_resident_member_leaves_its_group_running(container, tmp_path):
    module = tmp_path / "model.py"
    module.write_text(
        "class Adapter:\n"
        "    def __init__(self, request): pass\n"
        "    def predict(self, request): return {'seed': request['seed']}\n"
    )
    binding = nested_readonly(container)

    def resident(seed, output):
        directory = container.work / f"member-{seed}"
        directory.mkdir()
        request = {"seed": seed, "settings": {}, "out": str(output)}
        settings = {
            "resident": {
                "module": str(module),
                "engine": "cpu",
                "compatibility": {"model": "m"},
                "request": request,
            }
        }
        return NativeInvocation("t", (), str(directory), {"result": str(output)}, settings)

    members = [
        resident(1, container.work / "member-1" / "out.json"),
        resident(2, container.work / "cache" / "out.json"),
        resident(3, container.work / "member-3" / "out.json"),
    ]
    runs = run_resident(binding, members, timeout=30)
    assert [r.returncode for r in runs] == [0, 1, 0]
    assert [runs[i].provenance["resident"]["metrics"] for i in (0, 2)] == [{"seed": 1}, {"seed": 3}]
    # The two admitted members share one container session and one model load.
    assert runs[2].provenance["resident"]["model_initialized"] is False
    assert len(container.calls()) == 1
    assert "mounted read-only" in runs[1].stderr


@pytest.mark.skipif(
    not shutil.which("apptainer") or not os.environ.get("PROTRELAY_TEST_SIF"),
    reason="requires apptainer and a local Python SIF in PROTRELAY_TEST_SIF",
)
def test_real_container_refuses_the_write_the_check_predicts(tmp_path):
    image = Path(os.environ["PROTRELAY_TEST_SIF"]).resolve(strict=True)
    work, cache = tmp_path / "work", tmp_path / "work" / "cache"
    cache.mkdir(parents=True)
    binding = Binding(
        kind="sif",
        entrypoint=os.environ.get("PROTRELAY_TEST_SIF_PYTHON", "python3"),
        image=str(image),
        image_sha256=file_digest(image),
        mounts=(Mount(str(work), str(work), True), Mount(str(cache), str(cache))),
    )
    script = work / "write.py"
    script.write_text("from pathlib import Path\nPath('cache/out').write_text('x')\n")
    undeclared = NativeInvocation("python", (str(script),), str(work))
    assert launch(binding, undeclared, timeout=40).returncode != 0
    declared = NativeInvocation("python", (str(script),), str(work), {"out": str(cache / "out")})
    with pytest.raises(ValueError, match="mounted read-only"):
        launch(binding, declared, timeout=40)

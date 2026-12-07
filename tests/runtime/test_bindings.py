import json
import os
import shutil
import signal
import subprocess
import sys
import time
import venv
from pathlib import Path

import pytest

from protrelay.contracts import NativeInvocation, file_digest
from protrelay.runtime import Binding, command, launch, run_resident


def test_executable_and_timeout(tmp_path):
    inv = NativeInvocation("cpu", ("-c", "print('ready')"), str(tmp_path))
    binding = {
        "kind": "executable",
        "entrypoint": sys.executable,
        "version_argv": ["--version"],
    }
    run = launch(binding, inv, timeout=10)
    assert run.stdout.strip() == "ready"
    assert run.provenance["version_output"].startswith("Python")
    assert run.returncode == 0
    with pytest.raises(subprocess.TimeoutExpired):
        launch(
            binding,
            NativeInvocation("cpu", ("-c", "import time;time.sleep(2)"), str(tmp_path)),
            timeout=0.1,
        )


def test_worker_death_releases_native_process_group(tmp_path):
    # Both model and spawned helper would write after the worker dies.
    helper = "from pathlib import Path;import time;time.sleep(2);Path('orphan').touch()"
    vendor = tmp_path / "vendor.py"
    vendor.write_text(
        "from pathlib import Path\nimport subprocess,sys,time\n"
        f"child=subprocess.Popen([sys.executable, '-c', {helper!r}])\n"
        "Path('ready').write_text(str(child.pid))\ntime.sleep(30)\n"
    )
    worker = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "from protrelay.runtime import launch;from protrelay.contracts import NativeInvocation;"
                "import sys,os;launch({'kind':'executable','entrypoint':sys.executable},"
                "NativeInvocation('cpu', ('vendor.py',), os.getcwd()),timeout=60)"
            ),
        ],
        cwd=tmp_path,
    )
    deadline = time.monotonic() + 10
    try:
        while not (tmp_path / "ready").exists() and time.monotonic() < deadline:
            if worker.poll() is not None:
                pytest.fail("Worker exited during model initialization")
            time.sleep(0.02)
        assert (tmp_path / "ready").is_file()
        os.kill(worker.pid, signal.SIGKILL)
        worker.wait(timeout=5)
        time.sleep(2.2)
        assert not (tmp_path / "orphan").exists()
    finally:
        if worker.poll() is None:
            worker.kill()
            worker.wait()


def test_timeout_preserves_native_combined_log(tmp_path):
    log = tmp_path / "native.log"
    binding = {"kind": "executable", "entrypoint": sys.executable}
    inv = NativeInvocation(
        "native",
        ("-u", "-c", "import time;print('started');time.sleep(4)"),
        str(tmp_path),
        settings={"log_path": str(log)},
    )
    with pytest.raises(subprocess.TimeoutExpired):
        launch(binding, inv, timeout=0.5)
    assert log.read_text() == "started\n"
    with pytest.raises(FileExistsError):
        launch(binding, inv, timeout=0.5)


def test_asset_records_bind_bytes(tmp_path):
    weight = tmp_path / "checkpoint"
    weight.write_bytes(b"abc")
    record = {"path": str(weight), "sha256": file_digest(weight), "size": 3}
    binding = {
        "kind": "executable",
        "entrypoint": sys.executable,
        "assets": {"model": record},
    }
    inv = NativeInvocation("standin", ("-c", "pass"), str(tmp_path))
    run = launch(binding, inv, timeout=5)
    assert run.provenance["asset_digests"]["model"] == file_digest(weight)
    assert run.provenance["assets"] == {"model": record}
    weight.write_bytes(b"xyz")
    with pytest.raises(ValueError, match="Changed native asset: model"):
        launch(binding, inv, timeout=5)
    weight.write_bytes(b"abcd")
    with pytest.raises(ValueError, match="Changed native asset size: model"):
        launch(binding, inv, timeout=5)
    weight.unlink()
    with pytest.raises(FileNotFoundError):
        launch(binding, inv, timeout=5)


def test_conda_prefix_hook_and_argv(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/unrelated/vendor")
    prefix = tmp_path / "prefix with spaces"
    (prefix / "bin").mkdir(parents=True)
    (prefix / "bin/python").symlink_to(sys.executable)
    hook = tmp_path / "activation.sh"
    hook.write_text('export HOOK="$CONDA_PREFIX"\n')
    binding = {
        "kind": "conda",
        "prefix": str(prefix),
        "entrypoint": "python",
        "activation_hooks": [str(hook)],
    }
    script = "import json,os,sys; print(json.dumps([os.environ['HOOK'],sys.argv[1],os.getenv('PYTHONPATH')]))"
    inv = NativeInvocation(
        "test", ("-c", script, "value with spaces $name"), str(tmp_path)
    )
    run = launch(binding, inv, timeout=10)
    assert json.loads(run.stdout) == [str(prefix), "value with spaces $name", None]


def _resident_request(tmp_path, module, seed, draws, model):
    directory = tmp_path / f"attempt-{seed}"
    directory.mkdir()
    request = {
        "seed": seed,
        "settings": {"draws": draws},
        "out": str(directory / "value.json"),
    }
    settings = {
        "resident": {
            "module": str(module),
            "engine": "cpu",
            "compatibility": {"model": model},
            "request": request,
        }
    }
    return NativeInvocation(
        "standin", (), str(directory), {"result": request["out"]}, settings
    )


def test_wheel_driver_in_separate_venv_with_upstream(tmp_path, monkeypatch):
    # Upstream exists only inside this isolated, newly created model installation.
    monkeypatch.setenv("PYTHONPATH", "/unrelated/vendor")
    prefix = tmp_path / "vendor"
    venv.EnvBuilder(with_pip=False).create(prefix)
    python = prefix / "bin/python"
    purelib = Path(
        subprocess.check_output(
            [python, "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
            text=True,
        ).strip()
    )
    (purelib / "small_upstream.py").write_text(
        "import json,os,sys\n"
        "class Model:\n"
        "    def __init__(self, r): self.calls=0\n"
        "    def predict(self, r):\n"
        "        self.calls+=1\n"
        "        if r['settings']['draws']==0: raise ValueError('invalid draw')\n"
        "        data=[self.calls,r['seed'],r['settings']['draws'],sys.prefix,os.getenv('PYTHONPATH')]\n"
        "        with open(r['out'],'w') as f: json.dump(data,f)\n"
        "        return {'draws':r['settings']['draws']}\n"
    )
    module = tmp_path / "_standin.py"
    module.write_text("from small_upstream import Model as Adapter\n")
    binding = {"kind": "venv", "entrypoint": "python", "prefix": str(prefix)}
    invs = [
        _resident_request(tmp_path, module, seed, count, model)
        for seed, count, model in [
            (1, 4, "a"),
            (3, 2, "a"),
            (5, 8, "b"),
            (6, 0, "b"),
            (7, 3, "b"),
        ]
    ]
    runs = run_resident(binding, invs, timeout=20)
    assert [r.returncode for r in runs] == [0, 0, 0, 1, 0]
    assert [r.provenance["resident"]["model_initialized"] for r in runs] == [
        True,
        False,
        True,
        False,
        True,
    ]
    assert [
        json.loads(Path(inv.expected["result"]).read_text())
        for inv in (invs[0], invs[1], invs[2], invs[4])
    ] == [
        [1, 1, 4, str(prefix), None],
        [2, 3, 2, str(prefix), None],
        [1, 5, 8, str(prefix), None],
        [1, 7, 3, str(prefix), None],
    ]
    other = tmp_path / "other-prefix"
    venv.EnvBuilder(with_pip=False).create(other)
    otherlib = Path(
        subprocess.check_output(
            [
                other / "bin/python",
                "-c",
                "import sysconfig;print(sysconfig.get_path('purelib'))",
            ],
            text=True,
        ).strip()
    )
    shutil.copy(purelib / "small_upstream.py", otherlib)
    run = launch({**binding, "prefix": str(other)}, invs[0], timeout=10)
    assert json.loads(Path(invs[0].expected["result"]).read_text())[3] == str(other)
    assert run.provenance["binding_identity"] != runs[0].provenance["binding_identity"]


def test_completed_member_can_publish_before_next_finishes(tmp_path):
    marker = tmp_path / "acknowledged"
    module = tmp_path / "model.py"
    module.write_text(
        "import time\nfrom pathlib import Path\n"
        "class Adapter:\n"
        "    def __init__(self, request): pass\n"
        "    def predict(self, request):\n"
        "        if request['seed']==2:\n"
        f"            marker=Path({str(marker)!r})\n"
        "            for attempt in range(80):\n"
        "                if marker.exists(): break\n"
        "                time.sleep(.03)\n"
        "            else: raise RuntimeError('first result was not published')\n"
        "        return {'done':True}\n"
    )
    invocations = [
        _resident_request(tmp_path, module, seed, 1, "fixed") for seed in (1, 2)
    ]
    observed = []

    def publish(index, result):
        observed.append((index, result.returncode))
        if index == 0:
            marker.touch()

    binding = {"kind": "executable", "entrypoint": sys.executable}
    results = run_resident(binding, invocations, timeout=5, on_result=publish)
    assert observed == [(0, 0), (1, 0)] and all(run.returncode == 0 for run in results)


def test_sif_arguments_and_identity(tmp_path):
    from protrelay.runtime.launch import NATIVE

    fake = tmp_path / "apptainer"
    fake.write_text(
        f"#!{sys.executable}\nimport sys,json\nprint(json.dumps(sys.argv[1:]))\n"
    )
    fake.chmod(0o755)
    image = tmp_path / "fixture.sif"
    image.write_bytes(b"stand-in")
    work = tmp_path / "work"
    work.mkdir()
    weight = tmp_path / "checkpoint"
    weight.write_bytes(b"weights")
    inputs = work / "native.json"
    inputs.write_text(json.dumps({"weight": str(weight)}))
    binding = {
        "kind": "sif",
        "entrypoint": "/opt/model/bin/python",
        "gpu": True,
        "image": str(image),
        "image_sha256": file_digest(image),
        "apptainer": str(fake),
        "assets": {"weights": {"path": str(weight), "sha256": file_digest(weight), "size": 7}},
        "mounts": [
            {"host": str(work), "guest": "/work", "writable": True},
            {"host": str(weight), "guest": "/model/checkpoint"},
        ],
    }
    inv = NativeInvocation(
        "model",
        (
            str(NATIVE / "resident.py"),
            str(inputs),
            f"--weights={weight}",
            str(work / "out"),
        ),
        str(work),
        {"out": str(work / "out")},
    )
    run = launch(binding, inv, timeout=5)
    argv = json.loads(run.stdout)
    assert "--nv" in argv and argv[argv.index("--pwd") + 1] == "/work"
    assert argv[-5:] == [
        "/opt/model/bin/python",
        "/opt/protrelay-resources/runtime/native/resident.py",
        "/work/native.json",
        "--weights=/model/checkpoint",
        "/work/out",
    ]
    assert f"{weight}:{weight}:ro" in argv and f"{work}:{work}:rw" in argv
    assert f"{weight}:/model/checkpoint:ro" in argv and f"{work}:/work:rw" in argv
    with pytest.raises(ValueError, match="no SIF mount"):
        command(binding, NativeInvocation("model", ("/unmapped/input",), str(work)))
    image.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed SIF"):
        command(binding, inv)


@pytest.mark.skipif(
    not shutil.which("apptainer") or not os.environ.get("PROTRELAY_TEST_SIF"),
    reason="requires apptainer and a local Python SIF in PROTRELAY_TEST_SIF",
)
def test_deployed_sif(tmp_path):
    image = Path(os.environ["PROTRELAY_TEST_SIF"]).resolve(strict=True)
    binding = Binding(
        kind="sif",
        image=str(image),
        image_sha256=file_digest(image),
        entrypoint=os.environ.get("PROTRELAY_TEST_SIF_PYTHON", "python3"),
    )
    script = tmp_path / "run.py"
    script.write_text("from pathlib import Path\nPath('out').write_text('ok')\n")
    run = launch(
        binding, NativeInvocation("python", (str(script),), str(tmp_path)), timeout=40
    )
    assert run.returncode == 0, run.stderr
    assert (tmp_path / "out").read_text() == "ok"

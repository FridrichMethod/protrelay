"""The building blocks of a custom worker are public names with their documented contract."""

import importlib
import inspect
import subprocess
import sys
from pathlib import Path

import pytest

from protrelay import execution, runtime
from protrelay.contracts import NativeInvocation
from protrelay.runtime import Binding

DOCS = Path(__file__).resolve().parents[2] / "docs"
worker = importlib.import_module("protrelay.execution.worker")
launcher = importlib.import_module("protrelay.runtime.launch")
PUBLIC = {
    (execution, worker): ("prepare_member", "collect_member"),
    (runtime, launcher): ("run_process", "provenance", "tail"),
}
UNDERSCORED = {
    worker: ("_prepare", "_collected"),
    launcher: ("_run_process", "_provenance", "_tail"),
}


def parameters(function):
    return list(inspect.signature(function).parameters)


def test_the_package_exports_each_building_block_of_its_module():
    for (package, module), names in PUBLIC.items():
        for name in names:
            assert name in package.__all__
            assert getattr(package, name) is getattr(module, name)


def test_no_underscore_name_of_a_building_block_remains():
    for module, names in UNDERSCORED.items():
        assert not [name for name in names if hasattr(module, name)]


def test_the_building_blocks_keep_their_signatures():
    assert parameters(execution.prepare_member) == [
        "module",
        "spec",
        "inputs",
        "binding",
        "workdir",
        "protocol",
        "validated_tool",
        "inspected",
    ]
    assert parameters(execution.collect_member) == [
        "module",
        "inv",
        "member",
        "run",
        "tool",
        "protocol",
        "partial",
        "policy",
        "container",
    ]
    keyword = inspect.Parameter.KEYWORD_ONLY
    for function, first in ((execution.prepare_member, 6), (execution.collect_member, 6)):
        kinds = [p.kind for p in inspect.signature(function).parameters.values()]
        assert kinds[first:] == [keyword] * (len(kinds) - first)
    assert parameters(runtime.run_process) == [
        "argv",
        "cwd",
        "env",
        "timeout",
        "stdout",
        "stderr",
        "progress",
        "on_progress",
    ]
    assert parameters(runtime.provenance) == ["binding", "inv", "argv"]
    assert parameters(runtime.tail) == ["path"]


def test_the_execution_guide_documents_each_building_block():
    text = (DOCS / "execution.md").read_text(encoding="ascii")
    start = text.index("\n## Custom worker\n")
    section = text[start : text.index("\n## ", start + 1)]
    for (package, _), names in PUBLIC.items():
        for name in names:
            assert f"`{package.__name__}.{name}(" in section


def test_run_process_returns_the_exit_status_and_writes_both_streams(tmp_path):
    code = "import sys; print('out'); print('err', file=sys.stderr); raise SystemExit(3)"
    out, err = tmp_path / "out", tmp_path / "err"
    status = runtime.run_process([sys.executable, "-c", code], tmp_path, {}, 30, out, err)
    assert status == 3
    assert (runtime.tail(out), runtime.tail(err)) == ("out\n", "err\n")
    with pytest.raises(FileExistsError):
        runtime.run_process([sys.executable, "-c", "pass"], tmp_path, {}, 30, out, err)


def test_run_process_kills_the_process_at_its_deadline(tmp_path):
    with pytest.raises(subprocess.TimeoutExpired):
        runtime.run_process(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            tmp_path,
            {},
            0.2,
            tmp_path / "out",
            tmp_path / "err",
        )
    with pytest.raises(ValueError, match="finite positive"):
        runtime.run_process(["true"], tmp_path, {}, 0, tmp_path / "o", tmp_path / "e")


def test_tail_returns_the_last_64_kib_of_a_log(tmp_path):
    log = tmp_path / "log"
    assert runtime.tail(log) == ""
    log.write_bytes(b"a" * 10 + b"b" * 65536)
    assert runtime.tail(log) == "b" * 65536


def test_provenance_records_the_binding_and_the_requested_settings(tmp_path):
    binding = Binding.parse({"kind": "executable", "entrypoint": "python3"})
    settings = {"requested": {"dtype": "bf16"}, "resident": {"module": "m"}, "seed": 1}
    inv = NativeInvocation("t", ("-c", "pass"), str(tmp_path), settings=settings)
    record = runtime.provenance(binding, inv, ["/usr/bin/python3", "-c", "pass"])
    assert record["binding_kind"] == "executable"
    assert record["executable"] == "/usr/bin/python3"
    assert record["resolved_entrypoint"] == "python3"
    assert record["settings"] == {"requested": {"dtype": "bf16"}, "seed": 1}
    assert record["requested_dtype"] == "bf16"


def test_patched_run_process_is_the_one_that_runs(tmp_path, monkeypatch):
    calls = []

    def stand_in(argv, cwd, env, timeout, stdout, stderr, progress=(), on_progress=None):
        calls.append(argv)
        return 7

    monkeypatch.setattr(launcher, "run_process", stand_in)
    binding = {"kind": "executable", "entrypoint": sys.executable}
    inv = NativeInvocation("t", ("-c", "pass"), str(tmp_path))
    [run] = runtime.run_resident(binding, [inv], timeout=5)
    assert run.returncode == 7 and calls and calls[0][0] == sys.executable

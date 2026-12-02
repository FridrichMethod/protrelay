"""Private names that consuming repositories import or patch keep their form and effect."""

import importlib
import inspect
import sys

import pytest

from protrelay.contracts import NativeInvocation
from protrelay.execution import worker
from protrelay.runtime import Binding, bindings, command, container, run_resident
from protrelay.tools.design import _products

launcher = importlib.import_module("protrelay.runtime.launch")


def parameters(function):
    return list(inspect.signature(function).parameters)


def test_worker_helpers_keep_their_signatures():
    assert parameters(worker._prepare)[:6] == [
        "module",
        "spec",
        "inputs",
        "binding",
        "workdir",
        "protocol",
    ]
    assert inspect.signature(worker._prepare).parameters["validated_tool"].kind is (
        inspect.Parameter.KEYWORD_ONLY
    )
    assert parameters(worker._collected)[:6] == ["module", "inv", "member", "run", "tool", "protocol"]
    assert parameters(worker._resolve) == ["value", "inputs"]
    assert worker._resolve({"a": [{"$artifact": "r"}]}, {"r": "/x"}) == {"a": ["/x"]}


def test_design_chain_reader_returns_protein_sequences(tmp_path):
    atoms = [
        f"ATOM  {i:5d}  CA  {name} A{i:4d}    {float(i):8.3f}   2.000   3.000  1.00 80.00           C"
        for i, name in enumerate(("ALA", "GLY"), 1)
    ]
    pdb = tmp_path / "a.pdb"
    pdb.write_text("\n".join([*atoms, "END", ""]))
    assert _products.chains(pdb) == {"A": "AG"}


def test_launcher_helpers_keep_their_signatures():
    assert parameters(launcher._run_process) == [
        "argv",
        "cwd",
        "env",
        "timeout",
        "stdout",
        "stderr",
        "progress",
        "on_progress",
    ]
    assert parameters(launcher._resolve) == ["name", "path"]
    assert parameters(launcher._group) == ["binding", "invocations", "timeout", "on_result"]
    assert callable(_products.chains)
    assert container.observed_digest is bindings.observed_digest


def test_patched_launcher_process_is_the_one_that_runs(tmp_path, monkeypatch):
    calls = []

    def stand_in(argv, cwd, env, timeout, stdout, stderr, progress=(), on_progress=None):
        calls.append(argv)
        return 7

    monkeypatch.setattr(launcher, "_run_process", stand_in)
    binding = {"kind": "executable", "entrypoint": sys.executable}
    [run] = run_resident(binding, [NativeInvocation("t", ("-c", "pass"), str(tmp_path))], timeout=5)
    assert run.returncode == 7 and calls and calls[0][0] == sys.executable


def test_patched_container_digest_is_the_one_checked(tmp_path, monkeypatch):
    image = tmp_path / "image.sif"
    image.write_bytes(b"stand-in")
    binding = Binding(
        kind="sif", entrypoint="/bin/python", image=str(image), image_sha256="0" * 64
    )
    inv = NativeInvocation("t", (), str(tmp_path))
    with pytest.raises(ValueError, match="Changed SIF image"):
        command(binding, inv)
    monkeypatch.setattr("protrelay.runtime.container.observed_digest", lambda path: "0" * 64)
    assert command(binding, inv)[-1] == "/bin/python"

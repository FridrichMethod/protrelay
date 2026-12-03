"""A shard written with a consumer's own top-level members reads back with the installed build.

The 75cc0f72 readers ignored every top-level member they did not use, so a registered shard may
carry a name that another document kind declares (``metadata``, ``state``, ``results``). The
committed set in ``legacy_extension`` was written by that wheel; ``replay.py`` holds the checks.
The same checks run over the installed build's own run of the same shard, and, with
``PROTRELAY_LEGACY_SITE``, over a fresh rewrite by an old install.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
SITE = os.environ.get("PROTRELAY_LEGACY_SITE")


def _replay():
    import importlib.util

    qualified = "protrelay_compat_replay"
    if qualified not in sys.modules:
        spec = importlib.util.spec_from_file_location(qualified, HERE / "replay.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[qualified] = module
        spec.loader.exec_module(module)
    return sys.modules[qualified]


REPLAY = _replay()
ALL = [*REPLAY.CHECKS, *REPLAY.EXTENSION_CHECKS]


def _write(tmp_path, *options):
    root, out = tmp_path / "root", tmp_path / "sample"
    command = [sys.executable, str(HERE / "legacy_writer.py"), "--extension", *options]
    command += ["--root", str(root), "--out", str(out)]
    done = subprocess.run(command, capture_output=True, text=True, check=True)
    return out, done.stdout


def _replay_all(support, out, tmp_path):
    for check in ALL:
        copy = support.Sample(out).copy(tmp_path / f"copy-{check.__name__}")
        scratch = tmp_path / f"scratch-{check.__name__}"
        scratch.mkdir()
        check(copy, scratch)


def test_the_committed_sample_is_the_old_writers_with_the_consumer_members(
    sample, extension_sample
):
    manifest = extension_sample.manifest
    assert manifest["writer"] == sample.manifest["writer"]
    assert manifest["writer"]["source_sha"] == "75cc0f72264754cf9bb6e29a8a85395b436c04ee"
    extension_sample.verify_files()
    shard = extension_sample.shard()
    assert extension_sample.expected["shard_extension"].keys() == {
        "metadata",
        "state",
        "artifacts",
        "results",
        "outcomes",
    }
    # The members are the only difference to the plain sample: the identities, the native
    # outputs and the returns are the plain sample's.
    assert {
        k: v for k, v in shard.items() if k not in extension_sample.expected["shard_extension"]
    } == (sample.shard())
    for key in ("task_id", "protocol_id", "prediction_ids", "result_ids", "score_ids"):
        assert extension_sample.expected[key] == sample.expected[key], key
    for token in sample.tokens:
        name = Path("worker", token, "results.json")
        assert (
            extension_sample.path(*name.parts).read_bytes() == sample.path(*name.parts).read_bytes()
        )
    for path in extension_sample.directory.rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            assert b"/home/" not in data and b"/Users/" not in data, path


@pytest.mark.parametrize("name", [c.__name__ for c in ALL])
def test_replay_of_the_committed_sample(name, extension_sample, tmp_path):
    check = next(c for c in ALL if c.__name__ == name)
    check(extension_sample, tmp_path)


def test_every_extension_check_names_the_entries_of_the_review():
    names = {c.__name__ for c in REPLAY.EXTENSION_CHECKS}
    assert names == {
        "extension_shard_and_task_identity",
        "extension_coordinator_population",
        "extension_partial_return_of_finished_attempts",
        "extension_partial_return_of_an_interrupted_attempt",
        "extension_worker_resume",
    }


def test_installed_build_runs_the_same_shard_and_rereads_it(support, extension_sample, tmp_path):
    out, _ = _write(tmp_path)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["writer"] == {"kind": "installed"}
    committed = extension_sample.expected
    for key, value in committed.items():
        if key not in {"attempts", "result_attempts"}:
            assert manifest["expected"][key] == value, key
    assert manifest["expected"]["attempts"] == committed["attempts"]
    request = json.loads((out / "worker" / committed["attempts"][0] / "request.json").read_text())
    assert {k: request[k] for k in committed["shard_extension"]} == committed["shard_extension"]
    _replay_all(support, out, tmp_path)


@pytest.mark.skipif(
    not SITE,
    reason="PROTRELAY_LEGACY_SITE is not set; point it at an old protrelay install to rewrite "
    "the shard with it and reread the result with the installed build",
)
def test_old_install_registers_and_completes_the_shard_and_installed_build_rereads_it(
    support, extension_sample, tmp_path
):
    out, stdout = _write(tmp_path, "--site", SITE)
    assert str(Path(SITE)) in stdout
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["writer"] == {"kind": "site"}
    assert manifest["expected"]["task_id"] == extension_sample.expected["task_id"]
    assert manifest["expected"]["shard_extension"] == extension_sample.expected["shard_extension"]
    support.Sample(out).verify_files()
    _replay_all(support, out, tmp_path)

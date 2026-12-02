"""Read the samples written by the 75cc0f72 wheel with the installed build.

Only committed bytes are read here. ``replay.py`` holds the checks, so the opt-in live replay
(``test_live_replay.py``) runs the same ones over a fresh rewrite by an old install.
"""

import json
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent


def _checks():
    import importlib.util
    import sys

    qualified = "protrelay_compat_replay"
    if qualified not in sys.modules:
        spec = importlib.util.spec_from_file_location(qualified, HERE / "replay.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[qualified] = module
        spec.loader.exec_module(module)
    return sys.modules[qualified].CHECKS


CHECKS = _checks()


def test_writer_revision_is_recorded_as_data(sample, writer):
    manifest = sample.manifest
    assert manifest["format"] == 1
    assert manifest["writer"] == {
        "kind": "wheel",
        "source_sha": "75cc0f72264754cf9bb6e29a8a85395b436c04ee",
        "wheel_name": "protrelay-0.1.1-py3-none-any.whl",
        "wheel_sha256": "e9875fdb22598c0b0a6445b199d060e8f7236d3adea266047d822fee713dae00",
    }
    assert (writer.SOURCE_SHA, writer.WHEEL_SHA256) == (
        manifest["writer"]["source_sha"],
        manifest["writer"]["wheel_sha256"],
    )
    assert manifest["logical_root"].startswith(writer.LOGICAL_ROOT + "/")


def test_committed_files_match_their_recorded_digests(sample):
    sample.verify_files()
    total = sum(p.stat().st_size for p in sample.directory.rglob("*") if p.is_file())
    assert total < 300_000
    assert set(sample.manifest["files"]) >= {
        "store.sqlite",
        "coordinator.sqlite",
        "checkpoint/return.json",
        "checkpoint/SHA256SUMS",
        "scores/scores.json",
        "staged/manifest.json",
        "shard.json",
    }


def test_samples_carry_no_host_paths(sample):
    for path in sample.directory.rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            assert b"/home/" not in data and b"/Users/" not in data, path
            if path.suffix != ".sqlite":
                data.decode("ascii")


def test_the_writer_interpreter_wrapper_is_not_recorded(sample):
    document = json.loads(sample.results_path(0).read_text())
    execution = document["results"][0]["metadata"]["execution"]
    assert execution["entrypoint"] == sample.logical_root.rsplit("/work", 1)[0] + "/bin/python"
    assert execution["argv"][1].startswith(sample.logical_root.rsplit("/work", 1)[0] + "/site/")


@pytest.mark.parametrize("name", [c.__name__ for c in CHECKS])
def test_replay(name, sample, tmp_path):
    check = next(c for c in CHECKS if c.__name__ == name)
    check(sample, tmp_path)


def test_every_check_is_registered_once():
    names = [c.__name__ for c in CHECKS]
    assert len(names) == len(set(names)) and len(names) >= 14
    # The replay module is loaded once: every test module sees the same function objects.
    assert CHECKS is _checks()

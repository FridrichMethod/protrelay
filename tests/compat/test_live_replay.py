"""Rewrite the samples with a build selected at run time and reread them with the installed one.

``PROTRELAY_LEGACY_SITE`` names a directory that holds an old ``protrelay`` package (for
example an install of the 75cc0f72 wheel). Without it only the skip below is reported; the
committed samples in ``test_legacy_readback.py`` still run.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
SITE = os.environ.get("PROTRELAY_LEGACY_SITE")


def _replay_module():
    import importlib.util

    qualified = "protrelay_compat_replay"
    if qualified not in sys.modules:
        spec = importlib.util.spec_from_file_location(qualified, HERE / "replay.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[qualified] = module
        spec.loader.exec_module(module)
    return sys.modules[qualified]


def _write(tmp_path, *options):
    root, out = tmp_path / "root", tmp_path / "sample"
    command = [sys.executable, str(HERE / "legacy_writer.py"), *options, "--root", str(root)]
    done = subprocess.run([*command, "--out", str(out)], capture_output=True, text=True, check=True)
    return out, done.stdout


def _replay_all(support, out, tmp_path):
    for check in _replay_module().CHECKS:
        copy = support.Sample(out).copy(tmp_path / f"copy-{check.__name__}")
        scratch = tmp_path / f"scratch-{check.__name__}"
        scratch.mkdir()
        check(copy, scratch)


@pytest.mark.skipif(
    not SITE,
    reason="PROTRELAY_LEGACY_SITE is not set; point it at an old protrelay install to rewrite "
    "the samples with it and reread them with the installed build",
)
def test_old_install_rewrites_and_installed_build_rereads(support, tmp_path):
    out, stdout = _write(tmp_path, "--site", SITE)
    assert str(Path(SITE)) in stdout
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["writer"] == {"kind": "site"}
    support.Sample(out).verify_files()
    _replay_all(support, out, tmp_path)
    committed = json.loads((HERE / "legacy" / "manifest.json").read_text())["expected"]
    # An install that wrote the committed samples also writes the same identities now.
    for key in ("task_id", "protocol_id", "prediction_ids", "score_ids", "score_receipt_sha256"):
        assert manifest["expected"][key] == committed[key], key


def test_installed_build_writes_the_same_identities_and_rereads_its_own_samples(support, tmp_path):
    out, stdout = _write(tmp_path)
    assert "protrelay" in stdout
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["writer"] == {"kind": "installed"}
    committed = json.loads((HERE / "legacy" / "manifest.json").read_text())
    for key, value in committed["expected"].items():
        if key not in {"attempts", "result_attempts"}:
            assert manifest["expected"][key] == value, key
    assert manifest["expected"]["attempts"] == committed["expected"]["attempts"]
    # Files that carry no host path are byte-identical to the 75cc0f72 output.
    for name in ("scores/scores.json", "scores/observations.json"):
        assert (out / name).read_bytes() == (HERE / "legacy" / name).read_bytes(), name
    assert (out / "staged" / "manifest.json").read_bytes() == (
        HERE / "legacy" / "staged" / "manifest.json"
    ).read_bytes()
    assert sorted(p.name for p in (out / "staged").iterdir()) == sorted(
        p.name for p in (HERE / "legacy" / "staged").iterdir()
    )
    _replay_all(support, out, tmp_path)
    shutil.rmtree(tmp_path / "root", ignore_errors=True)

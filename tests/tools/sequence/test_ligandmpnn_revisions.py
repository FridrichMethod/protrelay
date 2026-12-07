"""The resident LigandMPNN loader accepts only run.py files declared by a registered revision."""

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from protrelay import revisions
from protrelay.tools.sequence.ligandmpnn import _resident_ligandmpnn as resident

REGISTERED_SHA = "26ec57ac976ade5379920dbd43c7f97a91cf82de"
REGISTERED_RUN_PY = "10c588aeb8eb7280289b317bbbc78caab98760c15cf19a4c09517dd8eeeb1bd1"
DRIVER_ONE = b"# first synthetic upstream driver\nprint('one')\n"
DRIVER_TWO = b"# second synthetic upstream driver\nprint('two')\n"


def _digest(content):
    return hashlib.sha256(content).hexdigest()


def _revision(name, sha, content, *, adapter_api=1):
    return {
        "id": name,
        "adapter_api": adapter_api,
        "source": {"sha": sha},
        "guarded_files": {"root": ".", "files": {"run.py": _digest(content)}},
    }


def _lock(tmp_path, *entries, name="lock.json", **tool_level):
    path = tmp_path / name
    document = {"schema_version": 2, "revisions": list(entries), **tool_level}
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _source(tmp_path, content, name="source"):
    directory = tmp_path / name
    directory.mkdir()
    (directory / "run.py").write_bytes(content)
    return directory


@pytest.fixture
def staged(monkeypatch):
    """Replace patching and execution by recorders; the recorded bytes are what would run."""
    record = {"applied": [], "executed": []}

    def apply(command, cwd, check, timeout):
        assert command[:3] == ["git", "apply", "--no-index"]
        assert check is True
        assert (Path(cwd) / "run.py").is_file()
        record["applied"].append(Path(cwd) / "run.py")

    def run_path(path):
        record["executed"].append(Path(path).read_bytes())
        return {"argument_parser": "parser"}

    monkeypatch.setattr(resident, "subprocess", SimpleNamespace(run=apply))
    monkeypatch.setattr(resident, "runpy", SimpleNamespace(run_path=run_path))
    return record


def test_native_reader_agrees_with_the_registry():
    lock = revisions.lock("ligandmpnn")
    path = revisions.lock_path("ligandmpnn")
    assert path == Path(resident.__file__).with_name("lock.json")
    expected = []
    for revision in lock.revisions:
        root, files = revision.guarded
        assert root == "."
        expected.append((revision.id, revision.sha, revision.adapter_api, files))
    assert resident._registered_drivers(path) == expected
    assert expected[0][3]["run.py"] == REGISTERED_RUN_PY
    assert lock.select(REGISTERED_SHA).guarded == (".", {"run.py": REGISTERED_RUN_PY})


def test_registered_driver_is_staged_unchanged(tmp_path, staged):
    lock = _lock(tmp_path, _revision("r1", "1" * 40, DRIVER_ONE))
    loaded = resident._load_driver(_source(tmp_path, DRIVER_ONE), lock)
    assert loaded == {"argument_parser": "parser"}
    assert staged["executed"] == [DRIVER_ONE]
    assert len(staged["applied"]) == 1


def test_tampered_driver_is_refused_before_anything_is_staged(tmp_path, staged):
    lock = _lock(tmp_path, _revision("r1", "1" * 40, DRIVER_ONE))
    tampered = _source(tmp_path, DRIVER_ONE + b"import os\n")
    with pytest.raises(ValueError, match="Unsupported LigandMPNN run.py") as refused:
        resident._load_driver(tampered, lock)
    assert _digest(DRIVER_ONE) in str(refused.value)
    assert staged == {"applied": [], "executed": []}


def test_unregistered_digest_is_refused_and_registered_ones_are_listed(tmp_path, staged):
    lock = _lock(tmp_path, _revision("r1", "1" * 40, DRIVER_ONE))
    with pytest.raises(ValueError, match="Unsupported LigandMPNN run.py") as refused:
        resident._load_driver(_source(tmp_path, DRIVER_TWO), lock)
    message = str(refused.value)
    assert f"r1={'1' * 40} (run.py {_digest(DRIVER_ONE)})" in message
    assert _digest(DRIVER_TWO) in message
    assert staged == {"applied": [], "executed": []}


def test_default_lock_is_the_shipped_registry(tmp_path, staged):
    with pytest.raises(ValueError, match="Unsupported LigandMPNN run.py") as refused:
        resident._load_driver(_source(tmp_path, DRIVER_ONE))
    assert f"g26ec57a={REGISTERED_SHA} (run.py {REGISTERED_RUN_PY})" in str(refused.value)
    assert staged == {"applied": [], "executed": []}


def test_second_registered_revision_is_accepted_with_its_own_digest(tmp_path, staged):
    lock = _lock(
        tmp_path,
        _revision("r1", "1" * 40, DRIVER_ONE),
        _revision("r2", "2" * 40, DRIVER_TWO),
    )
    resident._load_driver(_source(tmp_path, DRIVER_ONE, "one"), lock)
    resident._load_driver(_source(tmp_path, DRIVER_TWO, "two"), lock)
    assert staged["executed"] == [DRIVER_ONE, DRIVER_TWO]
    with pytest.raises(ValueError, match="Unsupported LigandMPNN run.py"):
        resident._load_driver(_source(tmp_path, DRIVER_ONE + DRIVER_TWO, "three"), lock)
    assert len(staged["executed"]) == 2


def test_unserved_adapter_api_is_refused(tmp_path, staged):
    lock = _lock(tmp_path, _revision("r1", "1" * 40, DRIVER_ONE, adapter_api=2))
    with pytest.raises(ValueError, match=r"\[\('r1', 2\)\].*supports adapter_api \[1\]"):
        resident._load_driver(_source(tmp_path, DRIVER_ONE), lock)
    assert staged == {"applied": [], "executed": []}


@pytest.mark.parametrize("adapter_api", [0, True, "1", [1], None, 1.0])
def test_malformed_adapter_api_is_refused(tmp_path, staged, adapter_api):
    lock = _lock(tmp_path, _revision("r1", "1" * 40, DRIVER_ONE, adapter_api=adapter_api))
    with pytest.raises(ValueError, match="Invalid revision lock.*adapter_api"):
        resident._load_driver(_source(tmp_path, DRIVER_ONE), lock)
    assert staged == {"applied": [], "executed": []}


def test_revisions_sharing_a_run_py_digest_must_all_be_served(tmp_path, staged):
    lock = _lock(
        tmp_path,
        _revision("future", "2" * 40, DRIVER_ONE, adapter_api=2),
        _revision("current", "1" * 40, DRIVER_ONE),
    )
    with pytest.raises(ValueError, match=r"\[\('future', 2\)\] match the checkout"):
        resident._load_driver(_source(tmp_path, DRIVER_ONE), lock)
    assert staged == {"applied": [], "executed": []}


def test_every_guarded_file_of_the_matching_revision_is_verified(tmp_path, staged):
    entry = _revision("r1", "1" * 40, DRIVER_ONE)
    entry["guarded_files"]["files"]["model_utils.py"] = _digest(b"utils\n")
    lock = _lock(tmp_path, entry)
    source = _source(tmp_path, DRIVER_ONE)
    with pytest.raises(ValueError, match="not their other guarded files"):
        resident._load_driver(source, lock)
    (source / "model_utils.py").write_bytes(b"tampered\n")
    with pytest.raises(ValueError, match="not their other guarded files"):
        resident._load_driver(source, lock)
    assert staged == {"applied": [], "executed": []}
    (source / "model_utils.py").write_bytes(b"utils\n")
    resident._load_driver(source, lock)
    assert staged["executed"] == [DRIVER_ONE]


@pytest.mark.parametrize(
    "text",
    [
        "{",
        json.dumps({"revisions": []}),
        json.dumps({"schema_version": 1, "revisions": []}),
        json.dumps({"schema_version": 2}),
        json.dumps({"schema_version": 2, "revisions": [{"guarded_files": {"root": "."}}]}),
        json.dumps(
            {
                "schema_version": 2,
                "revisions": [{"guarded_files": {"root": ".", "files": {"run.py": "0" * 64}}}],
            }
        ),
        json.dumps({"schema_version": 2, "revisions": [{"guarded_files": []}]}),
        json.dumps({"schema_version": 2, "revisions": [7]}),
        json.dumps([]),
    ],
)
def test_unreadable_lock_is_refused(tmp_path, staged, text):
    path = tmp_path / "lock.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid revision lock"):
        resident._load_driver(_source(tmp_path, DRIVER_ONE), path)
    assert staged == {"applied": [], "executed": []}


def test_missing_lock_is_refused(tmp_path, staged):
    with pytest.raises(ValueError, match="Invalid revision lock"):
        resident._load_driver(_source(tmp_path, DRIVER_ONE), tmp_path / "absent.json")


@pytest.mark.parametrize(
    "guarded",
    [
        {"root": "src", "files": {"run.py": _digest(DRIVER_ONE)}},
        {"root": ".", "files": {"model_utils.py": "0" * 64}},
        {"root": ".", "files": {"run.py": _digest(DRIVER_ONE), "../escape.py": "0" * 64}},
        None,
    ],
)
def test_a_guard_the_resident_cannot_verify_is_refused(tmp_path, staged, guarded):
    other = _revision("r1", "1" * 40, DRIVER_ONE)
    other["guarded_files"] = guarded
    lock = _lock(tmp_path, other)
    with pytest.raises(ValueError, match="must guard run.py"):
        resident._load_driver(_source(tmp_path, DRIVER_ONE), lock)
    assert staged == {"applied": [], "executed": []}


def _vendor_checkout():
    root = os.environ.get("PROTRELAY_TEST_VENDOR_ROOT")
    if not root:
        pytest.skip("Set PROTRELAY_TEST_VENDOR_ROOT to a directory of vendor checkouts")
    return Path(root) / "ligandmpnn"


def test_registered_driver_of_a_real_checkout_is_accepted_and_patched(monkeypatch):
    """Use the real git apply on the real run.py and observe the staged, patched bytes."""
    checkout = _vendor_checkout()
    if not (checkout / "run.py").is_file() or shutil.which("git") is None:
        pytest.skip(f"No LigandMPNN checkout at {checkout}")
    head = subprocess.run(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if head.returncode or head.stdout.strip() != REGISTERED_SHA:
        pytest.skip(f"{checkout} is not at the registered LigandMPNN revision")
    original = (checkout / "run.py").read_bytes()
    assert _digest(original) == REGISTERED_RUN_PY
    seen = []

    def run_path(path):
        seen.append(Path(path).read_bytes())
        return {}

    monkeypatch.setattr(resident, "runpy", SimpleNamespace(run_path=run_path))
    resident._load_driver(checkout)
    assert len(seen) == 1 and seen[0] != original

import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

# Execute the installed console script after guarding imports in its own interpreter.
GUARDED_CLI = """\
import runpy
import sys

class NoKit:
    def find_spec(self, fullname, path, target=None):
        if fullname in ("sherlock_kit", "protrelay.integrations.sherlock_kit"):
            raise AssertionError(f"Default CLI imported {fullname}")

sys.meta_path.insert(0, NoKit())
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""


def run_cli(directory, *args):
    cli = Path(sys.executable).with_name("protrelay")
    result = subprocess.run(
        [sys.executable, "-I", "-c", GUARDED_CLI, cli, *args],
        cwd=directory,
        env=os.environ | {"PATH": str(directory)},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_default_tool_listing_without_kit(tmp_path):
    tools = run_cli(tmp_path, "tools")
    assert "colabfold" in [tool["name"] for tool in tools]


def test_worker_checkpoints_and_replays_without_kit(tmp_path):
    python = tmp_path / "bound-python"
    python.symlink_to(sys.executable)
    checkpoint = tmp_path / "checkpoint"
    shard = {
        "schema_version": 2,
        "kind": "shard",
        "shard_id": "msa",
        "attempt": "first",
        "tool": "colabfold",
        "binding": {"kind": "executable", "entrypoint": str(python)},
        "protocol": {"mode": "query-only"},
        "members": [
            {
                "member_id": "member",
                "spec": {"mode": "query-only", "chains": [{"id": "A", "sequence": "AGT"}]},
            }
        ],
        "output_dir": str(tmp_path / "runs"),
        "return_checkpoint": {"directory": str(checkpoint), "roles": ["a3m_A"]},
        "timeout": 20,
    }
    manifest = tmp_path / "shard.json"
    manifest.write_text(json.dumps(shard))
    first = run_cli(tmp_path, "worker", manifest)
    (member,) = first["results"]
    assert (member["member_id"], member["state"]) == ("member", "complete")
    attempt = tmp_path / "runs" / "first"
    assert json.loads((attempt / "members/member.json").read_bytes()) == member
    assert json.loads((attempt / "results.json").read_bytes()) == first

    envelope = (checkpoint / "return.json").read_bytes()
    (exported,) = json.loads(envelope)["results"]
    assert (exported["member_id"], exported["state"]) == ("member", "complete")
    (alignment,) = exported["artifacts"]
    expected = b">query\nAGT\n"
    digest = sha256(expected).hexdigest()
    object_name = f"objects/{digest}.a3m"
    assert (alignment["role"], alignment["path"], alignment["sha256"]) == (
        "a3m_A",
        object_name,
        digest,
    )
    assert (checkpoint / object_name).read_bytes() == expected
    sums = (checkpoint / "SHA256SUMS").read_bytes()
    assert sorted(sums.decode().splitlines()) == sorted(
        [
            f"{sha256(envelope).hexdigest()}  return.json",
            f"{digest}  {object_name}",
        ]
    )

    # The second process must reuse the receipts and republish their checkpoint.
    python.unlink()
    checkpoint.unlink()
    assert run_cli(tmp_path, "worker", manifest) == first
    assert (checkpoint / "return.json").read_bytes() == envelope
    assert (checkpoint / "SHA256SUMS").read_bytes() == sums
    assert (checkpoint / object_name).read_bytes() == expected

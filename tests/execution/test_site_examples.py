import json
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from protrelay.integrations.sherlock_kit import SiteProfile

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


@pytest.mark.parametrize(
    "site, partition, billed, requeue, remote_root, account",
    [
        ("sherlock", "gpu", False, False, "/scratch/users/USER/protrelay", None),
        ("marlowe", "preempt", True, True, "/scratch/m000000/USER/protrelay", "marlowe-m000000"),
    ],
)
def test_copied_site_template(
    tmp_path, monkeypatch, site, partition, billed, requeue, remote_root, account
):
    deployment = tmp_path / "deployment" / site
    shutil.copytree(EXAMPLES / "sherlock-kit" / site, deployment)
    monkeypatch.chdir(tmp_path)
    profile = SiteProfile.load(Path("deployment") / site / "profile.json")

    assert profile.site == site
    assert profile.partition == partition
    assert profile.billed is billed
    assert profile.requeue is requeue
    assert profile.kit_project == deployment
    assert profile.runtime_bindings == deployment / f"{site}-bindings.json"
    assert json.loads(profile.runtime_bindings.read_text()) == {"schema_version": 1, "bindings": {}}
    config = tomllib.loads((profile.kit_project / "sherlock-kit.toml").read_text())
    assert config["site"] == site
    assert config["project"] == "protrelay-example"
    assert config["remote_root"] == remote_root
    assert config.get("account") == account


def test_batch_script_runs_supplied_shard_without_kit(tmp_path, monkeypatch):
    manifest = tmp_path / "CPU shard.json"
    spec = {"mode": "query-only", "chains": [{"id": "A", "sequence": "AGT"}]}
    shard = {
        "schema_version": 2,
        "kind": "shard",
        "shard_id": "cpu",
        "attempt": "batch",
        "tool": "colabfold",
        "binding": {"kind": "executable", "entrypoint": sys.executable},
        "protocol": {"mode": "query-only"},
        "members": [{"member_id": "example", "spec": spec}],
        "output_dir": str(tmp_path),
        "timeout": 30,
    }
    manifest.write_text(json.dumps(shard))
    (tmp_path / "protrelay").symlink_to(Path(sys.executable).with_name("protrelay"))
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setenv("SHK", str(tmp_path / "no-such-kit"))
    subprocess.run(
        ["/bin/sh", EXAMPLES / "slurm" / "worker.sh", manifest],
        cwd=tmp_path,
        check=True,
        timeout=60,
    )
    envelope = json.loads((tmp_path / "batch" / "results.json").read_text())
    (member,) = envelope["results"]
    assert (member["member_id"], member["state"]) == ("example", "complete")
    alignment = next(a for a in member["artifacts"] if a["role"] == "a3m_A")
    assert Path(alignment["path"]).read_text() == ">query\nAGT\n"

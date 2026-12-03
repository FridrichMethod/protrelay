"""Run the published query-only example with the installed CPU interpreter."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

from protrelay.contracts import file_digest


def test_readme_query_only_example(tmp_path):
    example = Path(__file__).resolve().parents[2] / "examples" / "query_only.py"
    script = shutil.copy(example, tmp_path)
    subprocess.run([sys.executable, "-I", script], cwd=tmp_path, check=True, timeout=90)
    output = tmp_path / "query-only-output" / "example-1" / "results.json"
    envelope = json.loads(output.read_text())
    assert (envelope["kind"], envelope["schema_version"]) == ("worker_result", 2)
    (result,) = envelope["results"]
    assert (result["member_id"], result["state"]) == ("two-chains", "complete")
    artifacts = {artifact["role"]: artifact for artifact in result["artifacts"]}
    for chain, sequence in {"A": "AGT", "B": "SEP"}.items():
        artifact = artifacts[f"a3m_{chain}"]
        path = Path(artifact["path"])
        assert path.read_bytes() == f">query\n{sequence}\n".encode()
        assert file_digest(path) == artifact["sha256"]

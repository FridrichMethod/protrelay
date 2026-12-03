"""Write a local worker request and generate one query-only A3M per chain."""

import json
import sys
from pathlib import Path

from protrelay.execution import run_worker


def main():
    output = Path.cwd() / "query-only-output"
    output.mkdir(exist_ok=True)
    request = {
        "kind": "shard",
        "schema_version": 2,
        "shard_id": "two-query-alignments",
        "attempt": "example-1",
        "tool": "colabfold",
        "binding": {"kind": "executable", "entrypoint": sys.executable},
        "protocol": {"mode": "query-only"},
        "members": [
            {
                "member_id": "two-chains",
                "spec": {
                    "mode": "query-only",
                    "chains": [
                        {"id": "A", "sequence": "AGT"},
                        {"id": "B", "sequence": "SEP"},
                    ],
                },
            }
        ],
        "timeout": 60,
        "output_dir": str(output),
    }
    manifest = output / "shard.json"
    manifest.write_text(json.dumps(request, indent=2) + "\n")
    result = run_worker(manifest)["results"][0]
    print(output / "example-1" / "results.json")
    if result["state"] != "complete":
        raise SystemExit(result["metadata"])


if __name__ == "__main__":
    main()

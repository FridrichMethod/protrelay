"""Render an offline Kit request against a packaged or user-supplied site profile."""

import argparse
import json
import tempfile
from pathlib import Path

from . import KitClient, SiteProfile, Submission, render_worker_script


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["dry-run"])
    parser.add_argument("profile", help="sherlock, marlowe, or a profile.json path")
    parser.add_argument("--shk", required=True)
    parser.add_argument("--project-dir", type=Path)
    parser.add_argument("--worker", default="/group/protrelay/bin/protrelay")
    options = parser.parse_args(argv)
    if options.profile in {"sherlock", "marlowe"}:
        profile = SiteProfile.example(options.profile, project_dir=options.project_dir)
    else:
        profile = SiteProfile.load(
            Path(options.profile), project_dir=options.project_dir
        )
    with tempfile.TemporaryDirectory() as temp:
        script = Path(temp) / "worker.sh"
        script.write_text(
            render_worker_script(options.worker, ["/scratch/example/shard.json"])
        )
        client = KitClient(profile, options.shk)
        job = Submission(script, minutes=15, cpus=4, gpus=1, memory="8G")
        print(json.dumps(client.dry_run("worker-fixture", job), indent=2))


if __name__ == "__main__":
    main()

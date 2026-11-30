"""Render an offline Kit request with a project-owned site profile."""

import argparse
import json
import tempfile
from pathlib import Path

from . import KitClient, KitError, SiteProfile, Submission, render_worker_script


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("command", choices=["dry-run"])
    parser.add_argument("profile", help="Path to the consumer project's profile.json")
    parser.add_argument("--shk", required=True)
    parser.add_argument("--project-dir", type=Path)
    parser.add_argument("--worker", default="/group/protrelay/bin/protrelay")
    options = parser.parse_args(argv)
    try:
        if options.profile in {"sherlock", "marlowe"}:
            SiteProfile.example(options.profile)
        profile = SiteProfile.load(
            Path(options.profile), project_dir=options.project_dir
        )
        client = KitClient(profile, options.shk)
        with tempfile.TemporaryDirectory() as temp:
            script = Path(temp) / "worker.sh"
            script.write_text(
                render_worker_script(options.worker, ["/scratch/example/shard.json"])
            )
            job = Submission(script, minutes=15, cpus=4, gpus=1, memory="8G")
            print(json.dumps(client.dry_run("worker-fixture", job), indent=2))
    except (KitError, OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

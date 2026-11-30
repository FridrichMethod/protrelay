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
    parser.add_argument(
        "--array-count",
        type=int,
        default=1,
        help="Number of workers in this offline fixture (1-1000)",
    )
    parser.add_argument(
        "--after-ok",
        action="extend",
        nargs="+",
        default=[],
        metavar="JOBID",
        help="Wait for successful jobs or individual array elements; repeatable",
    )
    parser.add_argument(
        "--after-corr",
        "--aftercorr",
        action="extend",
        nargs="+",
        default=[],
        metavar="JOBID",
        help="Wait for matching upstream array indices; repeatable",
    )
    options = parser.parse_args(argv)
    if not 1 <= options.array_count <= 1000:
        parser.error("--array-count must be between 1 and 1000")
    try:
        if options.profile in {"sherlock", "marlowe"}:
            SiteProfile.example(options.profile)
        profile = SiteProfile.load(Path(options.profile), project_dir=options.project_dir)
        client = KitClient(profile, options.shk)
        with tempfile.TemporaryDirectory() as temp:
            script = Path(temp) / "worker.sh"
            manifests = ["/scratch/example/shard.json"]
            if options.array_count > 1:
                manifests = [f"/scratch/example/shard-{i}.json" for i in range(options.array_count)]
            script.write_text(render_worker_script(options.worker, manifests))
            job = Submission(
                script,
                minutes=15,
                cpus=4,
                gpus=1,
                memory="8G",
                count=options.array_count,
                after_ok=tuple(options.after_ok),
                after_corr=tuple(options.after_corr),
            )
            print(json.dumps(client.dry_run("worker-fixture", job), indent=2))
    except (KitError, OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

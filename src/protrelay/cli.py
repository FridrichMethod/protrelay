"""Command line entry points for installed native workflows."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from .contracts import NativeInvocation
from .revisions import UnregisteredRevision
from .tools import TOOLS, adapter


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in ("sherlock-kit", "slurm"):
        from .integrations.sherlock_kit.__main__ import main as kit_cli

        return kit_cli(argv[1:], prog=f"protrelay {argv[0]}")

    parser = argparse.ArgumentParser(prog="protrelay", description=__doc__)
    parser.add_argument("--version", action="version", version=version("protrelay"))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("tools", help="List installed native adapters and model variants")
    commands.add_parser(
        "sherlock-kit", aliases=["slurm"], help="Plan a Slurm array through a bound Kit executable"
    )
    worker = commands.add_parser("worker", help="Run a finite shard on this host")
    worker.add_argument("shard", type=Path)
    preflight = commands.add_parser(
        "preflight",
        help="Report diagnosable shard errors before submission without reading input files",
    )
    preflight.add_argument("shard", type=Path)
    preflight.add_argument("--binding", type=Path, help="Optional binding document (JSON)")
    prepare = commands.add_parser("prepare", help="Materialize one native request from JSON")
    prepare.add_argument("tool", choices=TOOLS)
    prepare.add_argument("spec", type=Path)
    prepare.add_argument("--workdir", required=True, type=Path)
    collect = commands.add_parser("collect", help="Read an invocation's native outputs")
    collect.add_argument("tool", choices=TOOLS)
    collect.add_argument("invocation", type=Path)
    collect.add_argument("--member", required=True)
    install = commands.add_parser(
        "install", help="Display an installation recipe or build a locked runtime"
    )
    install.add_argument("tool", choices=TOOLS)
    install.add_argument(
        "--profile",
        default="local-blackwell",
        help="Locked environment profile to build with --apply (default: %(default)s). The "
        "source checkout must be at a registered revision that declares it; "
        "'protrelay install TOOL' lists the registered revisions and their profiles",
    )
    install.add_argument("--source", type=Path)
    install.add_argument("--destination", type=Path)
    install.add_argument(
        "--apply", action="store_true", help="Install packages in a fresh destination"
    )
    args = parser.parse_args(argv)
    if args.command == "tools":
        result = [{"name": name, "module": module} for name, module in TOOLS.items()]
    elif args.command == "worker":
        from .execution import run_worker

        result = run_worker(args.shard)
    elif args.command == "preflight":
        from .execution import preflight as run_preflight

        binding = json.loads(args.binding.read_text()) if args.binding else None
        found = run_preflight(json.loads(args.shard.read_text()), binding)
        print(json.dumps([asdict(d) for d in found], indent=2, allow_nan=False))
        return 1 if any(d.severity == "error" for d in found) else 0
    elif args.command == "prepare":
        result = asdict(
            adapter(args.tool).prepare(json.loads(args.spec.read_text()), args.workdir.resolve())
        )
    elif args.command == "collect":
        invocation = NativeInvocation(**json.loads(args.invocation.read_text()))
        if invocation.tool != args.tool:
            parser.error("Invocation and adapter identify different tools")
        result = asdict(adapter(args.tool).collect(invocation, args.member))
    else:
        from .provision import install_plan, install_runtime

        if args.apply:
            if not args.source or not args.destination:
                parser.error("--apply requires --source and --destination")
            profiles = install_plan(args.tool)["locked_profiles"]
            if not profiles:
                parser.error(f"Use the upstream installation recipe for {args.tool}")
            if args.profile not in profiles:
                parser.error(
                    f"{args.tool} has no locked profile {args.profile!r}; "
                    f"locked profiles: {', '.join(profiles)}"
                )
            try:
                result = install_runtime(args.tool, args.profile, args.source, args.destination)
            except UnregisteredRevision as error:
                parser.error(str(error))
        else:
            result = install_plan(args.tool)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    sys.exit(main())

"""Command line entry points for installed native workflows."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from .contracts import NativeInvocation, WireError, wire
from .revisions import UnregisteredRevision
from .tools import TOOLS, adapter


def _cannot_read(name: str, path: Path, error: OSError):
    """The one line that ends a command whose ``name`` file cannot be opened."""
    return SystemExit(f"protrelay: cannot read the {name} file {path}: {error.strerror or error}")


def _not_valid(name: str, path: Path, error: WireError):
    """The one line that ends a command whose ``name`` file the strict wire loader refuses."""
    return SystemExit(
        f"protrelay: the {name} file {path} is not valid: {' '.join(str(error).split())}"
    )


def _read(path: Path, name: str):
    """Parse a JSON file the command takes; a repeated member is an error, not its last value.

    Bytes that are no text are the located ``WireError`` that any other text that is not JSON
    is, and a file that cannot be read ends the command with one line and status 1.
    """
    try:
        text = path.read_text()
    except UnicodeDecodeError as error:
        raise WireError(
            name, None, "<document>", f"not JSON: undecodable bytes ({error.reason})"
        ) from None
    except OSError as error:
        raise _cannot_read(name, path, error) from None
    return wire.parse(text, name)


def _read_or_stop(path: Path, name: str):
    """``_read`` for a command that has no report to put the refusal in: one line, status 1."""
    try:
        return _read(path, name)
    except WireError as error:
        raise _not_valid(name, path, error) from None


def _unreadable(error: WireError):
    """The preflight report for a shard or binding file the strict parser refuses."""
    from .execution.alignment import ERROR, INFO, Diagnostic
    from .execution.preflight import NOT_CHECKED

    if error.kind == "shard":
        found = [Diagnostic("schema", ERROR, "shard", f"Invalid shard: WireError: {error}")]
    else:
        message = f"Invalid {error.kind} document: WireError: {error}"
        found = [Diagnostic("binding", ERROR, "binding", message)]
    return found + [Diagnostic("not_checked", INFO, name, text) for name, text in NOT_CHECKED]


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "sherlock-kit":
        from .integrations.sherlock_kit.__main__ import main as kit_cli

        return kit_cli(argv[1:], prog="protrelay sherlock-kit")

    parser = argparse.ArgumentParser(prog="protrelay", description=__doc__)
    parser.add_argument("--version", action="version", version=version("protrelay"))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("tools", help="List installed native adapters and model variants")
    commands.add_parser(
        "sherlock-kit", help="Plan a Slurm array through a bound Kit executable"
    )
    worker = commands.add_parser("worker", help="Run a finite shard on this host")
    worker.add_argument("shard", type=Path)
    preflight = commands.add_parser(
        "preflight",
        help="Check the shard, binding and locally available scientific documents before submission",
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
        from .execution.worker import read_shard, run_shard

        try:
            shard = read_shard(args.shard)
        except WireError as error:
            raise _not_valid("shard", args.shard, error) from None
        except OSError as error:
            raise _cannot_read("shard", args.shard, error) from None
        result = run_shard(shard, args.shard.parent)
    elif args.command == "preflight":
        from .execution import preflight as run_preflight

        try:
            shard = _read(args.shard, "shard")
            binding = _read(args.binding, "binding") if args.binding else None
        except WireError as error:
            found = _unreadable(error)
        else:
            found = run_preflight(shard, binding)
        print(json.dumps([asdict(d) for d in found], indent=2, allow_nan=False))
        return 1 if any(d.severity == "error" for d in found) else 0
    elif args.command == "prepare":
        spec = _read_or_stop(args.spec, "spec")
        try:
            result = asdict(adapter(args.tool).prepare(spec, args.workdir.resolve()))
        except ValueError as error:
            parser.error(str(error))
    elif args.command == "collect":
        invocation = NativeInvocation(**_read_or_stop(args.invocation, "invocation"))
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

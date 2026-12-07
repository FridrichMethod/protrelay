"""Command line entry points for installed native workflows."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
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


_CONTAINER_IDENTITY = {
    "label": ("--label", "PROTRELAY_CONTAINER_LABEL", "label"),
    "image_sha256": ("--image-sha256", "PROTRELAY_CONTAINER_IMAGE", "image digest"),
    "gpu_model": ("--gpu-model", "PROTRELAY_CONTAINER_GPU_MODEL", "GPU model"),
}


def _container_arguments(commands) -> None:
    """Add `protrelay container` with the actions launchers, mirror, kernel-seed, build-script,
    receipt, controller-script and bundle-script."""
    container = commands.add_parser(
        "container",
        help="Render container launchers, mirror scripts, image, controller and bundle builds; "
        "export kernel seeds; write image receipts",
    )
    actions = container.add_subparsers(dest="action", required=True)
    launchers = actions.add_parser(
        "launchers", help="Write the protrelay, python and shk launchers of one label"
    )
    launchers.add_argument("profile", type=Path, help="Runtime profile with a deployment")
    launchers.add_argument("label")
    launchers.add_argument("--output", required=True, type=Path, help="Launcher directory")
    launchers.add_argument("--mirror", help="Absolute campaign mirror read before the sources")
    mirror = actions.add_parser(
        "mirror", help="Write the scripts that fill and remove a campaign mirror"
    )
    mirror.add_argument("profile", type=Path, help="Runtime profile with a deployment")
    mirror.add_argument("labels", nargs="+", metavar="LABEL")
    mirror.add_argument("--mirror", required=True, help="Absolute mirror directory on the site")
    mirror.add_argument(
        "--output", required=True, type=Path, help="Directory for fill.sh and remove.sh"
    )
    seed = actions.add_parser("kernel-seed", help="Export a kernel seed archive from a job cache")
    seed.add_argument("cache", type=Path, help="Host side of the job's /cache directory")
    seed.add_argument("--output", required=True, type=Path, help="Seed archive to write")
    for flag, variable, _ in _CONTAINER_IDENTITY.values():
        seed.add_argument(flag, help=f"Default: ${variable}, set by a launcher")
    seed.add_argument(
        "--include",
        nargs="+",
        default=["home"],
        metavar="PATH",
        help="Paths relative to the cache to archive (default: home)",
    )
    build = actions.add_parser(
        "build-script", help="Write the bash script that builds the tool image of one label"
    )
    build.add_argument("label")
    build.add_argument(
        "--resolution",
        required=True,
        metavar="LOCATION",
        help="Frozen resolution directory, or the http(s) URL of its resolution.json",
    )
    build.add_argument(
        "--resolution-sha256", required=True, metavar="HEX", help="sha256 of resolution.json"
    )
    build.add_argument("--base", required=True, type=Path, help="Base image file")
    build.add_argument("--base-sha256", required=True, metavar="HEX", help="sha256 of --base")
    build.add_argument(
        "--protrelay-wheel",
        required=True,
        type=Path,
        help="ProtRelay wheel installed into the build environment",
    )
    build.add_argument(
        "--store", required=True, type=Path, help="Source root that receives the image"
    )
    build.add_argument(
        "--work", required=True, type=Path, help="Directory that receives every build write"
    )
    build.add_argument("--output", required=True, type=Path, help="Build script to write")
    build.add_argument(
        "--prebuild",
        type=Path,
        help="Bash file run in the sandbox after the install, with the prefix's bin on PATH",
    )
    build.add_argument("--apptainer", default="apptainer", help="Apptainer executable")
    build.add_argument("--mksquashfs", default="mksquashfs", help="mksquashfs executable")
    receipt = actions.add_parser(
        "receipt", help="Write the receipt of a tool installation inside an image build"
    )
    receipt.add_argument("label")
    receipt.add_argument(
        "--root", required=True, type=Path, help="The tool's directory, /opt/protrelay/<dir>"
    )
    receipt.add_argument(
        "--base-sha256", required=True, metavar="HEX", help="sha256 of the base image"
    )
    receipt.add_argument(
        "--resolution-location",
        required=True,
        metavar="TEXT",
        help="Where the resolution was read from, as recorded in the receipt",
    )
    receipt.add_argument("--output", required=True, type=Path, help="Receipt file to write")
    controller = actions.add_parser(
        "controller-script",
        help="Write the bash script that builds the controller of a repository at its HEAD",
    )
    controller.add_argument(
        "profile", type=Path, help="Runtime profile whose controller.inputs name the input paths"
    )
    controller.add_argument("repo", type=Path, help="Clean git checkout of the repository")
    controller.add_argument("--base", required=True, type=Path, help="Base image file")
    controller.add_argument("--base-sha256", required=True, metavar="HEX", help="sha256 of --base")
    controller.add_argument(
        "--store", required=True, type=Path, help="Source root that receives the controller"
    )
    controller.add_argument(
        "--work", required=True, type=Path, help="Directory that receives every build write"
    )
    controller.add_argument("--output", required=True, type=Path, help="Build script to write")
    controller.add_argument("--apptainer", default="apptainer", help="Apptainer executable")
    controller.add_argument("--mksquashfs", default="mksquashfs", help="mksquashfs executable")
    bundle = actions.add_parser(
        "bundle-script",
        help="Write the bash script that builds the asset bundle of labels that share a directory",
    )
    bundle.add_argument(
        "profile", type=Path, help="Runtime profile whose bindings name the asset records"
    )
    bundle.add_argument(
        "labels",
        nargs="+",
        metavar="LABEL",
        help="Binding of a ProtRelay label, or another binding of the same tool",
    )
    bundle.add_argument(
        "--source", required=True, type=Path, help="Directory laid out as /assets/<dir> shows it"
    )
    bundle.add_argument(
        "--set", required=True, dest="set_name", metavar="NAME", help="Name of the set of files"
    )
    bundle.add_argument("--store", required=True, type=Path, help="Source root that receives it")
    bundle.add_argument(
        "--work", required=True, type=Path, help="Directory that receives every build write"
    )
    bundle.add_argument("--output", required=True, type=Path, help="Build script to write")
    bundle.add_argument("--mksquashfs", default="mksquashfs", help="mksquashfs executable")
    bundle.add_argument("--unsquashfs", default="unsquashfs", help="unsquashfs executable")


def _container_stop(message: str):
    """The one line and status 2 that end a `container` command the input refuses."""
    print(f"protrelay: {message}", file=sys.stderr)
    return SystemExit(2)


def _container_deployment(profile: Path):
    from .runtime.deployment import Deployment

    deployment = Deployment.load(profile)
    if deployment is None:
        raise ValueError(f"the profile {profile} has no container deployment")
    return deployment


def _container(args) -> dict:
    """Run one `container` action; a refused input is a ValueError or OSError."""
    if args.action == "launchers":
        from .runtime.launcher import write_launchers

        deployment = _container_deployment(args.profile)
        paths = write_launchers(deployment, args.label, args.output.absolute(), mirror=args.mirror)
        return {
            "label": args.label,
            "launchers": {entry: str(path) for entry, path in paths.items()},
        }
    if args.action == "mirror":
        from .runtime.deployment import _write_executable
        from .runtime.launcher import mirror_objects, render_mirror_fill, render_mirror_remove

        deployment = _container_deployment(args.profile)
        objects = mirror_objects(deployment, args.labels)
        scripts = {
            "fill": render_mirror_fill(deployment, args.labels, args.mirror),
            "remove": render_mirror_remove(deployment, args.labels, args.mirror),
        }
        directory = args.output.absolute()
        directory.mkdir(parents=True, exist_ok=True)
        result = {}
        for name, text in scripts.items():
            path = directory / f"{name}.sh"
            _write_executable(path, text)
            result[name] = str(path)
        return {**result, "objects": len(objects), "bytes": sum(obj.size for obj in objects)}
    if args.action == "build-script":
        from . import revisions
        from .provision import BACKENDS, stage_resolution, validate_resolution
        from .runtime.deployment import _write_executable
        from .runtime.image import render_build_script
        from .tools import package_name

        label = args.label
        if label not in BACKENDS:
            raise ValueError(f"No resolution build is registered for {label!r}")
        with tempfile.TemporaryDirectory(prefix="protrelay-resolution-") as staging:
            staged = stage_resolution(args.resolution, args.resolution_sha256, Path(staging))
            record = validate_resolution(label, staged)
        if args.prebuild is None and record["policy"].get("requires_prebuild"):
            raise ValueError(
                f"The {label} resolution {record['profile']!r} records policy.requires_prebuild; "
                "pass a prebuild file (--prebuild)"
            )
        revision = revisions.lock(label).select(record["source_sha"])
        if not revision.source_url:
            raise ValueError(f"Revision {revision.id} of {label} states no source.url")
        text = render_build_script(
            label,
            directory=package_name(label).replace("_", "-"),
            revision_id=revision.id,
            source_url=revision.source_url,
            source_sha=revision.sha,
            profile=record["profile"],
            module=BACKENDS[label].module,
            resolution=args.resolution,
            resolution_sha256=args.resolution_sha256,
            base=str(args.base.absolute()),
            base_sha256=args.base_sha256,
            protrelay_wheel=str(args.protrelay_wheel.absolute()),
            store=str(args.store.absolute()),
            work=str(args.work.absolute()),
            apptainer=args.apptainer,
            mksquashfs=args.mksquashfs,
            prebuild=None if args.prebuild is None else str(args.prebuild.absolute()),
        )
        output = args.output.absolute()
        output.parent.mkdir(parents=True, exist_ok=True)
        _write_executable(output, text)
        return {"label": args.label, "script": str(output)}
    if args.action == "receipt":
        from . import revisions
        from .runtime.image import write_receipt

        lock = revisions.lock(args.label)
        return write_receipt(
            args.label,
            args.root,
            revision_ids={} if lock is None else {r.sha: r.id for r in lock.revisions},
            base_sha256=args.base_sha256,
            resolution_location=args.resolution_location,
            output=args.output,
        )
    if args.action == "controller-script":
        from .runtime.controller import _controller, _render
        from .runtime.deployment import _write_executable

        controller = _controller(args.profile, str(args.repo.absolute()))
        text = _render(
            controller,
            base=str(args.base.absolute()),
            base_sha256=args.base_sha256,
            store=str(args.store.absolute()),
            work=str(args.work.absolute()),
            apptainer=args.apptainer,
            mksquashfs=args.mksquashfs,
        )
        output = args.output.absolute()
        output.parent.mkdir(parents=True, exist_ok=True)
        _write_executable(output, text)
        return {"name": controller["name"], "id": controller["id"], "script": str(output)}
    if args.action == "bundle-script":
        from .runtime.bundle import render_bundle_script
        from .runtime.deployment import _write_executable
        from .tools import package_name

        # A name that is no ProtRelay label is another binding of the labels' tool.
        directories = {
            package_name(label).replace("_", "-") for label in args.labels if label in TOOLS
        }
        if not directories:
            raise ValueError(f"A bundle needs a ProtRelay label among {', '.join(args.labels)}")
        if len(directories) != 1:
            raise ValueError(
                f"A bundle serves one directory; the labels {', '.join(args.labels)} use "
                f"{', '.join(sorted(directories))}"
            )
        (directory,) = directories
        text = render_bundle_script(
            args.profile,
            args.labels,
            directory=directory,
            set_name=args.set_name,
            source=str(args.source.absolute()),
            store=str(args.store.absolute()),
            work=str(args.work.absolute()),
            mksquashfs=args.mksquashfs,
            unsquashfs=args.unsquashfs,
        )
        output = args.output.absolute()
        output.parent.mkdir(parents=True, exist_ok=True)
        _write_executable(output, text)
        return {"labels": args.labels, "directory": directory, "script": str(output)}
    from .runtime.seeds import export_seed

    identity = {}
    for key, (flag, variable, name) in _CONTAINER_IDENTITY.items():
        value = getattr(args, key)
        if value is None:
            value = os.environ.get(variable)
        if not value:
            raise _container_stop(f"kernel-seed needs a {name}: pass {flag} or set {variable}")
        identity[key] = value
    return export_seed(args.cache, args.output, include=args.include, **identity)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "sherlock-kit":
        from .integrations.sherlock_kit.__main__ import main as kit_cli

        return kit_cli(argv[1:], prog="protrelay sherlock-kit")

    parser = argparse.ArgumentParser(prog="protrelay", description=__doc__)
    parser.add_argument("--version", action="version", version=version("protrelay"))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("tools", help="List installed native adapters and model variants")
    commands.add_parser("sherlock-kit", help="Plan a Slurm array through a bound Kit executable")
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
        "--resolution",
        metavar="LOCATION",
        help="Frozen resolution to build with --apply: a directory holding resolution.json, "
        "requirements.txt and conda-explicit.txt, or the http(s) URL of a resolution.json whose "
        "sibling files share its base URL. It must be resolved for the source checkout, which "
        "must be at a registered revision; 'protrelay install TOOL' lists them",
    )
    install.add_argument(
        "--resolution-sha256",
        metavar="HEX",
        help="sha256 of resolution.json; required for a URL, checked when given for a directory",
    )
    install.add_argument("--source", type=Path)
    install.add_argument("--destination", type=Path)
    install.add_argument(
        "--conda",
        metavar="EXECUTABLE",
        default="conda",
        help="Executable that creates the prefix from conda-explicit.txt with --apply, such as "
        "micromamba (default: conda)",
    )
    install.add_argument(
        "--apply",
        action="store_true",
        help="Build, or resume, the locked environment at --destination",
    )
    _container_arguments(commands)
    args = parser.parse_args(argv)
    if args.command == "container":
        try:
            result = _container(args)
        except (ValueError, OSError) as error:
            raise _container_stop(str(error)) from None
    elif args.command == "tools":
        result = [{"name": name, "module": module} for name, module in TOOLS.items()]
    elif args.command == "worker":
        from .execution.worker import members_of, read_shard, run_shard

        try:
            shard = read_shard(args.shard)
            members_of(shard)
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
        from .provision import BACKENDS, install_plan, install_runtime

        if args.apply:
            if not (args.resolution and args.source and args.destination):
                parser.error("--apply requires --resolution, --source and --destination")
            if args.tool not in BACKENDS:
                parser.error(f"Use the upstream installation recipe for {args.tool}")
            digest = args.resolution_sha256
            if digest is not None and re.fullmatch(r"[0-9a-f]{64}", digest) is None:
                parser.error("--resolution-sha256 must be 64 lowercase hex digits")
            if "://" in args.resolution and digest is None:
                parser.error("A --resolution URL requires --resolution-sha256")
            try:
                result = install_runtime(
                    args.tool,
                    args.resolution,
                    args.source,
                    args.destination,
                    digest,
                    conda=args.conda,
                )
            except UnregisteredRevision as error:
                parser.error(str(error))
            except (ValueError, OSError) as error:
                raise SystemExit(f"protrelay: cannot install {args.tool}: {error}") from None
            except subprocess.CalledProcessError as error:
                command = " ".join(str(part) for part in error.cmd[:2])
                raise SystemExit(
                    f"protrelay: cannot install {args.tool}: {command} exited with status "
                    f"{error.returncode}"
                ) from None
        else:
            result = install_plan(args.tool)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    sys.exit(main())

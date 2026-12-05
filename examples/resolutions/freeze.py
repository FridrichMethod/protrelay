"""Freeze a resolution of one tool label from a clean, registered source checkout.

    python examples/resolutions/freeze.py LABEL --source DIR --profile cuda12 --python 3.12 \\
        --conda-explicit FILE --output examples/resolutions/LABEL/REVISION_ID/cuda12 \\
        [--platform x86_64-manylinux_2_28] [--torch-backend cu128] [--extra NAME] \\
        [--constraint SPEC ...] [--requirement SPEC ...] [--override NAME==VERSION ...] \\
        [--exclude NAME ...] [--requires-prebuild] [--uv uv]

The script runs ``uv pip compile`` with ``--generate-hashes`` on the checkout's project file
(``requirements.txt`` for a tool without one), in a scratch directory where ``upstream`` links
to the checkout, ``requirements.in`` holds the ``--requirement`` specifications and
``constraints.txt`` the ``--constraint`` ones. With ``--override`` or ``--exclude`` it also writes
``overrides.txt`` (the pins, then one line per excluded name whose marker never holds) and passes
it as ``--override``. ``--requires-prebuild`` is only recorded, as
``policy.requires_prebuild``. A printed line ``NAME @ git+URL@SHA`` becomes
a ``git_sources`` entry; every other package line must carry a hash. ``requirements.txt``, a
copy of the Conda explicit file and ``resolution.json`` must pass
``protrelay.provision.validate_resolution`` in the scratch directory; only then does the output
directory receive them. It uses the standard library and ``protrelay`` only.
"""

from __future__ import annotations

import argparse
import json
import posixpath
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
from pathlib import Path

from protrelay import provision, revisions
from protrelay.contracts import file_digest

DEFAULT_PLATFORM = "x86_64-manylinux_2_28"
# An override pins one package: it replaces every requirement on that package.
OVERRIDE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*==[A-Za-z0-9][A-Za-z0-9._!+-]*")
# An excluded requirement names one package.
EXCLUDE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
# A requirement uv prints for a package installed from a Git commit.
GIT_LINE = re.compile(r"([A-Za-z0-9_.-]+) @ git\+(https://[^\s@]+)@([0-9a-f]{40})")


def conda_packages(path: Path) -> list[dict]:
    """One ``{"name", "version", "url", "sha256"}`` per package of a Conda explicit file.

    Refuses a file that ``validate_conda_explicit`` refuses (a duplicate line among them), a
    package name listed twice, and a file without every package of ``provision.CONDA_TOOLS``.
    """
    packages = []
    for url, sha256 in provision.validate_conda_explicit(path):
        name = provision.conda_package_name(url)
        filename = posixpath.basename(urllib.parse.urlsplit(url).path)
        stem = filename.removesuffix(".conda").removesuffix(".tar.bz2")
        version = stem.rsplit("-", 2)[1]
        if name in {p["name"] for p in packages}:
            raise ValueError(f"{path} names {name} twice")
        packages.append({"name": name, "version": version, "url": url, "sha256": sha256})
    missing = sorted(set(provision.CONDA_TOOLS) - {p["name"] for p in packages})
    if missing:
        raise ValueError(f"{path} must provide {', '.join(missing)}")
    return packages


def split_git_sources(text: str) -> tuple[str, list[dict]]:
    """Move the Git lines of compiled requirements to ``git_sources``.

    Returns the requirements text without those lines (and their ``# via`` comments) and the
    entries ordered by name. Refuses any other package line that carries no hash.
    """
    kept, sources = [], []
    after_git = False
    for line in text.splitlines():
        stripped = line.strip()
        if after_git and stripped.startswith("#") and line[:1].isspace():
            continue
        after_git = False
        match = GIT_LINE.fullmatch(stripped)
        if match:
            sources.append({"name": match[1], "url": match[2], "sha": match[3]})
            after_git = True
            continue
        kept.append(line)
    lines = [line.strip() for line in kept if line.strip() and not line.strip().startswith("#")]
    for chunk in "\n".join(lines).replace("\\\n", " ").splitlines():
        if "--hash=sha256:" not in chunk:
            raise ValueError(f"uv pip compile printed a package line without a hash: {chunk}")
    return "\n".join(kept) + "\n", sorted(sources, key=lambda entry: entry["name"])


def run(command: list[str], cwd: Path) -> str:
    """Run ``command`` in ``cwd`` and return its standard output."""
    result = subprocess.run(command, cwd=cwd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        reason = (result.stderr.strip().splitlines() or [""])[-1]
        raise ValueError(f"{' '.join(command)} exited with status {result.returncode}: {reason}")
    return result.stdout


def freeze(arguments: argparse.Namespace) -> dict:
    """Write the resolution that ``arguments`` describe and return its ``resolution.json``."""
    label, profile, output = arguments.label, arguments.profile, Path(arguments.output)
    if label not in provision.BACKENDS:
        raise ValueError(f"{label!r} is not a key of provision.BACKENDS")
    backend = provision.BACKENDS[label]
    identity = provision.source_identity(Path(arguments.source), backend.project)
    revision = revisions.lock(label).select(identity["source_sha"])
    expected = (label, revision.id, profile)
    if output.parts[-3:] != expected:
        raise ValueError(
            f"--output {output} must end in {'/'.join(expected)}: the label, the registered "
            f"id of the checkout's HEAD and the profile"
        )
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"--output {output} already holds files; remove them to freeze again")
    explicit = Path(arguments.conda_explicit)
    packages_of_conda = conda_packages(explicit)
    if backend.project is None and arguments.extra is not None:
        raise ValueError(f"{label} has no project file, so --extra cannot select an extra")
    for override in arguments.override:
        if OVERRIDE.fullmatch(override) is None:
            raise ValueError(f"--override {override!r} must be NAME==VERSION")
    for excluded in arguments.exclude:
        if EXCLUDE.fullmatch(excluded) is None:
            raise ValueError(f"--exclude {excluded!r} must be a package name")
    exclusions = [provision.exclusion_override(name) for name in arguments.exclude]
    overrides = [*arguments.override, *exclusions]

    project = "requirements.txt" if backend.project is None else backend.project
    command = [
        "pip",
        "compile",
        f"upstream/{project}",
        "requirements.in",
        "--constraint",
        "constraints.txt",
        "--python-version",
        arguments.python,
        "--python-platform",
        arguments.platform,
        "--generate-hashes",
    ]
    if arguments.torch_backend is not None:
        command += ["--torch-backend", arguments.torch_backend]
    if arguments.extra is not None:
        command += ["--extra", arguments.extra]
    if overrides:
        command += ["--override", "overrides.txt"]
    with tempfile.TemporaryDirectory(prefix="protrelay-freeze-") as scratch:
        work = Path(scratch)
        (work / "upstream").symlink_to(Path(arguments.source).resolve(), target_is_directory=True)
        (work / "requirements.in").write_text("".join(f"{r}\n" for r in arguments.requirement))
        (work / "constraints.txt").write_text("".join(f"{c}\n" for c in arguments.constraint))
        if overrides:
            (work / "overrides.txt").write_text("".join(f"{o}\n" for o in overrides))
        version = run([arguments.uv, "--version"], work).strip()
        requirements, git_sources = split_git_sources(run([arguments.uv, *command], work))
        staged = work / "requirements.txt"
        staged.write_text(requirements)
        packages = provision.validate_requirements(staged)
        record = {
            "schema_version": provision.RESOLUTION_SCHEMA_VERSION,
            "backend": backend.name,
            "profile": profile,
            "gpu_validation": "pending",
            **identity,
            "project_file": backend.project,
            "requirements_sha256": file_digest(staged),
            "conda_explicit_sha256": file_digest(explicit),
            "packages": packages,
            "conda_packages": packages_of_conda,
            "policy": {
                "python": arguments.python,
                "platform": arguments.platform,
                "torch_backend": arguments.torch_backend,
                "extra": arguments.extra,
                "constraints": list(arguments.constraint),
                "requirements": list(arguments.requirement),
            },
            "resolver_command": ["uv", *command],
            "resolver_version": version,
        }
        if git_sources:
            record["git_sources"] = git_sources
        if arguments.override:
            record["policy"]["overrides"] = list(arguments.override)
        if arguments.exclude:
            record["policy"]["excluded_requirements"] = list(arguments.exclude)
        if arguments.requires_prebuild:
            record["policy"]["requires_prebuild"] = True
        # The three files reach --output only after validate_resolution accepts them.
        resolution = work / "resolution"
        resolution.mkdir()
        shutil.copyfile(staged, resolution / "requirements.txt")
        shutil.copyfile(explicit, resolution / "conda-explicit.txt")
        text = json.dumps(record, indent=2, sort_keys=True) + "\n"
        (resolution / "resolution.json").write_text(text, encoding="ascii")
        validated = provision.validate_resolution(label, resolution)
        output.mkdir(parents=True, exist_ok=True)
        for name in ("requirements.txt", "conda-explicit.txt", "resolution.json"):
            shutil.copyfile(resolution / name, output / name)
    return validated


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        description="Freeze a resolution of a tool label from a registered source checkout."
    )
    result.add_argument("label", help="a key of protrelay.provision.BACKENDS")
    result.add_argument("--source", required=True, help="the clean source checkout")
    result.add_argument("--profile", required=True, help="the resolution's profile, e.g. cuda12")
    result.add_argument("--python", required=True, help="the Python version, e.g. 3.12")
    result.add_argument(
        "--conda-explicit", required=True, help="conda list --explicit --sha256 of the base prefix"
    )
    result.add_argument(
        "--output", required=True, help="examples/resolutions/LABEL/REVISION_ID/PROFILE"
    )
    result.add_argument("--platform", default=DEFAULT_PLATFORM, help="uv --python-platform")
    result.add_argument("--torch-backend", help="uv --torch-backend, e.g. cu128")
    result.add_argument("--extra", help="the project extra to resolve")
    result.add_argument(
        "--constraint", action="append", default=[], help="a constraint (repeatable)"
    )
    result.add_argument(
        "--requirement", action="append", default=[], help="an extra requirement (repeatable)"
    )
    result.add_argument(
        "--override",
        action="append",
        default=[],
        help="NAME==VERSION that replaces every requirement on NAME (repeatable)",
    )
    result.add_argument(
        "--exclude",
        action="append",
        default=[],
        help="a package name whose requirements are dropped, never installed (repeatable)",
    )
    result.add_argument(
        "--requires-prebuild",
        action="store_true",
        help="record that a prebuild file must complete the installed environment",
    )
    result.add_argument("--uv", default="uv", help="the uv executable")
    return result


def main(argv: list[str] | None = None) -> int:
    """Freeze the resolution ``argv`` describes; a refusal raises ``ValueError``."""
    freeze(parser().parse_args(argv))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError) as error:
        sys.exit(f"freeze.py: {error}")

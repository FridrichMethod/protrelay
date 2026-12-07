"""Fixture evidence for asset bundle builds.

Roles are read from the portable example profile and from profiles written to a temporary
directory. The build script runs against a stub `mksquashfs` that packs a tar of the
source and a stub `unsquashfs` that unpacks it. Nothing here builds a squashfs, starts a
container or touches a GPU.
"""

import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
from importlib.resources import files
from pathlib import Path

import pytest

from protrelay.cli import main
from protrelay.runtime.bundle import bundle_roles, render_bundle_script
from protrelay.runtime.deployment import Deployment

EXAMPLE = Path(__file__).resolve().parents[2] / "examples/containers/profile.json"
HEADER = [
    "PR_LABELS",
    "PR_DIR",
    "PR_SET",
    "PR_ROLES",
    "PR_FILES",
    "PR_SOURCE",
    "PR_STORE",
    "PR_WORK",
    "PR_MKSQUASHFS",
    "PR_UNSQUASHFS",
]
RECEIPT_KEYS = {
    "schema_version",
    "labels",
    "directory",
    "set",
    "guest",
    "roles",
    "files",
    "sha256sums_sha256",
    "mksquashfs",
}

# Prints a version for -version; otherwise records its argv as one JSON line and packs the
# source as a tar with owner, group and times cleared, so the same files give the same bytes.
# As mksquashfs does, it packs a source that is a link as that link.
MKSQUASHFS_STUB = r"""
import json, os, sys, tarfile
from pathlib import Path

args = sys.argv[1:]
if args == ["-version"]:
    print(os.environ.get("STUB_VERSION", "mksquashfs version 4.6.1 (2023/03/25)"))
    print("copyright (C) 2023 Phillip Lougher")
    sys.exit(0)
with open(os.environ["STUB_LOG"], "a") as log:
    log.write(json.dumps(["mksquashfs", *args]) + "\n")
source = Path(args[0])

def clear(info):
    info.uid = info.gid = info.mtime = 0
    info.uname = info.gname = ""
    return info

with tarfile.open(args[1], "w", format=tarfile.GNU_FORMAT) as tar:
    if source.is_symlink():
        tar.add(source, arcname=source.name, recursive=False, filter=clear)
        sys.exit(0)
    for path in sorted(source.rglob("*")):
        tar.add(path, arcname=str(path.relative_to(source)), recursive=False, filter=clear)
"""

# Records its argv and unpacks the tar into the -d directory; STUB_CORRUPT names a file whose
# unpacked bytes it changes.
UNSQUASHFS_STUB = r"""
import json, os, sys, tarfile
from pathlib import Path

args = sys.argv[1:]
with open(os.environ["STUB_LOG"], "a") as log:
    log.write(json.dumps(["unsquashfs", *args]) + "\n")
destination = Path(args[args.index("-d") + 1])
with tarfile.open(args[-1]) as tar:
    tar.extractall(destination, filter="fully_trusted")
if os.environ.get("STUB_CORRUPT"):
    (destination / os.environ["STUB_CORRUPT"]).write_bytes(b"changed\n")
"""

# The files of the source tree of a build and the roles of the opendde binding among them.
SOURCE_FILES = {
    "checkpoint/opendde.pt": b"weights\n",
    "common/components.cif": b"data_components\n",
    "common/components.cif.rdkit_mol.pkl": b"pickle\n",
    "common/notes with space.txt": b"not a role\n",
}
ROLES = {
    "checkpoint": "checkpoint/opendde.pt",
    "ccd_components_file": "common/components.cif",
    "ccd_components_rdkit_mol_file": "common/components.cif.rdkit_mol.pkl",
}

# Stands in for `nproc`: the number of processors the allocation grants the script.
PROCESSORS = "3"


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def record(path: str, sha: str = "4" * 64, size: int = 1) -> dict:
    return {"path": path, "sha256": sha, "size": size}


def write_profile(tmp_path: Path, bindings: dict) -> Path:
    """Write the portable example profile with `bindings` beside its own."""
    payload = json.loads(EXAMPLE.read_text())
    payload["bindings"].update(
        {
            label: {
                "kind": "conda",
                "prefix": "/opt/protrelay/x/env/prefix",
                "entrypoint": "python",
            }
            | ({"assets": assets} if assets is not None else {})
            for label, assets in bindings.items()
        }
    )
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(payload))
    return path


def render(profile: Path = EXAMPLE, labels=("opendde",), **changes) -> str:
    arguments = {
        "directory": "opendde",
        "set_name": "v1",
        "source": "/site/assets/opendde",
        "store": "/store",
        "work": "/work",
        **changes,
    }
    return render_bundle_script(profile, list(labels), **arguments)


def header(text: str) -> dict[str, str]:
    """Return the PR_* assignments of a rendered script, in order, unquoted."""
    assert text.startswith("#!/bin/bash\nset -euo pipefail\n")
    values = {}
    for token in shlex.split(text.split("\n# shellcheck", 1)[0], comments=True)[3:]:
        name, _, value = token.partition("=")
        values[name] = value
    return values


def test_roles_are_the_records_of_the_example_profile():
    assert bundle_roles(EXAMPLE, ["opendde"], "opendde") == {
        "opendde": {
            "checkpoint": record("opendde_v2.pt"),
            "ccd_components_file": record("components.cif", "5" * 64),
            "ccd_components_rdkit_mol_file": record("components.cif.rdkit_mol.pkl", "6" * 64),
        }
    }


def test_roles_skip_records_outside_the_guest(tmp_path):
    profile = write_profile(
        tmp_path,
        {
            "bioemu2": {
                "checkpoint": record("/assets/bioemu2/checkpoint/./checkpoint.ckpt"),
                "config": record("/assets//bioemu2/checkpoint/config.yaml", "5" * 64),
                "polymer_templates": record("/opt/protrelay/bioemu2/src/templates.pt"),
                "other": record("/assets/bioemu2-extra/file.bin"),
                "root": record("/assets/bioemu2"),
            }
        },
    )
    assert bundle_roles(profile, ["bioemu2"], "bioemu2") == {
        "bioemu2": {
            "checkpoint": record("checkpoint/checkpoint.ckpt"),
            "config": record("checkpoint/config.yaml", "5" * 64),
        }
    }


def test_labels_of_one_directory_share_files_and_keep_their_roles(tmp_path):
    shared = record("/assets/absolute-stability/hub/shared.bin", "7" * 64, 7)
    profile = write_profile(
        tmp_path,
        {
            "esm3dg": {
                "base/config.json": record("/assets/absolute-stability/hub/a.json"),
                "x": shared,
            },
            "saprotdg": {
                "base/config.json": record("/assets/absolute-stability/hub/b.json", "5" * 64, 2),
                "y": shared,
            },
        },
    )
    roles = bundle_roles(profile, ["esm3dg", "saprotdg"], "absolute-stability")
    assert roles == {
        "esm3dg": {
            "base/config.json": record("hub/a.json"),
            "x": record("hub/shared.bin", "7" * 64, 7),
        },
        "saprotdg": {
            "base/config.json": record("hub/b.json", "5" * 64, 2),
            "y": record("hub/shared.bin", "7" * 64, 7),
        },
    }
    values = header(
        render(profile, ["esm3dg", "saprotdg"], directory="absolute-stability", source="/src")
    )
    assert json.loads(values["PR_LABELS"]) == ["esm3dg", "saprotdg"]
    assert json.loads(values["PR_ROLES"]) == roles
    # One line per relative path, sorted, each "sha256 size path".
    assert values["PR_FILES"].split("\n") == [
        f"{'4' * 64} 1 hub/a.json",
        f"{'5' * 64} 2 hub/b.json",
        f"{'7' * 64} 7 hub/shared.bin",
    ]


def test_roles_refuse_conflicting_records_and_labels_without_roles(tmp_path):
    conflict = write_profile(
        tmp_path,
        {
            "esm3dg": {"a": record("/assets/absolute-stability/x.bin")},
            "saprotdg": {"b": record("/assets/absolute-stability/x.bin", size=2)},
        },
    )
    message = "saprotdg assets.b and esm3dg assets.a state /assets/absolute-stability/x.bin"
    with pytest.raises(ValueError, match=re.escape(message)):
        bundle_roles(conflict, ["esm3dg", "saprotdg"], "absolute-stability")
    for assets in ({"t": record("/opt/protrelay/bioemu2/t.pt")}, {}, None):
        profile = write_profile(tmp_path, {"bioemu2": assets})
        with pytest.raises(ValueError, match="The binding bioemu2 names no asset record under"):
            bundle_roles(profile, ["bioemu2"], "bioemu2")


def test_roles_refuse_a_missing_repeated_or_unbundled_label_or_path(tmp_path):
    with pytest.raises(ValueError, match="has no binding 'boltz'"):
        bundle_roles(EXAMPLE, ["boltz"], "boltz")
    with pytest.raises(ValueError, match="The label opendde is named twice"):
        bundle_roles(EXAMPLE, ["opendde", "opendde"], "opendde")
    with pytest.raises(ValueError, match="at least one label"):
        bundle_roles(EXAMPLE, [], "opendde")
    for path in ("/assets/boltz/SHA256SUMS", "/assets/boltz/a\nb"):
        profile = write_profile(tmp_path, {"boltz": {"x": record(path)}})
        with pytest.raises(ValueError, match="boltz assets.x.path cannot be bundled"):
            bundle_roles(profile, ["boltz"], "boltz")
    # Asset records are the only form of a binding's assets.
    profile = write_profile(tmp_path, {"boltz": {"x": "/assets/boltz/x.ckpt"}})
    with pytest.raises(ValueError, match="assets.x must be an object"):
        bundle_roles(profile, ["boltz"], "boltz")


def test_roles_refuse_a_binding_that_does_not_parse(tmp_path, capsys):
    payload = json.loads(EXAMPLE.read_text())
    opendde = payload["bindings"]["opendde"]
    profile = tmp_path / "profile.json"
    for binding, message in (
        ({**opendde, "unknown_key": 1}, "bindings.opendde is not a binding: .*'unknown_key'"),
        ({**opendde, "activation_hooks": "x"}, "activation_hooks requires an argument list"),
        ({**opendde, "env": []}, "bindings.opendde is not a binding"),
        ("opendde", "bindings.opendde must be an object"),
    ):
        payload["bindings"]["opendde"] = binding
        profile.write_text(json.dumps(payload))
        with pytest.raises(ValueError, match=message):
            bundle_roles(profile, ["opendde"], "opendde")
    # The command ends with one line and status 2.
    argv = [
        "container", "bundle-script", str(profile), "opendde",
        "--source", "/site/assets/opendde", "--set", "v1",
        "--store", "/store", "--work", "/work", "--output", str(tmp_path / "bundle.sh"),
    ]  # fmt: skip
    payload["bindings"]["opendde"] = {**opendde, "unknown_key": 1}
    profile.write_text(json.dumps(payload))
    with pytest.raises(SystemExit) as stopped:
        main(argv)
    assert stopped.value.code == 2
    assert "protrelay: bindings.opendde is not a binding:" in capsys.readouterr().err
    assert not (tmp_path / "bundle.sh").exists()


def test_render_states_the_build_in_the_header(tmp_path):
    text = render(mksquashfs="/usr/bin/mksquashfs")
    values = header(text)
    assert list(values) == HEADER
    assert values["PR_DIR"] == "opendde"
    assert values["PR_SET"] == "v1"
    assert json.loads(values["PR_ROLES"]) == bundle_roles(EXAMPLE, ["opendde"], "opendde")
    assert (values["PR_SOURCE"], values["PR_STORE"], values["PR_WORK"]) == (
        "/site/assets/opendde",
        "/store",
        "/work",
    )
    assert (values["PR_MKSQUASHFS"], values["PR_UNSQUASHFS"]) == (
        "/usr/bin/mksquashfs",
        "unsquashfs",
    )
    body = files("protrelay.runtime").joinpath("bundle_build.sh").read_text()
    assert text.endswith("\n" + body)

    script = tmp_path / "build.sh"
    script.write_text(text)
    done = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize("value", ["", "-v1", "v1/x", "v 1", "v1:x", None])
def test_render_refuses_a_set_or_directory_that_is_not_one_segment(value):
    with pytest.raises(ValueError, match="set must match"):
        render(set_name=value)
    with pytest.raises(ValueError, match="directory must match"):
        render(directory=value)


@pytest.mark.parametrize("name", ["source", "store", "work"])
def test_render_refuses_a_path_that_is_not_an_absolute_string(name):
    for value in ("relative/path", "/site/../store"):
        with pytest.raises(ValueError, match=f"{name} must be an absolute POSIX path"):
            render(**{name: value})
    with pytest.raises(ValueError, match=f"{name} must be a string"):
        render(**{name: Path("/inputs")})


def test_render_refuses_a_store_or_work_directory_inside_the_source():
    for name in ("store", "work"):
        for value in ("/site/assets/opendde", "/site/assets/opendde/build"):
            with pytest.raises(ValueError, match=f"{name} must lie outside source"):
                render(**{name: value})


def test_command_writes_an_executable_script(tmp_path, capsys):
    output = tmp_path / "out/bundle.sh"
    argv = [
        "container", "bundle-script", str(EXAMPLE), "opendde",
        "--source", "/site/assets/opendde", "--set", "v1",
        "--store", "/store", "--work", "/work", "--output", str(output),
    ]  # fmt: skip
    assert main(argv) in (None, 0)
    printed = json.loads(capsys.readouterr().out)
    assert printed == {"labels": ["opendde"], "directory": "opendde", "script": str(output)}
    assert output.stat().st_mode & 0o777 == 0o755
    assert output.read_text() == render()


def test_command_refuses_labels_of_different_directories(tmp_path, capsys):
    profile = write_profile(
        tmp_path,
        {
            "esmfold2-fast": {"m": record("/assets/esmfold2/m.bin")},
            "esmfold2-full": {"m": record("/assets/esmfold2/m.bin")},
            "boltz": {"m": record("/assets/boltz/m.bin")},
        },
    )
    output = tmp_path / "bundle.sh"
    argv = [
        "container", "bundle-script", str(profile), "esmfold2-fast", "esmfold2-full",
        "--source", "/site/esmfold2", "--set", "v1",
        "--store", "/store", "--work", "/work", "--output", str(output),
    ]  # fmt: skip
    assert main(argv) in (None, 0)
    assert json.loads(capsys.readouterr().out)["directory"] == "esmfold2"
    output.unlink()
    with pytest.raises(SystemExit) as stopped:
        main([*argv[:5], "boltz", *argv[5:]])
    assert stopped.value.code == 2
    assert (
        "protrelay: A bundle serves one directory; the labels esmfold2-fast, esmfold2-full, "
        "boltz use boltz, esmfold2" in capsys.readouterr().err
    )
    # A name that is no ProtRelay label sets no directory and must name a binding.
    with pytest.raises(SystemExit) as stopped:
        main([*argv[:3], "not-a-tool", *argv[5:]])
    assert stopped.value.code == 2
    assert "protrelay: A bundle needs a ProtRelay label among not-a-tool" in capsys.readouterr().err
    with pytest.raises(SystemExit) as stopped:
        main([*argv[:4], "not-a-tool", *argv[5:]])
    assert stopped.value.code == 2
    assert "has no binding 'not-a-tool'" in capsys.readouterr().err
    assert not output.exists()


def test_command_covers_another_binding_of_the_tool_of_a_label(tmp_path, capsys):
    mols = record("/assets/boltzgen/data/mols.pkl", "6" * 64)
    profile = write_profile(
        tmp_path,
        {
            "boltzgen": {"checkpoint": record("/assets/boltzgen/models/a.ckpt"), "moldir": mols},
            "boltzgen-adherence": {
                "checkpoint": record("/assets/boltzgen/models/b.ckpt", "5" * 64),
                "moldir": mols,
            },
        },
    )
    output = tmp_path / "bundle.sh"
    argv = [
        "container", "bundle-script", str(profile), "boltzgen", "boltzgen-adherence",
        "--source", "/site/boltzgen", "--set", "all",
        "--store", "/store", "--work", "/work", "--output", str(output),
    ]  # fmt: skip
    assert main(argv) in (None, 0)
    printed = json.loads(capsys.readouterr().out)
    assert printed == {
        "labels": ["boltzgen", "boltzgen-adherence"],
        "directory": "boltzgen",
        "script": str(output),
    }
    roles = bundle_roles(profile, ["boltzgen", "boltzgen-adherence"], "boltzgen")
    assert roles["boltzgen-adherence"]["checkpoint"] == record("models/b.ckpt", "5" * 64)
    values = header(output.read_text())
    assert json.loads(values["PR_ROLES"]) == roles
    assert values["PR_FILES"].split("\n") == [
        f"{'6' * 64} 1 data/mols.pkl",
        f"{'4' * 64} 1 models/a.ckpt",
        f"{'5' * 64} 1 models/b.ckpt",
    ]
    output.unlink()
    with pytest.raises(SystemExit) as stopped:
        main([*argv[:3], *argv[4:]])
    assert stopped.value.code == 2
    message = "protrelay: A bundle needs a ProtRelay label among boltzgen-adherence"
    assert message in capsys.readouterr().err
    assert not output.exists()


def test_no_site_string_in_the_code_or_the_tests():
    runtime = files("protrelay.runtime")
    texts = {
        "bundle.py": runtime.joinpath("bundle.py").read_text(),
        "bundle_build.sh": runtime.joinpath("bundle_build.sh").read_text(),
        "test_bundle.py": Path(__file__).read_text(),
    }
    for name, text in texts.items():
        assert not re.search(r"\$\{?(OAK|GROUP_HOME|L_SCRATCH_JOB)\b", text), name


def _stub(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!{sys.executable}\n{body}")
    path.chmod(0o755)
    return path


class Site:
    """A source tree laid out as /assets/opendde, its profile, a store and the stubs."""

    def __init__(self, tmp_path: Path):
        self.root = tmp_path
        self.source = tmp_path / "source/opendde"
        for relative, data in SOURCE_FILES.items():
            (self.source / relative).parent.mkdir(parents=True, exist_ok=True)
            (self.source / relative).write_bytes(data)
        (self.source / "common/latest.pt").symlink_to("../checkpoint/opendde.pt")
        payload = json.loads(EXAMPLE.read_text())
        payload["bindings"]["opendde"]["assets"] = {
            role: record(
                f"/assets/opendde/{relative}",
                sha256(self.source / relative),
                len(SOURCE_FILES[relative]),
            )
            for role, relative in ROLES.items()
        }
        self.payload = payload
        self.profile = tmp_path / "profile.json"
        self.profile.write_text(json.dumps(payload))
        self.store = tmp_path / "store"
        self.log = tmp_path / "calls.jsonl"
        self.mksquashfs = _stub(tmp_path / "stub-bin/mksquashfs", MKSQUASHFS_STUB)
        self.unsquashfs = _stub(tmp_path / "stub-bin/unsquashfs", UNSQUASHFS_STUB)
        self.path = tmp_path / "stub-path"
        _stub(self.path / "nproc", f"print({PROCESSORS})\n")

    def script(self, work: str = "work") -> Path:
        text = render_bundle_script(
            self.profile,
            ["opendde"],
            directory="opendde",
            set_name="v1",
            source=str(self.source),
            store=str(self.store),
            work=str(self.root / work),
            mksquashfs=str(self.mksquashfs),
            unsquashfs=str(self.unsquashfs),
        )
        path = self.root / f"{work}.sh"
        path.write_text(text)
        return path

    def run(self, script: Path, **env: str) -> subprocess.CompletedProcess:
        variables = {**os.environ, "STUB_LOG": str(self.log), **env}
        variables["PATH"] = f"{self.path}{os.pathsep}{os.environ.get('PATH', os.defpath)}"
        return subprocess.run(
            ["bash", str(script)], env=variables, capture_output=True, text=True, check=False
        )

    def calls(self) -> list[list[str]]:
        if not self.log.exists():
            return []
        return [json.loads(line) for line in self.log.read_text().splitlines()]


def test_build_script_lists_packs_checks_and_stores(tmp_path):
    site = Site(tmp_path)
    # A SHA256SUMS.partial an interrupted run left in the source is not listed.
    (site.source / "SHA256SUMS.partial").write_text("interrupted\n")
    done = site.run(site.script())
    assert done.returncode == 0, done.stderr
    work = tmp_path / "work/opendde-v1"
    assert not (site.source / "SHA256SUMS.partial").exists()

    # SHA256SUMS lists every file and link but itself, in byte order of the relative path.
    listed = site.source / "SHA256SUMS"
    names = sorted([*SOURCE_FILES, "common/latest.pt"], key=str.encode)
    assert listed.read_text() == "".join(
        f"{sha256(site.source / name)}  {name}\n" for name in names
    )
    assert (work / "SHA256SUMS").read_bytes() == listed.read_bytes()

    calls = site.calls()
    assert calls[0] == [
        "mksquashfs", str(site.source.resolve()), f"{work}/bundle.squashfs", "-noappend",
        "-no-progress", "-noD", "-all-root", "-no-xattrs", "-mkfs-time", "0", "-all-time", "0",
        "-action", "chmod(a+rX)@true", "-processors", PROCESSORS,
    ]  # fmt: skip
    assert calls[1:] == [
        ["unsquashfs", "-no-progress", "-d", f"{work}/verify", f"{work}/bundle.squashfs"]
    ]
    assert not (work / "verify").exists()

    # stdout is one JSON line; without receipt_sha256 it is one bundles[] record.
    lines = done.stdout.splitlines()
    assert len(lines) == 1
    result = json.loads(lines[0])
    assert list(result) == ["path", "sha256", "size", "guest", "receipt_sha256"]
    stem = f"opendde-v1-{result['sha256'][:12]}"
    assert result["path"] == f"assets/opendde/{stem}.squashfs"
    assert result["guest"] == "/assets/opendde"
    stored = site.store / result["path"]
    assert stored.read_bytes() == (work / f"{stem}.squashfs").read_bytes()
    assert (sha256(stored), stored.stat().st_size) == (result["sha256"], result["size"])
    receipt = stored.with_name(f"{stem}.receipt.json")
    assert sha256(receipt) == result["receipt_sha256"]
    for path in (stored, receipt):
        assert path.stat().st_mode & 0o777 == 0o444
    assert not list(site.store.rglob("*.partial"))
    payload = site.payload
    payload["containers"]["opendde"]["bundles"] = [
        {key: value for key, value in result.items() if key != "receipt_sha256"}
    ]
    deployment = Deployment.parse(payload)
    assert deployment.identity("opendde")["bundles"] == {"/assets/opendde": result["sha256"]}

    record_ = json.loads(receipt.read_text())
    assert set(record_) == RECEIPT_KEYS
    assert record_ == {
        "schema_version": 1,
        "labels": ["opendde"],
        "directory": "opendde",
        "set": "v1",
        "guest": "/assets/opendde",
        "roles": bundle_roles(site.profile, ["opendde"], "opendde"),
        "files": len(names),
        "sha256sums_sha256": sha256(listed),
        "mksquashfs": "4.6.1",
    }


def test_build_script_keeps_the_same_listing_and_bundle_and_refuses_others(tmp_path):
    site = Site(tmp_path)
    first = site.run(site.script("work-1"))
    assert first.returncode == 0, first.stderr
    # The same files give the same SHA256SUMS, bundle and receipt; the stored ones are kept.
    second = site.run(site.script("work-2"))
    assert second.returncode == 0, second.stderr
    assert second.stdout == first.stdout

    # A stored bundle of the same name with other bytes is refused before anything is copied.
    stored = site.store / json.loads(first.stdout)["path"]
    stored.unlink()
    stored.write_bytes(b"another bundle\n")
    receipt = stored.with_name(stored.name.replace(".squashfs", ".receipt.json"))
    receipt.unlink()
    third = site.run(site.script("work-3"))
    assert third.returncode == 1
    assert f"{stored} exists with sha256 {sha256(stored)}" in third.stderr
    assert not receipt.exists()
    assert third.stdout == ""

    # A file added to the source changes the listing, which the SHA256SUMS there refuses.
    (site.source / "extra.bin").write_bytes(b"extra\n")
    fourth = site.run(site.script("work-4"))
    assert fourth.returncode == 1
    assert f"{site.source}/SHA256SUMS exists and differs from the listing" in fourth.stderr
    assert fourth.stdout == ""


@pytest.mark.parametrize(
    "change,message",
    [
        ("size", "has 9 bytes, expected 8"),
        ("bytes", "has sha256"),
        ("missing", "the role file {source}/checkpoint/opendde.pt is missing"),
    ],
)
def test_build_script_refuses_a_role_file_that_differs_from_its_record(tmp_path, change, message):
    site = Site(tmp_path)
    checkpoint = site.source / "checkpoint/opendde.pt"
    if change == "size":
        checkpoint.write_bytes(b"weights!\n")
    elif change == "bytes":
        checkpoint.write_bytes(b"WEIGHTS\n")
    else:
        checkpoint.unlink()
        (site.source / "common/latest.pt").unlink()
    done = site.run(site.script())
    assert done.returncode == 1
    assert message.format(source=site.source) in done.stderr
    assert site.calls() == []
    assert not (site.source / "SHA256SUMS").exists()


@pytest.mark.parametrize(
    "target", ["/etc/hostname", "../../outside.bin", "missing.bin", "../checkpoint"]
)
def test_build_script_refuses_a_link_that_leaves_the_source(tmp_path, target):
    site = Site(tmp_path)
    (tmp_path / "source/outside.bin").write_bytes(b"outside\n")
    (site.source / "common/link").symlink_to(target)
    done = site.run(site.script())
    assert done.returncode == 1
    assert f"the link common/link -> {target} does not resolve to a file inside" in done.stderr
    assert site.calls() == []


def test_build_script_packs_a_source_given_as_a_link_as_its_directory(tmp_path):
    site = Site(tmp_path)
    direct = site.run(site.script("work-1"))
    assert direct.returncode == 0, direct.stderr
    directory = site.source
    site.source = tmp_path / "source/link"
    site.source.symlink_to("opendde")
    linked = site.run(site.script("work-2"))
    assert linked.returncode == 0, linked.stderr
    assert linked.stdout == direct.stdout
    packed = [call[1] for call in site.calls() if call[0] == "mksquashfs"]
    assert packed == [str(directory.resolve())] * 2


def test_build_script_refuses_a_bundle_whose_unpacked_files_differ(tmp_path):
    site = Site(tmp_path)
    done = site.run(site.script(), STUB_CORRUPT="common/components.cif")
    assert done.returncode == 1
    assert "the files unpacked from the bundle differ from SHA256SUMS" in done.stderr
    assert not site.store.exists()
    assert done.stdout == ""


def test_build_script_refuses_an_old_mksquashfs_and_a_used_work_directory(tmp_path):
    site = Site(tmp_path)
    done = site.run(site.script(), STUB_VERSION="mksquashfs version 4.5.1 (2022/03/17)")
    assert done.returncode == 1
    assert "mksquashfs 4.5.1 is older than 4.6" in done.stderr
    done = site.run(site.script(), STUB_VERSION="unknown")
    assert done.returncode == 1
    assert f"cannot read the version of {site.mksquashfs}" in done.stderr
    assert not (tmp_path / "work").exists()

    (tmp_path / "work/opendde-v1").mkdir(parents=True)
    done = site.run(site.script())
    assert done.returncode == 1
    assert f"{tmp_path}/work/opendde-v1 exists; use a fresh work directory" in done.stderr
    assert site.calls() == []
    assert not (site.source / "SHA256SUMS").exists()

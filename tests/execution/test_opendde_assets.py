"""OpenDDE asset records cross the worker, launcher and resident process.

The two committed bindings are sanitized copies of consumer deployments: the same keys and
structure, with fixture paths and small stand-in files. Both record path, size and digest per
asset role; one uses an Apptainer image, the other a venv. A fake container wrapper and a mock
resident module replace the vendor, so the tests run the public preparation and the real
resident command builder on the CPU. They do not qualify the native vendor code, a real
container or a GPU.
"""

import hashlib
import json
import sys
from pathlib import Path

import pytest

from protrelay.execution.worker import prepare_member
from protrelay.runtime import run_resident
from protrelay.tools import adapter
from protrelay.tools.fold.opendde import _opendde_driver

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "opendde"
SITES = ("opendde_sif.json", "opendde_venv.json")
CONTENT = {
    "checkpoint": b"OpenDDE CPU fixture opendde.pt\n",
    "ccd_components_file": b"data_fixture_components\n",
    "ccd_components_rdkit_mol_file": b"fixture rdkit molecule table\n",
}
IMAGE = b"stand-in SIF image\n"
MOLECULE = {"components": [{"instance_id": "A", "role": "sample", "kind": "protein", "value": "AGT"}]}
PROTOCOL = {"dtype": "fp32"}
SPEC = {"molecule": MOLECULE, "settings": {"dtype": "fp32"}, "seed": 1}

FAKE_APPTAINER = """\
import os, sys
args = sys.argv[1:]
assert args[0] == "exec"
binds, env, pwd, i = [], {{}}, None, 1
while True:
    a = args[i]
    if a in ("--cleanenv", "--containall", "--nv"):
        i += 1
    elif a == "--bind":
        binds.append(args[i + 1].split(":")); i += 2
    elif a == "--env":
        key, _, value = args[i + 1].partition("="); env[key] = value; i += 2
    elif a == "--pwd":
        pwd = args[i + 1]; i += 2
    else:
        break
command = args[i + 1:]
def host(path):
    for source, guest, _ in sorted(binds, key=lambda b: -len(b[1])):
        if path == guest or path.startswith(guest + "/"):
            return source + path[len(guest):]
    return path
os.chdir(host(pwd))
os.environ.update(env)
command = [host(c) if c.startswith("/") else c for c in command]
os.execv(command[0], command)
"""

MOCK_RESIDENT = '''\
import hashlib, importlib.util, json
from pathlib import Path

DRIVER = {driver!r}


class Adapter:
    def __init__(self, request):
        spec = importlib.util.spec_from_file_location("opendde_driver", DRIVER)
        self.driver = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.driver)

    def predict(self, request):
        resolved = self.driver.asset_binding(request["runtime"])
        for item in resolved["assets"].values():
            data = Path(item["path"]).read_bytes()
            assert hashlib.sha256(data).hexdigest() == item["sha256"], item["path"]
            assert len(data) == item["size"], item["path"]
        Path("request.json").write_text(json.dumps(request))
        return {{"resolved": resolved, "runtime": request["runtime"]}}
'''


def sha(data):
    return hashlib.sha256(data).hexdigest()


def executable(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)


class Site:
    """One sanitized deployment materialized below a temporary root."""

    def __init__(self, tmp_path, monkeypatch, name):
        self.tmp = tmp_path
        self.root = tmp_path / "fixture-root"
        text = (FIXTURES / name).read_text().replace("/fixture-root", str(self.root))
        self.binding = json.loads(text)["bindings"]["opendde"]
        for role, record in self.binding["assets"].items():
            Path(record["path"]).parent.mkdir(parents=True, exist_ok=True)
            Path(record["path"]).write_bytes(CONTENT[role])
        for mount in self.binding.get("mounts", []):
            Path(mount["host"]).mkdir(parents=True, exist_ok=True) if not Path(
                mount["host"]
            ).exists() else None
        Path(self.binding["source"]["checkout"]).mkdir(parents=True, exist_ok=True)
        wrapper = f'#!/bin/sh\nexec "{sys.executable}" "$@"\n'
        if self.binding["kind"] == "sif":
            Path(self.binding["image"]).parent.mkdir(parents=True, exist_ok=True)
            Path(self.binding["image"]).write_bytes(IMAGE)
            executable(
                Path(self.binding["apptainer"]),
                f"#!{sys.executable}\n" + FAKE_APPTAINER.format(),
            )
            executable(Path(self.binding["entrypoint"]), wrapper)
        else:
            executable(Path(self.binding["prefix"]) / "bin" / self.binding["entrypoint"], wrapper)
        # The registered source commit cannot exist in a fixture repository.
        revision = self.binding["source"]["revision"]
        executable(tmp_path / "bin" / "git", f"#!/bin/sh\necho {revision}\n")
        monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}:{__import__('os').environ['PATH']}")
        self.mock = tmp_path / "mock_opendde.py"
        self.mock.write_text(MOCK_RESIDENT.format(driver=_opendde_driver.__file__))
        self.work = self.root / "work"
        self.work.mkdir(parents=True)

    def prepare(self, spec=None, binding="bound"):
        spec = SPEC if spec is None else spec
        used = self.binding if binding == "bound" else binding
        return self.retarget(
            prepare_member(adapter("opendde"), spec, {}, used, self.work, PROTOCOL)
        )

    def retarget(self, inv):
        resident = inv.settings["resident"]
        resident["module"], resident["engine"] = str(self.mock), "cpu"
        return inv

    def run(self, invs):
        return run_resident(self.binding, invs, timeout=60)


@pytest.fixture(params=SITES)
def site(request, tmp_path, monkeypatch, opendde_fixture_bindings):
    with opendde_fixture_bindings() as fixtures:
        site = Site(tmp_path, monkeypatch, request.param)
        expected = fixtures["opendde.pt"]["assets"]["checkpoint"]["sha256"]
        assert site.binding["assets"]["checkpoint"]["sha256"] == expected
        yield site


def records(site):
    return {
        role: {"path": site.binding["assets"][role]["path"], "sha256": sha(data), "size": len(data)}
        for role, data in CONTENT.items()
    }


# --- the records reach the vendor process ----------------------------------------------


def test_records_reach_the_mock_process_through_the_public_path(site):
    inv = site.prepare()
    assert site.binding["assets"] == records(site)
    assert inv.settings["resident"]["request"]["runtime"]["assets"] == records(site)
    [run] = site.run([inv])
    assert run.returncode == 0, run.stderr
    metrics = run.provenance["resident"]["metrics"]
    assert metrics["runtime"]["assets"] == records(site)
    assert metrics["resolved"]["assets"] == records(site)
    assert metrics["runtime"]["source_sha"] == site.binding["source"]["revision"]
    assert run.provenance["asset_digests"] == {r: sha(c) for r, c in CONTENT.items()}
    assert (Path(inv.cwd) / "request.json").is_file()


def test_resident_session_runs_members_with_one_representation(site):
    other = site.tmp / "second"
    other.mkdir()
    first = site.prepare()
    second = prepare_member(
        adapter("opendde"), SPEC | {"seed": 2}, {}, site.binding, other, PROTOCOL
    )
    runs = site.run([first, site.retarget(second)])
    assert [run.returncode for run in runs] == [0, 0]
    assert runs[1].provenance["resident"]["model_initialized"] is False
    assert all(r.provenance["resident"]["metrics"]["resolved"]["assets"] == records(site) for r in runs)


# --- unbound and directly prepared requests --------------------------------------------


def runtime_of(site):
    native = site.binding["native"]
    return {
        "model_name": native["model_name"],
        "source_dir": native["source_dir"],
        "source_sha": native["source_sha"],
        "assets": json.loads(json.dumps(site.binding["assets"])),
    }


def test_unbound_preparation_is_completed_by_the_launcher(site):
    inv = site.prepare(SPEC | {"runtime": runtime_of(site)}, binding={})
    assert inv.settings["resident"]["request"]["runtime"]["assets"] == site.binding["assets"]
    [run] = site.run([inv])
    assert run.returncode == 0, run.stderr
    assert run.provenance["resident"]["metrics"]["resolved"]["assets"] == records(site)


def test_directly_prepared_adapter_request_is_completed_by_the_launcher(site):
    spec = SPEC | {"runtime": runtime_of(site)}
    inv = site.retarget(adapter("opendde").prepare(spec, site.work))
    [run] = site.run([inv])
    assert run.returncode == 0, run.stderr
    assert run.provenance["resident"]["metrics"]["runtime"]["assets"] == records(site)


def test_a_request_naming_other_files_conflicts_with_the_installation(site):
    moved = runtime_of(site)["assets"]
    moved["checkpoint"]["path"] += ".other"
    spec = SPEC | {"runtime": runtime_of(site) | {"assets": moved}}
    inv = site.retarget(adapter("opendde").prepare(spec, site.work))
    with pytest.raises(ValueError, match="conflicts with installation binding"):
        site.run([inv])
    with pytest.raises(ValueError, match="conflicts with the bound native installation"):
        site.prepare(spec)
    assert not (Path(inv.cwd) / "request.json").exists()


# --- a missing role, malformed records and changed files are rejected --------------------


def test_a_binding_without_every_role_is_refused_at_preparation(site):
    """The host refuses a checkpoint-only binding before any job is built."""
    binding = json.loads(json.dumps(site.binding))
    binding["assets"] = {"checkpoint": binding["assets"]["checkpoint"]}
    with pytest.raises(ValueError, match="requires roles"):
        site.prepare(binding=binding)
    spec = SPEC | {"runtime": runtime_of(site) | {"assets": binding["assets"]}}
    with pytest.raises(ValueError, match="requires roles"):
        adapter("opendde").prepare(spec, site.work)


def change(role, key, value):
    def apply(binding):
        binding["assets"][role][key] = value(binding["assets"][role][key])

    return apply


def extra_key(binding):
    binding["assets"]["checkpoint"]["mode"] = "r"


RECORD_FAULTS = {
    "relative path": (
        change("checkpoint", "path", lambda v: "relative/checkpoint.pt"),
        "assets.checkpoint.path must be an absolute POSIX path",
    ),
    "short digest": (
        change("checkpoint", "sha256", lambda v: v[:12]),
        "assets.checkpoint.sha256 must be 64 lowercase hex digits",
    ),
    "negative size": (
        change("checkpoint", "size", lambda v: -1),
        "assets.checkpoint.size must be an integer >= 0",
    ),
    "unknown key": (extra_key, "assets.checkpoint.mode is not a known key"),
    "size": (
        change("checkpoint", "size", lambda v: v + 1),
        "Changed native asset size: checkpoint",
    ),
    "digest": (
        change("checkpoint", "sha256", lambda v: "0" * 64),
        "Changed native asset: checkpoint",
    ),
}


@pytest.mark.parametrize("fault", sorted(RECORD_FAULTS))
def test_a_wrong_record_is_rejected_by_the_launcher(site, fault):
    """A record of another form, size or digest stops the launch before any member starts."""
    apply, message = RECORD_FAULTS[fault]
    inv = site.prepare()
    binding = json.loads(json.dumps(site.binding))
    apply(binding)
    with pytest.raises(ValueError, match=message):
        run_resident(binding, [inv], timeout=60)
    assert not (Path(inv.cwd) / "request.json").exists()


def test_a_record_naming_a_missing_file_is_rejected_by_the_launcher(site):
    inv = site.prepare()
    binding = json.loads(json.dumps(site.binding))
    binding["assets"]["checkpoint"]["path"] += ".other"
    with pytest.raises(FileNotFoundError):
        run_resident(binding, [inv], timeout=60)
    assert not (Path(inv.cwd) / "request.json").exists()


def test_changed_files_are_rejected_before_any_member_starts(site):
    inv = site.prepare()
    checkpoint = Path(site.binding["assets"]["checkpoint"]["path"])
    original = checkpoint.read_bytes()
    checkpoint.write_bytes(original + b"!")
    with pytest.raises(ValueError, match="Changed native asset size: checkpoint"):
        site.run([inv])
    checkpoint.write_bytes(b"x" * len(original))
    with pytest.raises(ValueError, match="Changed native asset: checkpoint"):
        site.run([inv])
    checkpoint.unlink()
    with pytest.raises(FileNotFoundError):
        site.run([inv])
    assert not (Path(inv.cwd) / "request.json").exists()
    checkpoint.write_bytes(original)
    [run] = site.run([inv])
    assert run.returncode == 0, run.stderr


def test_the_records_select_the_model_and_checkpoint(site):
    assert site.prepare().settings["resident"]["request"]["model"] == {
        "name": "opendde_v1",
        "source_sha": site.binding["source"]["revision"],
        "checkpoint_sha256": sha(CONTENT["checkpoint"]),
    }

"""OpenDDE assets cross the worker, launcher and resident process in both binding forms.

The two committed bindings are sanitized copies of consumer deployments: the same keys and
structure, with fixture paths and small stand-in files. One uses an Apptainer image and
records path, size and digest per asset next to the plain locators; the other uses a venv.
A fake container wrapper and a mock resident module replace the vendor, so the tests run the
public preparation and the real resident command builder on the CPU. They do not qualify the
native vendor code, a real container or a GPU.
"""

import hashlib
import importlib
import json
import sys
from pathlib import Path

import pytest

from protrelay.execution.worker import _prepare
from protrelay.runtime import Binding, run_resident
from protrelay.tools import adapter
from protrelay.tools.fold.opendde import _opendde_driver

launcher = importlib.import_module("protrelay.runtime.launch")

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "opendde"
SITES = ("opendde_sif.json", "opendde_venv.json")
CONTENT = {
    "checkpoint": b"opendde fixture checkpoint\n",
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
        for role, locator in self.binding["assets"].items():
            Path(locator).parent.mkdir(parents=True, exist_ok=True)
            Path(locator).write_bytes(CONTENT[role])
        receipt = Path(self.binding["native"]["asset_identity"])
        receipt.parent.mkdir(parents=True, exist_ok=True)
        receipt.write_text(
            json.dumps(
                {
                    "identity": {
                        "assets": {
                            r: {"sha256": sha(c), "size": len(c)} for r, c in CONTENT.items()
                        }
                    }
                }
            )
        )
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

    def prepare(self, spec=None, binding="bound", *, patch=None):
        spec = SPEC if spec is None else spec
        used = self.binding if binding == "bound" else binding
        inv = _prepare(adapter("opendde"), spec, {}, used, self.work, PROTOCOL)
        if patch is not None:
            patch(inv, used)
        return self.retarget(inv)

    def retarget(self, inv):
        resident = inv.settings["resident"]
        resident["module"], resident["engine"] = str(self.mock), "cpu"
        return inv

    def run(self, invs):
        return run_resident(self.binding, invs, timeout=60)

    def logical(self, text):
        return text.replace(str(self.root), "/fixture-root")

    def digests(self, inv, binding=None):
        """Hash the request the resident process receives and the native input file."""
        captured = []

        def capture(argv, cwd, env, timeout, stdout, stderr, progress=(), on_progress=None):
            captured.append(json.loads(Path(argv[-1]).read_text()))
            return 0

        with pytest.MonkeyPatch.context() as patched:
            patched.setattr(launcher, "_run_process", capture)
            run_resident(self.binding if binding is None else binding, [inv], timeout=60)
        request = self.logical(json.dumps(captured[0][0]["request"], allow_nan=False))
        native = Path(inv.settings["resident"]["request"]["input"])
        return {
            "request": sha(request.encode()),
            "native_input": sha(self.logical(native.read_text()).encode()),
        }


@pytest.fixture(params=SITES)
def site(request, tmp_path, monkeypatch):
    return Site(tmp_path, monkeypatch, request.param)


def flat_with_receipt(site):
    """The flat form: plain locators and a pinned deployment receipt, no records."""
    binding = json.loads(json.dumps(site.binding))
    for key in ("assets", "asset_inventory", "asset_identity"):
        del binding["native"][key]
    receipt = Path(site.binding["native"]["asset_identity"])
    binding["source"]["asset_receipt"] = str(receipt)
    binding["source"]["asset_receipt_sha256"] = sha(receipt.read_bytes())
    return binding


def records(site):
    return {
        role: {"path": site.binding["assets"][role], "sha256": sha(data), "size": len(data)}
        for role, data in CONTENT.items()
    }


def consumer_patch(inv, binding):
    """The workaround a consumer applied after preparation before the worker did this."""
    native_assets = binding.get("native", {}).get("assets")
    if native_assets is not None and native_assets != binding["assets"]:
        inventory = Binding.parse(binding).registered_assets()
        if native_assets != inventory:
            raise ValueError("OpenDDE native asset records differ from the registered inventory")
        runtime = inv.settings["resident"]["request"]["runtime"]
        if runtime["assets"] != binding["assets"]:
            raise ValueError("OpenDDE prepared asset paths differ from the bound deployment")
        runtime["assets"] = native_assets


# --- the record form -------------------------------------------------------------------


def test_record_form_reaches_the_mock_process_through_the_public_path(site):
    inv = site.prepare()
    # The prepared request names the files by plain locator; the launcher presents the
    # installation's records, so the vendor process receives path, size and digest.
    assert inv.settings["resident"]["request"]["runtime"]["assets"] == site.binding["assets"]
    [run] = site.run([inv])
    assert run.returncode == 0, run.stderr
    metrics = run.provenance["resident"]["metrics"]
    assert metrics["runtime"]["assets"] == records(site)
    assert metrics["resolved"]["assets"] == records(site)
    assert metrics["runtime"]["source_sha"] == site.binding["source"]["revision"]
    assert run.provenance["asset_digests"] == {r: sha(c) for r, c in CONTENT.items()}
    assert (Path(inv.cwd) / "request.json").is_file()


def test_prepared_locators_and_records_agree_with_the_consumer_workaround(site):
    plain = site.digests(site.prepare())
    # Replacing the locators by the records after preparation is harmless: the request the
    # resident process receives is the same, byte for byte.
    patched = site.digests(site.prepare(patch=consumer_patch))
    assert plain == patched


def test_consumer_workaround_still_rejects_what_it_rejected(site):
    changed = json.loads(json.dumps(site.binding))
    changed["native"]["assets"]["checkpoint"]["size"] += 1
    with pytest.raises(ValueError, match="inventory"):
        site.prepare(binding=changed, patch=consumer_patch)


def test_resident_session_runs_members_with_one_representation(site):
    other = site.tmp / "second"
    other.mkdir()
    first = site.prepare()
    second = _prepare(adapter("opendde"), SPEC | {"seed": 2}, {}, site.binding, other, PROTOCOL)
    runs = site.run([first, site.retarget(second)])
    assert [run.returncode for run in runs] == [0, 0]
    assert runs[1].provenance["resident"]["model_initialized"] is False
    assert all(r.provenance["resident"]["metrics"]["resolved"]["assets"] == records(site) for r in runs)


# --- unbound and directly prepared requests --------------------------------------------


def runtime_of(site):
    native = site.binding["native"]
    return {
        "source_dir": native["source_dir"],
        "source_sha": native["source_sha"],
        "asset_identity": native["asset_identity"],
        "assets": dict(site.binding["assets"]),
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
    moved = dict(site.binding["assets"], checkpoint=site.binding["assets"]["checkpoint"] + ".other")
    spec = SPEC | {"runtime": runtime_of(site) | {"assets": moved}}
    inv = site.retarget(adapter("opendde").prepare(spec, site.work))
    with pytest.raises(ValueError, match="conflicts with installation binding"):
        site.run([inv])
    with pytest.raises(ValueError, match="conflicts with the bound native installation"):
        site.prepare(spec)
    assert not (Path(inv.cwd) / "request.json").exists()


# --- the flat form with a pinned receipt -----------------------------------------------


def test_flat_form_with_receipt_keeps_its_representation(site):
    binding = flat_with_receipt(site)
    inv = site.prepare(binding=binding)
    runtime = inv.settings["resident"]["request"]["runtime"]
    assert runtime["assets"] == binding["assets"]
    assert runtime["asset_identity"] == binding["source"]["asset_receipt"]
    [run] = run_resident(binding, [inv], timeout=60)
    assert run.returncode == 0, run.stderr
    metrics = run.provenance["resident"]["metrics"]
    assert metrics["runtime"]["assets"] == binding["assets"]
    assert metrics["resolved"]["assets"] == records(site)


def test_flat_form_rejects_a_changed_receipt_and_changed_bytes(site):
    binding = flat_with_receipt(site)
    inv = site.prepare(binding=binding)
    Path(binding["assets"]["checkpoint"]).write_bytes(b"x" * len(CONTENT["checkpoint"]))
    with pytest.raises(ValueError, match="Changed native asset"):
        run_resident(binding, [inv], timeout=60)
    Path(binding["source"]["asset_receipt"]).write_text("{}")
    with pytest.raises(ValueError, match="Changed asset receipt"):
        run_resident(binding, [inv], timeout=60)
    assert not (Path(inv.cwd) / "request.json").exists()


# --- wrong path, size and digest are still rejected ------------------------------------


def mutate(path, change):
    def apply(binding):
        target = binding
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = change(target[path[-1]])

    return apply


def drop_role(binding):
    del binding["assets"]["ccd_components_file"]


RECORD_FAULTS = {
    "record path": (
        mutate(["native", "assets", "checkpoint", "path"], lambda v: v + ".other"),
        "differ from the registered inventory",
    ),
    "record size": (
        mutate(["native", "assets", "checkpoint", "size"], lambda v: v + 1),
        "differ from the registered inventory",
    ),
    "record digest": (
        mutate(["native", "assets", "checkpoint", "sha256"], lambda v: "0" * 64),
        "differ from the registered inventory",
    ),
    "inventory path": (
        mutate(["native", "asset_inventory", "checkpoint", "path"], lambda v: v + ".other"),
        "Inconsistent deployment asset record: checkpoint",
    ),
    "inventory size": (
        mutate(["native", "asset_inventory", "checkpoint", "size"], lambda v: v + 1),
        "differ from the registered inventory",
    ),
    "inventory digest": (
        mutate(["native", "asset_inventory", "checkpoint", "sha256"], lambda v: "0" * 64),
        "Inconsistent deployment asset record: checkpoint",
    ),
    "pinned digest": (
        mutate(["source", "asset_digests", "checkpoint"], lambda v: "0" * 64),
        "Inconsistent deployment asset record: checkpoint",
    ),
    "locator": (
        mutate(["assets", "checkpoint"], lambda v: v + ".other"),
        "Inconsistent deployment asset record: checkpoint",
    ),
    "role set": (drop_role, "Deployment asset role sets differ"),
    "relative locator": (
        mutate(["assets", "checkpoint"], lambda v: "relative/checkpoint.pt"),
        "Asset locations must be absolute",
    ),
}


@pytest.mark.parametrize("fault", sorted(RECORD_FAULTS))
def test_inconsistent_records_are_rejected_before_preparation_completes(site, fault):
    change, message = RECORD_FAULTS[fault]
    binding = json.loads(json.dumps(site.binding))
    change(binding)
    with pytest.raises(ValueError, match=message):
        site.prepare(binding=binding)


@pytest.mark.parametrize("fault", sorted(RECORD_FAULTS))
def test_inconsistent_records_are_rejected_by_the_launcher(site, fault):
    """A request prepared elsewhere meets the same check at the resident command builder."""
    change, message = RECORD_FAULTS[fault]
    # The physical size is compared with the registered size before any group is built.
    message = {
        "inventory size": "Changed native asset size: checkpoint",
        "role set": "Binding and recorded digest set name different assets",
    }.get(fault, message)
    inv = site.prepare()
    binding = json.loads(json.dumps(site.binding))
    change(binding)
    with pytest.raises(ValueError, match=message):
        run_resident(binding, [inv], timeout=60)
    assert not (Path(inv.cwd) / "request.json").exists()


def test_changed_files_are_rejected_before_any_member_starts(site):
    inv = site.prepare()
    checkpoint = Path(site.binding["assets"]["checkpoint"])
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


# --- request bytes ---------------------------------------------------------------------

# SHA-256 of the request the resident process receives and of the native input file, below the
# logical root /fixture-root. The record-form values were observed with the workaround above
# applied after preparation; the flat-form values need none. Both are the values the
# preparation and the launcher produced before the representation moved into the library.
GOLDEN = {
    "opendde_sif.json": {
        "record": {
            "request": "72e86c892d46ca7b9a788f4950e025fbdd05d664b802ea5b775be2827dcc178a",
            "native_input": "af0dfb30b6cbd4ed5e272e99bc4ddcc7c4b0f2ddadcbad7ccb8ffeb83dcc8c25"
        },
        "flat": {
            "request": "563008ea41bd29bc1010957e7164a8501dfa6009494f86a80bfe38160e791e6a",
            "native_input": "af0dfb30b6cbd4ed5e272e99bc4ddcc7c4b0f2ddadcbad7ccb8ffeb83dcc8c25"
        }
    },
    "opendde_venv.json": {
        "record": {
            "request": "60daa47ea1d8275e4f7607d05ae91cfdcc638e61b9de571edd0083b33f71c7d5",
            "native_input": "af0dfb30b6cbd4ed5e272e99bc4ddcc7c4b0f2ddadcbad7ccb8ffeb83dcc8c25"
        },
        "flat": {
            "request": "361753e741e9675bd11f9cf51f65f802893baf7a1ff32cec321f6b63f8cb035e",
            "native_input": "af0dfb30b6cbd4ed5e272e99bc4ddcc7c4b0f2ddadcbad7ccb8ffeb83dcc8c25"
        }
    }
}


def test_request_and_native_input_bytes_are_unchanged(site, request):
    expected = GOLDEN[request.node.callspec.params["site"]]
    assert site.digests(site.prepare()) == expected["record"]
    assert site.digests(site.prepare(patch=consumer_patch)) == expected["record"]


def test_flat_form_request_bytes_are_unchanged(site, request):
    binding = flat_with_receipt(site)
    inv = site.prepare(binding=binding)
    assert site.digests(inv, binding) == GOLDEN[request.node.callspec.params["site"]]["flat"]

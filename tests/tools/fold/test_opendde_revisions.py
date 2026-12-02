"""OpenDDE reads its registered revisions from lock.json on the host and in the vendor process."""

import copy
import hashlib
import importlib
import json
import os
import shlex
import subprocess
import sys
import types
from pathlib import Path

import pytest

import protrelay
from protrelay import revisions
from protrelay.contracts import Component, Molecule
from protrelay.tools.fold import opendde
from protrelay.tools.fold.opendde import _opendde_driver as driver

SHA_A = "a" * 40
SHA_B = "b" * 40
CHECKPOINT_A = "1" * 64
CHECKPOINT_B = "2" * 64
ROLES = ("checkpoint", "ccd_components_file", "ccd_components_rdkit_mol_file")


def molecule():
    return Molecule(
        (Component("A", "protein", "A", "enzyme"), Component("C", "ligand", "ATP", "substrate"))
    ).to_dict()


def revision(sha, *, id="rA", api=1, checkpoint=CHECKPOINT_A, models=("opendde_v1",)):
    return {
        "id": id,
        "adapter_api": api,
        "source": {"url": "https://example.invalid/OpenDDE.git", "branch": "main", "sha": sha},
        "models": [{"id": name} for name in models],
        "artifacts": [{"id": "opendde.pt", "kind": "hf_file", "sha256": checkpoint}],
    }


def write_lock(path, *entries):
    document = {"schema_version": 2, "entrypoint": "python", "revisions": list(entries)}
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    # The vendor-side reader must accept only what the host validator accepts.
    assert revisions.load_lock(path, "opendde").revisions
    return path


def git(repo, *args):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    command = ["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid"]
    command += ["-c", "commit.gpgsign=false", "-C", str(repo), *args]
    return subprocess.check_output(command, env=env, text=True).strip()


@pytest.fixture
def source(tmp_path):
    root = tmp_path / "vendor"
    root.mkdir()
    git(root, "init", "--quiet")
    (root / "runner.py").write_text("print('native')\n")
    git(root, "add", "runner.py")
    git(root, "commit", "--quiet", "-m", "vendor")
    return root, git(root, "rev-parse", "HEAD")


def make_binding(tmp_path, root, sha, checkpoint=CHECKPOINT_A):
    """Bind three small asset files; the checkpoint digest is declared by the caller."""
    assets = {}
    for role in ROLES:
        path = tmp_path / f"{role}.bin"
        path.write_bytes(role.encode())
        assets[role] = {
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "size": path.stat().st_size,
        }
    assets["checkpoint"]["sha256"] = checkpoint
    return {"source_dir": str(root), "source_sha": sha, "assets": assets}


def bind_checkpoint(tmp_path, root, sha):
    """Return a lock path and binding whose checkpoint digest is the file's real digest."""
    binding = make_binding(tmp_path, root, sha)
    digest = hashlib.sha256(Path(binding["assets"]["checkpoint"]["path"]).read_bytes()).hexdigest()
    binding["assets"]["checkpoint"]["sha256"] = digest
    return binding, digest


def verify(binding, lock, name="opendde_v1"):
    return driver.verify_binding(binding, model_name=name, lock_path=lock)


# -- the vendor-side reader ---------------------------------------------------------------------


def test_registered_revision_matches_the_host_registry():
    entry = revisions.lock("opendde").sole()
    assert driver.registered_revision(entry.sha)["id"] == entry.id
    assert (
        driver.checkpoint_sha256(driver.registered_revision(entry.sha))
        == (entry.artifact("opendde.pt")["sha256"])
    )
    assert driver.ADAPTER_API == {entry.adapter_api}
    assert entry.model_ids == ("opendde_v1",)


def test_shim_values_follow_the_registry():
    entry = revisions.lock("opendde").sole()
    assert driver.SOURCE_SHA == entry.sha
    assert driver.CHECKPOINT_SHA == entry.artifact("opendde.pt")["sha256"]
    from protrelay.tools.fold.opendde._opendde_driver import CHECKPOINT_SHA, SOURCE_SHA

    assert (SOURCE_SHA, CHECKPOINT_SHA) == (driver.SOURCE_SHA, driver.CHECKPOINT_SHA)
    assert not hasattr(driver, "NOT_A_REVISION_CONSTANT")
    with pytest.raises(AttributeError, match="NOT_A_REVISION_CONSTANT"):
        driver.NOT_A_REVISION_CONSTANT  # noqa: B018


def test_shim_names_the_api_when_several_revisions_are_registered(tmp_path, monkeypatch):
    write_lock(
        tmp_path / "lock.json",
        revision(SHA_A, id="rA"),
        revision(SHA_B, id="rB", checkpoint=CHECKPOINT_B),
    )
    monkeypatch.setattr(driver, "__file__", str(tmp_path / "_opendde_driver.py"))
    for name in ("SOURCE_SHA", "CHECKPOINT_SHA"):
        with pytest.raises(AttributeError, match=r"registered_revision\(source_sha\)") as caught:
            getattr(driver, name)
        assert f"rA={SHA_A}" in str(caught.value) and f"rB={SHA_B}" in str(caught.value)
    assert driver.registered_revision(SHA_B)["id"] == "rB"
    assert driver.checkpoint_sha256(driver.registered_revision(SHA_B)) == CHECKPOINT_B


def test_vendor_process_reads_the_sibling_lock_without_protrelay():
    """The vendor process loads the adapter as a synthetic package and cannot import protrelay."""
    package_root = Path(protrelay.__file__).parent
    script = """
import importlib, json, sys, types
from pathlib import Path

sys.modules["protrelay"] = None
root = Path(sys.argv[1])
package = types.ModuleType("_protrelay_native")
package.__path__ = [str(root / "tools/fold/opendde"), str(root / "runtime/native")]
sys.modules[package.__name__] = package
driver = importlib.import_module("_protrelay_native._opendde_driver")
resident = importlib.import_module("_protrelay_native.resident")
print(json.dumps([driver.SOURCE_SHA, driver.CHECKPOINT_SHA, resident.RNG_POLICY]))
"""
    done = subprocess.run(
        [sys.executable, "-I", "-c", script, str(package_root)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == [
        driver.SOURCE_SHA,
        driver.CHECKPOINT_SHA,
        "opendde-native-per-job-seed-v1",
    ]


@pytest.mark.parametrize(
    "mutate,message",
    [
        (lambda d: d.update(schema_version=1), "schema_version"),
        (lambda d: d.update(revisions=[]), "non-empty"),
        (lambda d: d["revisions"][0]["models"].append({"name": "x"}), "models"),
        (lambda d: d["revisions"][0].update(adapter_api="1"), "adapter_api"),
        (lambda d: d["revisions"][0].update(adapter_api=True), "adapter_api"),
        (lambda d: d["revisions"].append(d["revisions"][0]), "repeated"),
    ],
)
def test_malformed_lock_is_refused(tmp_path, mutate, message):
    document = {"schema_version": 2, "revisions": [revision(SHA_A)]}
    mutate(document)
    path = tmp_path / "lock.json"
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match=message):
        driver.registered_revision(SHA_A, path)
    with pytest.raises(ValueError, match="Invalid revision lock"):
        driver.registered_revision(SHA_A, tmp_path / "missing.json")


# -- launch verification --------------------------------------------------------------------------


def test_verified_source_and_assets_are_accepted(tmp_path, source):
    root, sha = source
    binding, digest = bind_checkpoint(tmp_path, root, sha)
    lock = write_lock(tmp_path / "lock.json", revision(sha, checkpoint=digest))
    assert verify(binding, lock) == root.resolve()


def test_unregistered_source_revision_is_refused(tmp_path, source):
    root, sha = source
    binding, digest = bind_checkpoint(tmp_path, root, sha)
    lock = write_lock(tmp_path / "lock.json", revision(SHA_A, checkpoint=digest))
    with pytest.raises(ValueError, match="not registered") as caught:
        verify(binding, lock)
    assert f"rA={SHA_A}" in str(caught.value) and repr(sha) in str(caught.value)
    for value in (sha[:12], sha.upper(), "", None):
        with pytest.raises(ValueError, match="not registered"):
            verify({**binding, "source_sha": value}, lock)
    # The packaged registry is used by default; this repository is not the registered source.
    with pytest.raises(ValueError, match="not registered"):
        driver.verify_binding(binding, model_name="opendde_v1")


def test_checkout_head_must_equal_the_declared_revision(tmp_path, source):
    root, sha = source
    binding, digest = bind_checkpoint(tmp_path, root, sha)
    lock = write_lock(tmp_path / "lock.json", revision(SHA_A, checkpoint=digest))
    with pytest.raises(ValueError, match=f"is at {sha}, not the declared source_sha {SHA_A}"):
        verify({**binding, "source_sha": SHA_A}, lock)


def test_dirty_checkout_is_refused(tmp_path, source):
    root, sha = source
    binding, digest = bind_checkpoint(tmp_path, root, sha)
    lock = write_lock(tmp_path / "lock.json", revision(sha, checkpoint=digest))
    (root / "runner.py").write_text("print('patched')\n")
    with pytest.raises(ValueError, match="unbound modifications"):
        verify(binding, lock)


def test_wrong_checkpoint_digest_is_refused(tmp_path, source):
    root, sha = source
    binding, digest = bind_checkpoint(tmp_path, root, sha)
    lock = write_lock(tmp_path / "lock.json", revision(sha, checkpoint=CHECKPOINT_B))
    assert digest != CHECKPOINT_B
    with pytest.raises(ValueError, match=f"sha256 {digest} differs from opendde.pt {CHECKPOINT_B}"):
        verify(binding, lock)


def test_asset_role_set_and_bytes_are_checked(tmp_path, source):
    root, sha = source
    binding, digest = bind_checkpoint(tmp_path, root, sha)
    lock = write_lock(tmp_path / "lock.json", revision(sha, checkpoint=digest))
    missing = copy.deepcopy(binding)
    del missing["assets"]["ccd_components_file"]
    extra = copy.deepcopy(binding)
    extra["assets"]["extra"] = extra["assets"]["checkpoint"]
    for changed in (missing, extra):
        with pytest.raises(ValueError, match="binds asset roles"):
            verify(changed, lock)
    stale = copy.deepcopy(binding)
    stale["assets"]["ccd_components_file"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="ccd_components_file .* has sha256"):
        verify(stale, lock)
    resized = copy.deepcopy(binding)
    resized["assets"]["ccd_components_file"]["size"] += 1
    with pytest.raises(ValueError, match="ccd_components_file .* has sha256"):
        verify(resized, lock)


def test_checkpoint_without_a_registered_digest_is_refused(tmp_path, source):
    root, sha = source
    binding, _ = bind_checkpoint(tmp_path, root, sha)
    entry = revision(sha)
    entry["artifacts"][0]["sha256"] = None
    lock = write_lock(tmp_path / "lock.json", entry)
    with pytest.raises(ValueError, match="registers no opendde.pt digest"):
        verify(binding, lock)


def test_adapter_api_mismatch_is_refused(tmp_path, source):
    root, sha = source
    binding, digest = bind_checkpoint(tmp_path, root, sha)
    lock = write_lock(tmp_path / "lock.json", revision(sha, checkpoint=digest, api=2))
    with pytest.raises(ValueError, match=r"needs adapter_api 2.*supports \[1\]"):
        verify(binding, lock)


def test_launch_without_a_model_name_needs_a_single_registered_model(tmp_path, source):
    root, sha = source
    binding, digest = bind_checkpoint(tmp_path, root, sha)
    single = write_lock(tmp_path / "single.json", revision(sha, checkpoint=digest))
    assert driver.verify_binding(binding, lock_path=single) == root.resolve()
    several = write_lock(
        tmp_path / "several.json",
        revision(sha, checkpoint=digest, models=("opendde_v1", "opendde_large")),
    )
    with pytest.raises(ValueError, match="declare model_name"):
        driver.verify_binding(binding, lock_path=several)
    assert verify(binding, several, "opendde_large") == root.resolve()


def test_checkpoint_digest_is_looked_up_by_artifact_id():
    entry = revision(SHA_A, id="rA", checkpoint=CHECKPOINT_A)
    entry["artifacts"].insert(0, {"id": "other.bin", "kind": "hf_file", "sha256": "2" * 64})
    assert driver.checkpoint_sha256(entry) == CHECKPOINT_A
    entry["artifacts"] = [a for a in entry["artifacts"] if a["id"] != "opendde.pt"]
    with pytest.raises(ValueError, match="registers no opendde.pt digest"):
        driver.checkpoint_sha256(entry)


def test_model_must_be_registered_for_the_selected_revision(tmp_path, source):
    root, sha = source
    binding, digest = bind_checkpoint(tmp_path, root, sha)
    lock = write_lock(
        tmp_path / "lock.json",
        revision(sha, checkpoint=digest),
        revision(SHA_B, id="rB", models=("opendde_v2",)),
    )
    assert verify(binding, lock, "opendde_v1") == root.resolve()
    with pytest.raises(
        ValueError,
        match=r"opendde_v2.*not registered for revision rA.*registered models: \['opendde_v1'\]",
    ):
        verify(binding, lock, "opendde_v2")
    with pytest.raises(ValueError, match="not registered for revision"):
        verify(binding, lock, "")


def test_revision_is_selected_by_sha_not_by_position(tmp_path, source):
    """The second registered revision is selected, with its own checkpoint digest."""
    root, sha = source
    binding, digest = bind_checkpoint(tmp_path, root, sha)
    lock = write_lock(
        tmp_path / "lock.json",
        revision(SHA_A, id="rA", checkpoint=CHECKPOINT_A),
        revision(sha, id="rB", checkpoint=digest),
    )
    assert verify(binding, lock) == root.resolve()
    assert driver.registered_revision(sha, lock)["id"] == "rB"
    # The first revision's digest does not authorize the second revision's checkpoint.
    swapped = write_lock(
        tmp_path / "swapped.json",
        revision(SHA_A, id="rA", checkpoint=digest),
        revision(sha, id="rB", checkpoint=CHECKPOINT_A),
    )
    with pytest.raises(ValueError, match="differs from opendde.pt"):
        verify(binding, swapped)


# -- the model name -------------------------------------------------------------------------------


def test_native_arguments_take_the_model_name_from_the_caller():
    binding = {"assets": {role: {"path": f"/assets/{role}"} for role in ROLES}}
    for name in ("opendde_v1", "opendde_next"):
        args = driver.native_arguments("/in.json", "/out", binding, 3, model_name=name)
        assert args[args.index("--model_name") + 1] == name
    assert "opendde_v1" not in driver.native_arguments(
        "/in.json", "/out", binding, 3, model_name="opendde_next"
    )


def test_native_arguments_default_to_the_registered_model_for_the_bound_revision():
    # Archived consumers call native_arguments(..., samples=1, guided=False) without model_name.
    entry = driver.registered_revision(driver._revisions()[0]["source"]["sha"])
    binding = {
        "source_sha": entry["source"]["sha"],
        "assets": {role: {"path": f"/assets/{role}"} for role in ROLES},
    }
    legacy = driver.native_arguments("/in.json", "/out", binding, 3, samples=1, guided=False)
    explicit = driver.native_arguments(
        "/in.json",
        "/out",
        binding,
        3,
        model_name=driver.default_model(entry),
        samples=1,
        guided=False,
    )
    assert legacy == explicit
    assert legacy[legacy.index("--model_name") + 1] == entry["models"][0]["id"]
    # Without a registered revision there is nothing to derive the name from.
    with pytest.raises(ValueError, match="not registered"):
        driver.native_arguments("/in.json", "/out", {**binding, "source_sha": SHA_A}, 3)


def test_default_model_refuses_a_revision_that_registers_several_models():
    entry = {"id": "r", "models": [{"id": "opendde_a"}, {"id": "opendde_b"}]}
    with pytest.raises(ValueError, match="declare model_name"):
        driver.default_model(entry)
    assert driver.default_model({"id": "r", "models": [{"id": "opendde_a"}]}) == "opendde_a"


def request_model(spec, tmp_path):
    return opendde.prepare({"molecule": molecule(), **spec}, tmp_path).settings["resident"]


def test_prepare_names_the_registered_model_without_a_runtime(tmp_path):
    resident = request_model({}, tmp_path)
    assert resident["request"]["model"] == {"name": "opendde_v1"}
    assert resident["compatibility"]["model"] == {"name": "opendde_v1"}
    assert "runtime" not in resident["request"]


def test_prepare_resolves_the_model_from_the_declared_revision(tmp_path):
    sha = revisions.lock("opendde").sole().sha
    for index, runtime in enumerate(({"source_sha": sha}, {"source_sha": sha, "source_dir": "/s"})):
        resident = request_model({"runtime": runtime}, tmp_path / str(index))
        assert resident["request"]["model"] == {"name": "opendde_v1"}


def test_prepare_takes_a_registered_runtime_model_name(tmp_path):
    resident = request_model({"runtime": {"model_name": "opendde_v1"}}, tmp_path / "named")
    assert resident["request"]["model"] == {"name": "opendde_v1"}
    assert resident["compatibility"]["model"] == {"name": "opendde_v1"}
    unset = request_model({"runtime": {"model_name": None}}, tmp_path / "unset")
    assert unset["request"]["model"] == {"name": "opendde_v1"}
    for index, name in enumerate(("opendde_other", "", 3)):
        with pytest.raises(ValueError, match="is not registered for revision v1.2.0") as caught:
            opendde.prepare(
                {"molecule": molecule(), "runtime": {"model_name": name}}, tmp_path / str(index)
            )
        assert "registered models: ['opendde_v1']" in str(caught.value)


def test_a_runtime_model_name_does_not_bypass_the_revision_registry(tmp_path, patched_registry):
    patched_registry(
        revision(SHA_A, id="rA", models=("opendde_v1",)),
        revision(SHA_B, id="rB", models=("opendde_v2",)),
    )
    named = {"model_name": "opendde_v1"}
    with pytest.raises(ValueError, match="declare runtime.source_sha"):
        opendde.prepare({"molecule": molecule(), "runtime": named}, tmp_path / "none")
    with pytest.raises(revisions.UnregisteredRevision, match="not registered"):
        opendde.prepare(
            {"molecule": molecule(), "runtime": {**named, "source_sha": "c" * 40}},
            tmp_path / "unregistered",
        )
    with pytest.raises(ValueError, match="'opendde_v1' is not registered for revision rB"):
        opendde.prepare(
            {"molecule": molecule(), "runtime": {**named, "source_sha": SHA_B}},
            tmp_path / "other",
        )
    resident = request_model({"runtime": {**named, "source_sha": SHA_A}}, tmp_path / "ok")
    assert resident["request"]["model"] == {"name": "opendde_v1"}


def test_prepare_refuses_an_unregistered_runtime_revision(tmp_path):
    spec = {"molecule": molecule(), "runtime": {"source_sha": SHA_A}}
    with pytest.raises(revisions.UnregisteredRevision, match="not registered"):
        opendde.prepare(spec, tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.fixture
def patched_registry(tmp_path, monkeypatch):
    """Point the host registry at a temporary lock; its cache is cleared before and after."""

    def install(*entries):
        path = write_lock(tmp_path / "registry-lock.json", *entries)
        monkeypatch.setattr(revisions, "lock_path", lambda tool: path)
        revisions._lock.cache_clear()

    revisions._lock.cache_clear()
    yield install
    monkeypatch.undo()
    revisions._lock.cache_clear()


def test_prepare_selects_the_model_of_the_declared_revision(tmp_path, patched_registry):
    patched_registry(
        revision(SHA_A, id="rA", models=("opendde_v1",)),
        revision(SHA_B, id="rB", models=("opendde_v2",)),
    )
    work = tmp_path / "work"
    with pytest.raises(ValueError, match="declare runtime.source_sha"):
        opendde.prepare({"molecule": molecule()}, work / "none")
    for index, (sha, name) in enumerate(((SHA_A, "opendde_v1"), (SHA_B, "opendde_v2"))):
        resident = request_model({"runtime": {"source_sha": sha}}, work / str(index))
        assert resident["request"]["model"] == {"name": name}


def test_prepare_requires_a_model_name_when_a_revision_registers_several(
    tmp_path, patched_registry
):
    patched_registry(revision(SHA_A, models=("opendde_v1", "opendde_large")))
    with pytest.raises(ValueError, match="declare runtime.model_name"):
        opendde.prepare({"molecule": molecule()}, tmp_path / "ambiguous")
    resident = request_model({"runtime": {"model_name": "opendde_large"}}, tmp_path / "named")
    assert resident["request"]["model"] == {"name": "opendde_large"}


# -- the resident threads the request's model name ------------------------------------------------


@pytest.fixture
def native_package(monkeypatch):
    """Load the adapter as the vendor process does: a synthetic package with two search roots."""
    adapter_dir = Path(opendde.__file__).parent
    package = types.ModuleType("_protrelay_native")
    package.__path__ = [str(adapter_dir), str(adapter_dir.parents[2] / "runtime" / "native")]
    monkeypatch.setitem(sys.modules, package.__name__, package)
    monkeypatch.setenv("OPENDDE_RIGID_CONTACT", "on")
    yield package
    for name in [n for n in sys.modules if n.startswith("_protrelay_native.")]:
        del sys.modules[name]


@pytest.mark.parametrize("name", ["opendde_v1", "opendde_other"])
def test_resident_verifies_and_launches_the_requested_model(
    name, tmp_path, native_package, monkeypatch, patched_registry
):
    patched_registry(revision(SHA_A, models=("opendde_v1", "opendde_other")))
    resident = importlib.import_module("_protrelay_native.resident")
    seen = {}

    class Configs(types.SimpleNamespace):
        def model_copy(self, deep=False):
            return self

    class Runner:
        def __init__(self, configs):
            self.configs = configs
            self.device = types.SimpleNamespace(type="cuda")
            self.foldcp_config = types.SimpleNamespace(enabled=False)
            self.load_checkpoint()

        def load_checkpoint(self):
            return None

    def build_inference_config(arg_str, fill_required_with_null):
        seen["arguments"] = shlex.split(arg_str)
        return Configs(dtype="bf16")

    vendor = types.SimpleNamespace(
        init_logging=lambda: None,
        build_inference_config=build_inference_config,
        InferenceRunner=Runner,
    )

    def verify_binding(binding, **kwargs):
        seen["verified"] = (binding, kwargs)
        return Path(binding["source_dir"])

    native_driver = resident._opendde_driver
    assert native_driver is not driver
    monkeypatch.setattr(native_driver, "verify_binding", verify_binding)
    monkeypatch.setattr(native_driver, "offline_runner", lambda source: vendor)
    assets = {role: {"path": f"/a/{role}", "sha256": "0" * 64, "size": 1} for role in ROLES}
    spec = {
        "molecule": molecule(),
        "runtime": {
            "source_dir": str(tmp_path),
            "source_sha": SHA_A,
            "model_name": name,
            "assets": assets,
        },
    }
    request = request_model(spec, tmp_path / "prepared")["request"]
    adapter = resident.Adapter(request)
    assert request["model"] == {"name": name}
    assert seen["verified"][1] == {"model_name": name}
    assert seen["verified"][0] == adapter.binding
    assert seen["arguments"][seen["arguments"].index("--model_name") + 1] == name

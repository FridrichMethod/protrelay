"""OpenDDE reads its registered revisions from lock.json on the host and in the vendor process."""

import contextlib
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
V2_SHA = "c6e3cdb41795fed8948e68999991c8779a642131"


def molecule():
    return Molecule(
        (Component("A", "protein", "A", "enzyme"), Component("C", "ligand", "ATP", "substrate"))
    ).to_dict()


def revision(sha, *, id="rA", api=2, checkpoint=CHECKPOINT_A, models=("opendde_v1",)):
    return {
        "id": id,
        "adapter_api": api,
        "source": {"url": "https://example.invalid/OpenDDE.git", "branch": "main", "sha": sha},
        "models": [{"id": name} for name in models],
        "artifacts": [
            {"id": "opendde.pt" if i == 0 else f"{name}.pt",
             "kind": "hf_file", "model": name, "sha256": checkpoint}
            for i, name in enumerate(models)
        ],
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
    registry = revisions.lock("opendde")
    for entry in registry.revisions:
        assert driver.registered_revision(entry.sha)["id"] == entry.id
    first = registry.revisions[0]
    assert driver.ADAPTER_API == {entry.adapter_api for entry in registry.revisions} == {2}
    assert first.model_ids == ("opendde_v2", "opendde_v1")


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
print(json.dumps([[e["source"]["sha"] for e in driver._revisions()], resident.RNG_POLICY]))
"""
    done = subprocess.run(
        [sys.executable, "-I", "-c", script, str(package_root)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == [
        [entry.sha for entry in revisions.lock("opendde").revisions],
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
    with pytest.raises(ValueError, match="registers no checkpoint digest"):
        verify(binding, lock)


def test_adapter_api_mismatch_is_refused(tmp_path, source):
    root, sha = source
    binding, digest = bind_checkpoint(tmp_path, root, sha)
    lock = write_lock(tmp_path / "lock.json", revision(sha, checkpoint=digest, api=3))
    with pytest.raises(ValueError, match=r"needs adapter_api 3.*supports \[2\]"):
        verify(binding, lock)


def test_launch_without_a_model_name_runs_the_first_registered_model(tmp_path, source):
    root, sha = source
    binding, digest = bind_checkpoint(tmp_path, root, sha)
    single = write_lock(tmp_path / "single.json", revision(sha, checkpoint=digest))
    assert driver.verify_binding(binding, lock_path=single) == root.resolve()
    several = write_lock(
        tmp_path / "several.json",
        revision(sha, checkpoint=digest, models=("opendde_v1", "opendde_large")),
    )
    assert driver.verify_binding(binding, lock_path=several) == root.resolve()
    assert verify(binding, several, "opendde_large") == root.resolve()
    empty = write_lock(tmp_path / "empty.json", revision(sha, checkpoint=digest, models=()))
    with pytest.raises(ValueError, match="registers no model"):
        driver.verify_binding(binding, lock_path=empty)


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

# The settings mapping of a prepared OpenDDE request.
SETTINGS = {
    "dtype": "bf16",
    "num_cycles": 10,
    "num_steps": 200,
    "samples_per_seed": 1,
    "guided": False,
    "use_msa": False,
    "use_kernels": "auto",
}


def test_native_arguments_take_the_model_name_from_the_caller():
    binding = {"assets": {role: {"path": f"/assets/{role}"} for role in ROLES}}
    for name in ("opendde_v1", "opendde_next"):
        args = driver.native_arguments("/in.json", "/out", binding, 3, SETTINGS, model_name=name)
        assert args[args.index("--model_name") + 1] == name
    assert "opendde_v1" not in driver.native_arguments(
        "/in.json", "/out", binding, 3, SETTINGS, model_name="opendde_next"
    )


def test_native_arguments_name_the_model_of_the_bound_revision():
    entry = driver.registered_revision(driver._revisions()[0]["source"]["sha"])
    binding = {
        "source_sha": entry["source"]["sha"],
        "assets": {role: {"path": f"/assets/{role}"} for role in ROLES},
    }
    # The packaged revision lists opendde_v2 first, so a launch that names no model runs it.
    args = driver.native_arguments("/in.json", "/out", binding, 3, SETTINGS)
    assert args[args.index("--model_name") + 1] == "opendde_v2"
    args = driver.native_arguments(
        "/in.json", "/out", binding, 3, SETTINGS, model_name="opendde_v1"
    )
    assert args[args.index("--model_name") + 1] == "opendde_v1"
    # Without a registered revision there is nothing to derive the name from.
    with pytest.raises(ValueError, match="not registered"):
        driver.native_arguments("/in.json", "/out", {**binding, "source_sha": SHA_A}, 3, SETTINGS)


def test_default_model_is_the_first_registered_model():
    entry = {"id": "r", "models": [{"id": "opendde_a"}, {"id": "opendde_b"}]}
    assert driver.selected_model(entry) == "opendde_a"
    assert driver.selected_model({"id": "r", "models": [{"id": "opendde_a"}]}) == "opendde_a"
    with pytest.raises(ValueError, match="registers no model"):
        driver.selected_model({"id": "r", "models": []})


def request_model(spec, tmp_path):
    return opendde.prepare({"molecule": molecule(), **spec}, tmp_path).settings["resident"]


def test_prepare_names_the_registered_model_of_the_packaged_revision(tmp_path):
    runtime = {"model_name": "opendde_v2"}
    # Without a declaration the request runs opendde_v2, the first model of the revision.
    omitted = ({}, {"source_sha": V2_SHA}, runtime, {**runtime, "source_sha": V2_SHA})
    for index, declared in enumerate(omitted):
        resident = request_model({"runtime": declared}, tmp_path / str(index))
        assert resident["request"]["model"]["name"] == "opendde_v2"
        assert resident["compatibility"]["model"]["name"] == "opendde_v2"
    other = request_model({"runtime": {"model_name": "opendde_v1"}}, tmp_path / "v1-weights")
    assert other["request"]["model"]["name"] == "opendde_v1"


def test_prepare_refuses_a_model_the_packaged_revision_does_not_register(tmp_path):
    for index, name in enumerate(("opendde_other", "", 3)):
        with pytest.raises(
            ValueError, match="is not registered for revision v2.0.0-2-gc6e3cdb"
        ) as caught:
            opendde.prepare(
                {"molecule": molecule(), "runtime": {"model_name": name}}, tmp_path / str(index)
            )
        assert "registered models: ['opendde_v2', 'opendde_v1']" in str(caught.value)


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
    assert resident["request"]["model"]["name"] == "opendde_v1"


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
        assert resident["request"]["model"]["name"] == name


def test_prepare_runs_the_first_model_unless_the_runtime_names_another(tmp_path, patched_registry):
    patched_registry(revision(SHA_A, models=("opendde_v1", "opendde_large")))
    resident = request_model({}, tmp_path / "first")
    assert resident["request"]["model"]["name"] == "opendde_v1"
    resident = request_model({"runtime": {"model_name": "opendde_large"}}, tmp_path / "named")
    assert resident["request"]["model"]["name"] == "opendde_large"
    patched_registry(revision(SHA_A, models=()))
    with pytest.raises(ValueError, match="registers no model"):
        opendde.prepare({"molecule": molecule()}, tmp_path / "none")


# -- the resident threads the request's model name ------------------------------------------------


@pytest.fixture
def native_package(monkeypatch):
    """Load the adapter as the vendor process does: a synthetic package with two search roots."""
    adapter_dir = Path(opendde.__file__).parent
    package = types.ModuleType("_protrelay_native")
    package.__path__ = [str(adapter_dir), str(adapter_dir.parents[2] / "runtime" / "native")]
    monkeypatch.setitem(sys.modules, package.__name__, package)
    monkeypatch.setenv("OPENDDE_RIGID_CONTACT", "on")
    # The resident writes these for its own process; restore them after each test.
    for name in ("OPENDDE_KERNEL", "LAYERNORM_TYPE", "LIFERNEL_FLASHPAIRFORMER_MEMBER"):
        monkeypatch.delenv(name, raising=False)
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
            self.model = types.SimpleNamespace(configs=configs)
            self.device = types.SimpleNamespace(type="cuda")
            self.load_checkpoint()

        def load_checkpoint(self):
            return None

    def build_inference_config(arg_str, fill_required_with_null):
        seen["arguments"] = shlex.split(arg_str)
        args = seen["arguments"]
        return Configs(dtype="bf16", model_name=args[args.index("--model_name") + 1],
                       load_checkpoint_path=args[args.index("--load_checkpoint_path") + 1])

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
    assets["checkpoint"]["sha256"] = CHECKPOINT_A
    spec = {
        "molecule": molecule(),
        "runtime": {
            "source_dir": str(tmp_path),
            "source_sha": SHA_A,
            "model_name": name,
            "assets": assets,
        },
        "settings": {"use_kernels": False},
    }
    request = request_model(spec, tmp_path / "prepared")["request"]
    adapter = resident.Adapter(request)
    assert request["model"]["name"] == name
    assert seen["verified"][1] == {"model_name": name}
    assert seen["verified"][0] == adapter.binding
    assert seen["arguments"][seen["arguments"].index("--model_name") + 1] == name


# -- the packaged v2.0.0-2-gc6e3cdb revision (adapter API 2) ---------------------------------------

V2_CHECKPOINTS = {
    "opendde_v2.pt": "7befb64c6007abc3c76bad105e9bb9ab44130eab937e82b85d4f65d4662fe492",
    "opendde_v2_co.pt": "230f9e30e3075ab31d8ccc8fabc27042b78f82d4c58202d435ddd5681c82c27d",
}
V1_CHECKPOINT = "7b826620390afad877ee2babc6a4d0df81b94d3a0be030959853d6a7da0807cc"


def revision_v2(sha, **kwargs):
    """A registered-style API 2 entry whose artifacts name the model they serve."""
    entry = revision(sha, api=2, models=("opendde_v2", "opendde_v1"), **kwargs)
    entry["artifacts"] = [
        {"id": "opendde_v2.pt", "kind": "hf_file", "model": "opendde_v2", "sha256": "3" * 64},
        {"id": "opendde_v2_co.pt", "kind": "hf_file", "model": "opendde_v2", "sha256": "4" * 64},
        {"id": "opendde.pt", "kind": "hf_file", "model": "opendde_v1", "sha256": CHECKPOINT_A},
    ]
    return entry


def test_packaged_v2_revision_registers_its_models_and_checkpoints():
    entry = revisions.lock("opendde").select(V2_SHA)
    assert entry.id == "v2.0.0-2-gc6e3cdb"
    assert (entry.adapter_api, entry.code_license) == (2, "Apache-2.0")
    assert entry.model_ids == ("opendde_v2", "opendde_v1")
    artifacts = entry.raw["artifacts"]
    assert {a["id"]: a["sha256"] for a in artifacts} == {
        **V2_CHECKPOINTS,
        "opendde.pt": V1_CHECKPOINT,
    }
    assert {a["revision"] for a in artifacts} == {"e37b53cd1a703bb96a51daa48981126721768369"}
    raw = driver.registered_revision(V2_SHA)
    assert driver.checkpoint_digests(raw, "opendde_v2") == V2_CHECKPOINTS
    assert driver.checkpoint_digests(raw, "opendde_v1") == {"opendde.pt": V1_CHECKPOINT}


@pytest.mark.parametrize(
    "name,digest,accepted",
    [
        ("opendde_v2", "3" * 64, True),
        ("opendde_v2", "4" * 64, True),
        ("opendde_v2", CHECKPOINT_A, False),
        ("opendde_v1", CHECKPOINT_A, True),
        ("opendde_v1", "3" * 64, False),
    ],
)
def test_a_checkpoint_must_be_registered_for_the_launched_model(
    tmp_path, source, name, digest, accepted
):
    root, sha = source
    binding, _ = bind_checkpoint(tmp_path, root, sha)
    real = hashlib.sha256(Path(binding["assets"]["checkpoint"]["path"]).read_bytes()).hexdigest()
    entry = revision_v2(sha)
    for artifact in entry["artifacts"]:
        if artifact["sha256"] == digest:
            artifact["sha256"] = real
    lock = write_lock(tmp_path / "lock.json", entry)
    if accepted:
        assert verify(binding, lock, name) == root.resolve()
        return
    with pytest.raises(ValueError, match="differs from") as caught:
        verify(binding, lock, name)
    assert real in str(caught.value) and f"revision {entry['id']}" in str(caught.value)


def test_native_arguments_leave_rigid_contact_to_the_native_default():
    binding = {"source_sha": V2_SHA, "assets": {r: {"path": f"/a/{r}"} for r in ROLES}}
    args = driver.native_arguments(
        "/in.json", "/out", binding, 3, SETTINGS, model_name="opendde_v1"
    )
    assert not any("rigid" in item for item in args)


def test_native_arguments_pass_the_prepared_settings_and_supply_none_of_their_own(tmp_path):
    binding = {"source_sha": V2_SHA, "assets": {r: {"path": f"/a/{r}"} for r in ROLES}}
    spec = {"settings": {"dtype": "fp32", "num_cycles": 4, "num_steps": 30, "samples_per_seed": 2}}
    settings = request_model(spec, tmp_path / "prepared")["request"]["settings"]
    args = driver.native_arguments("/in.json", "/out", binding, 3, settings)
    flags = {flag: args[args.index(flag) + 1] for flag in args if flag.startswith("--")}
    assert {
        name: flags[flag]
        for name, flag in (
            ("dtype", "--dtype"),
            ("num_cycles", "--model.N_cycle"),
            ("num_steps", "--sample_diffusion.N_step"),
            ("samples_per_seed", "--sample_diffusion.N_sample"),
            ("guided", "--sample_diffusion.guidance.enable"),
            ("use_msa", "--use_msa"),
        )
    } == {
        "dtype": "fp32",
        "num_cycles": "4",
        "num_steps": "30",
        "samples_per_seed": "2",
        "guided": "false",
        "use_msa": "false",
    }
    for name in ("dtype", "num_cycles", "num_steps", "samples_per_seed", "guided", "use_msa"):
        with pytest.raises(KeyError, match=name):
            driver.native_arguments(
                "/in.json", "/out", binding, 3, {k: v for k, v in settings.items() if k != name}
            )


def test_prepare_rejects_masked_positions_and_the_reserved_name(tmp_path):
    runtime = {"source_sha": V2_SHA, "model_name": "opendde_v2"}
    resident = request_model({"runtime": runtime}, tmp_path / "ok")
    assert resident["request"]["model"]["name"] == "opendde_v2"
    masked = Molecule((Component("A", "protein", "AXA", "enzyme"),)).to_dict()
    with pytest.raises(ValueError, match="masked backbone design position"):
        opendde.prepare({"molecule": masked, "runtime": runtime}, tmp_path / "masked")
    # The runtime reserves the job name ERR for its error directory.
    for reserved in ("err", "ERR", "Err"):
        with pytest.raises(ValueError, match="reserves the job name ERR"):
            opendde.prepare(
                {"molecule": molecule(), "name": reserved, "runtime": runtime},
                tmp_path / f"reserved-{reserved}",
            )


class FakeV2Runner:
    """The parts of the v2 InferenceRunner the resident touches."""

    def __init__(self, configs):
        self.configs = configs
        self.model = types.SimpleNamespace(configs=configs)
        self.device = types.SimpleNamespace(type="cuda")
        self.dumper = types.SimpleNamespace(base_dir=configs.dump_dir)
        self.error_dir = None
        self.jobs = []
        self.load_checkpoint()

    def load_checkpoint(self):
        return None

    def predict(self, data):
        return {"coordinate": data}

    def run_jobs(self, jobs):
        self.jobs.append(
            (jobs, self.configs.dump_dir, self.configs.seeds, self.dumper.base_dir, self.error_dir)
        )
        self.predict({"N_asym": 2, "N_token": 3, "N_atom": 4, "N_msa": 1})


class FakeConfigs(types.SimpleNamespace):
    def model_copy(self, deep=False):
        return self


def v2_resident(
    tmp_path, native_package, monkeypatch, *, share_configs=True, use_kernels=False
):
    resident = importlib.import_module("_protrelay_native.resident")
    native_driver = resident._opendde_driver
    seen = {}

    def build_inference_config(arg_str, fill_required_with_null):
        seen["arguments"] = shlex.split(arg_str)
        args = seen["arguments"]
        return FakeConfigs(
            dtype="bf16",
            model_name=args[args.index("--model_name") + 1],
            load_checkpoint_path=args[args.index("--load_checkpoint_path") + 1],
            dump_dir="/first",
            input_json_path=None,
            seeds=[],
            sorted_by_ranking_score=False,
            model=types.SimpleNamespace(N_cycle=10),
            sample_diffusion=types.SimpleNamespace(N_sample=5, N_step=200, guidance={"rigid": {"contact": "auto"}}),
            infer_setting=types.SimpleNamespace(sample_diffusion_chunk_size=5),
        )

    class Runner(FakeV2Runner):
        def __init__(self, configs):
            super().__init__(configs)
            if not share_configs:
                self.model = types.SimpleNamespace(configs=FakeConfigs())

    vendor = types.SimpleNamespace(
        init_logging=lambda: None,
        build_inference_config=build_inference_config,
        InferenceRunner=Runner,
        load_inference_jobs=lambda path: json.loads(Path(path).read_text()),
    )
    seen["vendor"] = vendor
    monkeypatch.setattr(native_driver, "verify_binding", lambda binding, **kw: Path(tmp_path))
    monkeypatch.setattr(native_driver, "offline_runner", lambda source: vendor)
    assets = {role: {"path": f"/a/{role}", "sha256": "0" * 64, "size": 1} for role in ROLES}
    assets["checkpoint"]["sha256"] = V2_CHECKPOINTS["opendde_v2.pt"]
    spec = {
        "molecule": molecule(),
        "runtime": {
            "source_dir": str(tmp_path),
            "source_sha": V2_SHA,
            "model_name": "opendde_v2",
            "assets": assets,
        },
        "settings": {"use_kernels": use_kernels},
    }
    request = request_model(spec, tmp_path / "prepared")["request"]
    return resident, seen, request


def test_resident_runs_native_guidance_defaults_and_rebinds_each_request(
    tmp_path, native_package, monkeypatch
):
    resident, seen, request = v2_resident(tmp_path, native_package, monkeypatch)
    adapter = resident.Adapter(request)
    assert not any("rigid" in item for item in seen["arguments"])
    assert os.environ["OPENDDE_RIGID_CONTACT"] == "on"  # the resident never writes the variable
    job = [{"name": "sample", "sequences": [], "modelSeeds": [request["seed"]]}]
    Path(request["input"]).write_text(json.dumps(job))
    for index in range(2):
        again = {**request, "out": str(tmp_path / f"out{index}"), "seed": 7 + index}
        again["settings"] = {
            **request["settings"],
            "samples_per_seed": index + 1,
            "guided": bool(index),
        }
        metrics = adapter.predict(again)
        _, dump_dir, seeds, base_dir, error_dir = adapter.runner.jobs[-1]
        assert (dump_dir, seeds, base_dir) == (again["out"], [7 + index], again["out"])
        assert error_dir == str(Path(again["out"]) / "ERR")
        assert adapter.runner.configs.sample_diffusion.guidance["enable"] is bool(index)
        assert metrics["rigid_contact"] == "auto"
        assert metrics["resolved_model"] == request["model"]
        assert metrics["native_features"] == {
            "sample_name": "sample",
            "N_asym": 2,
            "N_token": 3,
            "N_atom": 4,
            "N_msa": 1,
        }
        assert metrics["dump_dir"] == again["out"] and metrics["seeds"] == [7 + index]
        assert metrics["samples_per_seed"] == again["settings"]["samples_per_seed"]


@pytest.mark.parametrize(
    ("route", "triangle", "switch"),
    [
        ("opendde_kernel", "cuequivariance", "1"),
        ("cuequivariance", "cuequivariance", "0"),
        ("reference", "torch", "0"),
    ],
)
def test_resident_holds_the_native_kernel_context_only_on_its_route(
    route, triangle, switch, tmp_path, native_package, monkeypatch
):
    resident, seen, request = v2_resident(
        tmp_path, native_package, monkeypatch, use_kernels="auto"
    )
    assert request["use_kernels"] == "auto"
    selection = {
        "selected_route": route,
        "selected_kernel_backend": "reference" if route == "reference" else "fused",
        "selected_dtype": "bf16",
        "device": {"cc": [9, 0]},
    }
    monkeypatch.setattr(resident._kernel_policy, "resident_decision", lambda request: selection)
    cuda = types.SimpleNamespace(get_device_capability=lambda index: (9, 0))
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))
    order = []
    vendor = seen["vendor"]
    runner_type = vendor.InferenceRunner

    class Runner(runner_type):
        def __init__(self, configs):
            order.append("runner")
            super().__init__(configs)

    @contextlib.contextmanager
    def context(configs):
        order.append(("context", os.environ["OPENDDE_KERNEL"]))
        yield
        order.append("released")

    vendor.InferenceRunner = Runner
    vendor.opendde_kernel_inference_context = context
    monkeypatch.setattr(
        resident._native_core, "require_packaged_core", lambda: order.append("checked")
    )
    adapter = resident.Adapter(request)
    arguments = seen["arguments"]
    assert arguments[arguments.index("--triangle_attention") + 1] == triangle
    assert arguments[arguments.index("--triangle_multiplicative") + 1] == triangle
    assert os.environ["OPENDDE_KERNEL"] == switch
    assert os.environ["LAYERNORM_TYPE"] == "torch"
    assert adapter.route == route
    if route == "opendde_kernel":
        # Checked, then entered before the runner exists, and still held once it is built.
        assert order == ["checked", ("context", "1"), "runner"]
        assert os.environ["LIFERNEL_FLASHPAIRFORMER_MEMBER"] == "sm90"
    else:
        assert order == ["runner"]
        assert "LIFERNEL_FLASHPAIRFORMER_MEMBER" not in os.environ


def stand_in_modules(monkeypatch, calls):
    """Stub torch, cuEquivariance and OpenDDE-Kernel; the receipt writer is the real one."""

    class Mode:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    cuda = types.SimpleNamespace(
        get_device_capability=lambda index: (9, 0),
        synchronize=lambda: None,
        max_memory_allocated=lambda: 1,
        max_memory_reserved=lambda: 2,
    )
    report = {
        "families": {"flashpairformer": {"member": "sm90", "reason": "native", "rejected": []}},
        "import_errors": {},
    }
    modules = {
        "torch": types.SimpleNamespace(cuda=cuda, Tensor=type("Tensor", (), {})),
        "torch.utils": types.ModuleType("torch.utils"),
        "torch.utils._python_dispatch": types.SimpleNamespace(TorchDispatchMode=Mode),
        "cuequivariance_torch.primitives.triangle": types.ModuleType("triangle"),
        "opendde_kernel": types.SimpleNamespace(arch=types.SimpleNamespace(report=lambda i: report)),
        "opendde_kernel.ops": types.ModuleType("opendde_kernel.ops"),
        "opendde_kernel.ops.flashpairformer_attention": types.SimpleNamespace(
            flashpairformer_attention_calls=lambda: dict(calls)
        ),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)


def test_resident_writes_the_opendde_kernel_dispatch_into_the_compute_receipt(
    tmp_path, native_package, monkeypatch
):
    resident, seen, request = v2_resident(
        tmp_path, native_package, monkeypatch, use_kernels="auto"
    )
    calls = {"inference": 0}
    stand_in_modules(monkeypatch, calls)
    selection = {
        "selected_route": "opendde_kernel",
        "selected_kernel_backend": "fused",
        "selected_dtype": "bf16",
        "device": {"cc": [9, 0]},
    }
    monkeypatch.setattr(resident._kernel_policy, "resident_decision", lambda request: selection)
    monkeypatch.setattr(resident._kernel_policy, "bind_resident_selection", lambda *a: None)
    vendor = seen["vendor"]

    class Runner(vendor.InferenceRunner):
        def predict(self, data):
            calls["sm90"] = calls.get("sm90", 0) + 3
            return super().predict(data)

    vendor.InferenceRunner = Runner
    vendor.opendde_kernel_inference_context = lambda configs: contextlib.nullcontext()
    monkeypatch.setattr(resident._native_core, "require_packaged_core", lambda: None)
    Path(request["input"]).write_text(json.dumps([{"name": "sample"}]))
    metrics = resident.Adapter(request).predict(request)
    assert metrics["kernel_route"] == "opendde_kernel"
    receipt = json.loads((Path(request["out"]).parent / "native-compute.json").read_text())
    assert receipt["effective_kernel_backend"] == "mixed"
    observed = receipt["native_reports"]["opendde_kernel"]
    assert observed["flashpairformer_calls"] == {"inference": 0, "sm90": 3}
    assert observed["families"]["flashpairformer"]["member"] == "sm90"


def test_resident_names_the_dtype_a_compute_capability_7_device_needs(
    tmp_path, native_package, monkeypatch
):
    resident, _, request = v2_resident(tmp_path, native_package, monkeypatch, use_kernels="auto")
    selection = {"selected_route": "reference", "selected_dtype": "fp32", "device": {"cc": [7, 0]}}
    monkeypatch.setattr(resident._kernel_policy, "resident_decision", lambda request: selection)
    with pytest.raises(ValueError, match=r"compute capability 7\.0.*request dtype fp32"):
        resident.Adapter(request)


def test_resident_refuses_a_runner_that_no_longer_shares_its_config(
    tmp_path, native_package, monkeypatch
):
    resident, _, request = v2_resident(tmp_path, native_package, monkeypatch, share_configs=False)
    with pytest.raises(RuntimeError, match="share one config object"):
        resident.Adapter(request)


def test_resident_requires_exactly_one_native_job(tmp_path, native_package, monkeypatch):
    resident, _, request = v2_resident(tmp_path, native_package, monkeypatch)
    adapter = resident.Adapter(request)
    Path(request["input"]).write_text(json.dumps([{"name": "a"}, {"name": "b"}]))
    with pytest.raises(RuntimeError, match="expected one job"):
        adapter.predict(request)


def test_default_and_selected_model_agree_between_alignment_and_prepare(tmp_path):
    from protrelay.execution.alignment import align

    spec = {"molecule": molecule()}
    for selected in ("opendde_v1", "opendde_v2"):
        protocol = {"model": selected}
        diagnostics = align("opendde", spec, protocol)
        assert any(d.code == "model_conflict" for d in diagnostics) == (selected != "opendde_v2")
        assert not [
            d for d in align("opendde", spec, protocol, {"source": {"model_name": selected}})
            if d.severity == "error"
        ]
        prepared = opendde.prepare({**spec, "runtime": {"model_name": selected}}, tmp_path / selected)
        assert opendde.collect(prepared, "m").metadata["resolved_model"] == {
            "name": selected, "source_sha": V2_SHA
        }


def test_checkpoint_is_part_of_task_prediction_and_resident_identity(tmp_path, opendde_fixture_bindings):
    from protrelay.contracts import wire
    from protrelay.execution import model_asset_fingerprint
    from protrelay.execution.worker import task_identity
    from protrelay.pipeline import prediction_id
    from protrelay.runtime import Binding

    mol = Molecule.from_dict(molecule())
    keys = []
    with opendde_fixture_bindings() as fixtures:
        for checkpoint, registered_digest in V2_CHECKPOINTS.items():
            binding = fixtures[checkpoint]
            observed = Binding.parse({**binding, "kind": "executable", "entrypoint": "python"}).check_assets()
            digest = observed["checkpoint"]
            assert digest != registered_digest
            protocol = {"dtype": "bf16", "model_assets": model_asset_fingerprint(binding)}
            spec = {"molecule": mol.to_dict()}
            shard = wire.tag({
                "shard_id": "s", "tool": "opendde", "members": [{"member_id": "m", "spec": spec}],
                "protocol": protocol,
            }, "shard")
            runtime = {**binding["native"], "assets": binding["assets"]}
            inv = opendde.prepare({**spec, "runtime": runtime}, tmp_path / checkpoint)
            assert opendde.collect(inv, "m").metadata["resolved_model"] == {
                "name": "opendde_v2", "source_sha": V2_SHA, "checkpoint_sha256": digest
            }
            keys.append((task_identity(shard), prediction_id(mol, protocol),
                         inv.settings["resident"]["compatibility"]))
    for general, co in zip(*keys, strict=True):
        assert general != co


def test_resident_refuses_a_different_checkpoint_before_rebinding(tmp_path, native_package, monkeypatch):
    resident, _, request = v2_resident(tmp_path, native_package, monkeypatch)
    adapter = resident.Adapter(request)
    other = copy.deepcopy(request)
    other["runtime"]["assets"]["checkpoint"]["sha256"] = V2_CHECKPOINTS["opendde_v2_co.pt"]
    with pytest.raises(ValueError, match="binding changed"):
        adapter.predict(other)
    assert not adapter.runner.jobs


def test_prepare_refuses_a_checkpoint_for_a_different_model_before_writing(tmp_path):
    assets = {role: {"path": f"/weights/{role}", "size": 1, "sha256": V1_CHECKPOINT}
              for role in ROLES}
    with pytest.raises(ValueError, match="checkpoint sha256.*opendde_v2"):
        request_model({"runtime": {"source_sha": V2_SHA, "assets": assets}}, tmp_path)
    assert not list(tmp_path.iterdir())


def test_prepare_bounds_the_seed_as_required_by_native_rng(tmp_path):
    request_model({"seed": 2**32 - 1}, tmp_path / "last")
    with pytest.raises(ValueError, match="32-bit"):
        request_model({"seed": 2**32}, tmp_path / "outside")



@pytest.mark.parametrize("field", ["model", "model_name", "source_sha"])
def test_model_selection_at_an_unread_field_is_refused(field, tmp_path):
    from protrelay.execution.alignment import align

    spec = {"molecule": molecule(), field: "opendde_v1"}
    with pytest.raises(ValueError, match=field):
        opendde.prepare(spec, tmp_path)
    assert any(d.subject == field and d.severity == "error" for d in align("opendde", spec, {}))


@pytest.mark.parametrize("fingerprint", [None, "abc", "G" * 64])
def test_registration_requires_the_model_asset_fingerprint(fingerprint, tmp_path):
    from protrelay.contracts import wire
    from protrelay.execution import Coordinator, preflight

    protocol = {"dtype": "bf16"}
    if fingerprint is not None:
        protocol["model_assets"] = fingerprint
    shard = wire.tag({
        "shard_id": "s", "tool": "opendde", "protocol": protocol,
        "members": [{"member_id": "m", "spec": {"molecule": molecule()}}],
        "requirements": {"size": 1, "stageable_sites": ["cpu"]},
    }, "shard")
    with pytest.raises(ValueError, match="model_assets"):
        Coordinator(tmp_path / "campaign.sqlite").register(shard)
    assert any(d.severity == "error" and "model_assets" in d.message for d in preflight(shard))

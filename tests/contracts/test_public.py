import http.server
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest

from protrelay import provision, revisions
from protrelay.cli import main
from protrelay.contracts import Artifact, Component, Molecule, file_digest
from protrelay.tools import TOOLS, adapter

# The standard resolution set: examples/resolutions/<tool>/<revision id>/<label>/.
RESOLUTIONS = Path(__file__).resolve().parents[2] / "examples" / "resolutions"
SHA_ONE, SHA_TWO, SHA_UNREGISTERED = "1" * 40, "2" * 40, "3" * 40
TREE, PYPROJECT = "4" * 40, "5" * 64


def test_registry_is_complete_and_target_independent(capsys):
    main(["tools"])
    rows = json.loads(capsys.readouterr().out)
    assert {row["name"] for row in rows} == {
        "rfd4",
        "bindcraft2",
        "boltzgen",
        "pxdesign",
        "ligandmpnn",
        "colabfold",
        "esmfold2-fast",
        "esmfold2-full",
        "boltz",
        "protenix",
        "opendde",
        "bioemu2",
        "esm3dg",
        "saprotdg",
    }
    for name in TOOLS:
        api = adapter(name)
        assert callable(api.prepare) and callable(api.collect)


def test_artifact_bytes_and_molecular_instances(tmp_path):
    path = tmp_path / "native"
    path.write_bytes(b"first")
    artifact = Artifact.from_path("backbone", path)
    assert artifact.verify() == path
    path.write_bytes(b"second")
    with pytest.raises(ValueError):
        artifact.verify()
    component = Component("A", "protein", "AAA", "enzyme")
    with pytest.raises(ValueError):
        Molecule((component, component))


def test_install_plan_instructions_and_resolution_backend(capsys):
    assert set(provision.BACKENDS) <= set(TOOLS)
    for tool in TOOLS:
        plan = provision.install_plan(tool)
        assert plan["tool"] == tool and plan["instructions"].strip()
        backend = provision.BACKENDS.get(tool)
        assert plan["resolution_backend"] == (None if backend is None else backend.name)
    assert provision.install_plan("rfd4")["resolution_backend"] == "rfd4-proteina"
    assert provision.install_plan("bindcraft2")["resolution_backend"] == "bindcraft2"
    assert provision.install_plan("colabfold")["resolution_backend"] is None
    main(["install", "rfd4"])
    plan = json.loads(capsys.readouterr().out)
    assert plan["tool"] == "rfd4" and plan["resolution_backend"] == "rfd4-proteina"
    assert "locked_profiles" not in plan
    assert plan["revisions"] and all(
        set(row) == {"id", "source_sha", "adapter_api"} for row in plan["revisions"]
    )


def test_collect_checks_exact_model_variant(tmp_path):
    invocation = tmp_path / "invocation.json"
    invocation.write_text(json.dumps({"tool": "esmfold2-fast", "argv": [], "cwd": str(tmp_path)}))
    with pytest.raises(SystemExit) as error:
        main(["collect", "esmfold2-full", str(invocation), "--member", "one"])
    assert error.value.code == 2


# A synthetic resolution: requirements in the format `uv pip compile --generate-hashes` writes
# and a Conda explicit file, both pinned by sha256. Nothing is downloaded from these URLs.
SYNTHETIC_REQUIREMENTS = (
    "# A synthetic lock\n"
    "alpha_pkg==1.0 \\\n"
    f"    --hash=sha256:{'a' * 64}\n"
    "beta==2.0.post1 \\\n"
    f"    --hash=sha256:{'b' * 64} \\\n"
    f"    --hash=sha256:{'c' * 64}\n"
)
SYNTHETIC_PACKAGES = {"alpha-pkg": "1.0", "beta": "2.0.post1"}
CONDA_PACKAGES = (
    ("https://conda.example.org/linux-64/python-3.12.0-h0_0.conda", "d" * 64),
    ("https://conda.example.org/linux-64/uv-0.13.6-h0_0.conda", "e" * 64),
)
CONDA_NAMES = ("python", "uv")
SYNTHETIC_EXPLICIT = "# platform: linux-64\n@EXPLICIT\n" + "".join(
    f"{url}#{digest}\n" for url, digest in CONDA_PACKAGES
)


def write_resolution(
    directory,
    *,
    requirements=SYNTHETIC_REQUIREMENTS,
    explicit=SYNTHETIC_EXPLICIT,
    drop=(),
    **fields,
):
    """Write a valid synthetic rfd4 resolution of revision SHA_ONE labeled 'my-label'.

    ``fields`` replace or add keys of resolution.json and the keys in ``drop`` are removed.
    The recorded file digests are those of the ``requirements`` and ``explicit`` texts given.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "requirements.txt").write_text(requirements)
    (directory / "conda-explicit.txt").write_text(explicit)
    record = {
        "schema_version": 1,
        "backend": "rfd4-proteina",
        "gpu_validation": "pending",
        "profile": "my-label",
        "source_sha": SHA_ONE,
        "source_tree": TREE,
        "pyproject_sha256": PYPROJECT,
        "requirements_sha256": file_digest(directory / "requirements.txt"),
        "conda_explicit_sha256": file_digest(directory / "conda-explicit.txt"),
        "packages": dict(SYNTHETIC_PACKAGES),
        "conda_packages": [
            {"name": name, "url": url, "sha256": digest}
            for name, (url, digest) in zip(CONDA_NAMES, CONDA_PACKAGES, strict=True)
        ],
        "policy": {"torch_backend": None, "extra": None},
        **fields,
    }
    for key in drop:
        del record[key]
    (directory / "resolution.json").write_text(json.dumps(record, indent=2) + "\n")
    return directory


@pytest.fixture
def example_resolution():
    """The first resolution of the standard set beside the tests."""
    found = sorted(RESOLUTIONS.glob("*/*/*/resolution.json")) if RESOLUTIONS.is_dir() else []
    if not found:
        pytest.skip("no example resolution beside the tests")
    path = found[0]
    return SimpleNamespace(
        tool=path.parts[-4],
        directory=path.parent,
        record=json.loads(path.read_text()),
        digest=file_digest(path),
    )


@pytest.fixture
def two_revision_registry(tmp_path, monkeypatch):
    """Register a toy two-revision lock under the rfd4 label."""
    document = {
        "schema_version": 2,
        "revisions": [
            {"id": "r1", "adapter_api": 1, "source": {"sha": SHA_ONE}},
            {"id": "r2", "adapter_api": 1, "source": {"sha": SHA_TWO}},
        ],
    }
    directory = tmp_path / "registry"
    directory.mkdir()
    path = directory / "lock.json"
    path.write_text(json.dumps(document))
    real = revisions.lock_path
    monkeypatch.setattr(revisions, "lock_path", lambda tool: path if tool == "rfd4" else real(tool))
    revisions._lock.cache_clear()
    yield SimpleNamespace(path=path, document=document)
    revisions._lock.cache_clear()


@pytest.fixture
def server(tmp_path, monkeypatch):
    """Serve tmp_path/served over HTTP on 127.0.0.1 and log every path requested."""
    root = tmp_path / "served"
    root.mkdir()
    requested = []

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(root), **kwargs)

        def do_GET(self):
            requested.append(self.path)
            super().do_GET()

        def log_message(self, *args):
            pass

    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.setenv(name, "127.0.0.1")
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    host = f"127.0.0.1:{httpd.server_address[1]}"
    try:
        yield SimpleNamespace(root=root, host=host, base=f"http://{host}", requested=requested)
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=10)


class Reached(Exception):
    """Raised by a stand-in to show that install_runtime got that far."""


def stub_identity(monkeypatch, source_sha, source_tree=TREE, pyproject_sha256=PYPROJECT):
    """Stand in for the Git inspection of the source checkout."""
    identity = {
        "source_sha": source_sha,
        "source_tree": source_tree,
        "pyproject_sha256": pyproject_sha256,
    }
    monkeypatch.setattr(
        provision, "source_identity", lambda source, project="pyproject.toml": dict(identity)
    )


def stub_build(monkeypatch):
    """Stand in for conda and uv; record the commands run and the packages installed."""
    calls = SimpleNamespace(run=[], packages=[])
    monkeypatch.setattr(
        provision,
        "subprocess",
        SimpleNamespace(run=lambda command, **kwargs: calls.run.append(command)),
    )
    monkeypatch.setattr(
        provision,
        "_install_packages",
        lambda record, requirements, *args: calls.packages.append((record, requirements)),
    )
    return calls


def watch_staging(monkeypatch):
    """Stop install_runtime where it would read the resolution; return the locations reached."""
    staged = []

    def stage(location, expected_sha256, staging):
        staged.append(location)
        raise Reached

    monkeypatch.setattr(provision, "stage_resolution", stage)
    return staged


def checkout(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    return source


def test_install_plan_lists_every_registered_revision():
    for tool in TOOLS:
        plan = provision.install_plan(tool)
        registry = revisions.lock(tool)
        assert set(plan) == {"tool", "instructions", "resolution_backend", "revisions", "lock"}
        assert plan["lock"] == json.loads(revisions.lock_path(tool).read_text())
        if registry is None:
            assert tool in revisions.NO_REVISIONS
            assert plan["revisions"] == []
            continue
        assert plan["revisions"] == [
            {"id": revision.id, "source_sha": revision.sha, "adapter_api": revision.adapter_api}
            for revision in registry.revisions
        ]


def test_install_plan_with_several_revisions(two_revision_registry):
    plan = provision.install_plan("rfd4")
    assert plan["resolution_backend"] == "rfd4-proteina"
    assert plan["revisions"] == [
        {"id": "r1", "source_sha": SHA_ONE, "adapter_api": 1},
        {"id": "r2", "source_sha": SHA_TWO, "adapter_api": 1},
    ]
    assert plan["lock"] == two_revision_registry.document
    plan["lock"]["revisions"].clear()
    assert revisions.lock("rfd4").raw == two_revision_registry.document


def test_install_runtime_builds_and_resumes_from_an_example_resolution(
    example_resolution, tmp_path, monkeypatch
):
    tool, directory = example_resolution.tool, example_resolution.directory
    record, digest = example_resolution.record, example_resolution.digest
    assert provision.validate_resolution(tool, directory) == record
    source = checkout(tmp_path)
    destination = tmp_path / "environment"
    stub_identity(
        monkeypatch, record["source_sha"], record["source_tree"], record["pyproject_sha256"]
    )
    calls = stub_build(monkeypatch)
    binding = provision.install_runtime(tool, directory, source, destination)

    marker = {"source": str(source.resolve()), "resolution": digest, "profile": record["profile"]}
    marker_bytes = (json.dumps(marker, indent=2) + "\n").encode()
    assert (destination / "installation.json").read_bytes() == marker_bytes
    copies = destination / "resolution"
    assert sorted(path.name for path in copies.iterdir()) == sorted(provision.RESOLUTION_FILES)
    for name in provision.RESOLUTION_FILES:
        assert (copies / name).read_bytes() == (directory / name).read_bytes()
    assert binding == {
        "kind": "conda",
        "entrypoint": revisions.lock(tool).entry or "python",
        "prefix": str(destination / "prefix"),
        "source": {
            "checkout": str(source.resolve()),
            "revision": record["source_sha"],
            "resolution": {"profile": record["profile"], "sha256": digest},
        },
    }
    assert json.loads((destination / "binding.json").read_text()) == binding
    create = ["conda", "create", "-y", "--prefix", str(destination / "prefix")]
    assert calls.run == [[*create, "--file", str(copies / "conda-explicit.txt")]]
    assert calls.packages == [(record, copies / "requirements.txt")]

    assert provision.install_runtime(tool, directory, source, destination) == binding
    assert (destination / "installation.json").read_bytes() == marker_bytes

    for name in provision.RESOLUTION_FILES:
        kept = copies / name
        original = kept.read_bytes()
        kept.write_bytes(original + b"\n")
        with pytest.raises(ValueError, match="differs from the resolution of this installation"):
            provision.install_runtime(tool, directory, source, destination)
        assert kept.read_bytes() == original + b"\n"
        kept.write_bytes(original)

    shutil.rmtree(copies)
    assert provision.install_runtime(tool, directory, source, destination) == binding
    for name in provision.RESOLUTION_FILES:
        assert (copies / name).read_bytes() == (directory / name).read_bytes()

    for name in provision.RESOLUTION_FILES:
        kept = copies / name
        original = kept.read_bytes()
        twin = tmp_path / f"twin-{name}"
        twin.write_bytes(original)
        kept.unlink()
        kept.symlink_to(twin)
        with pytest.raises(ValueError, match="is not a regular file"):
            provision.install_runtime(tool, directory, source, destination)
        assert kept.is_symlink()
        kept.unlink()
        kept.mkdir()
        with pytest.raises(ValueError, match="is not a regular file"):
            provision.install_runtime(tool, directory, source, destination)
        kept.rmdir()
        kept.write_bytes(original)

    shutil.rmtree(copies)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    copies.symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(ValueError, match="is not a directory of this installation"):
        provision.install_runtime(tool, directory, source, destination)
    assert list(elsewhere.iterdir()) == []
    copies.unlink()
    copies.write_text("not a directory")
    with pytest.raises(ValueError, match="is not a directory of this installation"):
        provision.install_runtime(tool, directory, source, destination)
    copies.unlink()
    assert provision.install_runtime(tool, directory, source, destination) == binding

    relabeled = tmp_path / "relabeled"
    shutil.copytree(directory, relabeled)
    (relabeled / "resolution.json").write_text(json.dumps({**record, "profile": "relabeled"}))
    with pytest.raises(ValueError, match="Destination contains another installation"):
        provision.install_runtime(tool, relabeled, source, destination)
    assert (destination / "installation.json").read_bytes() == marker_bytes


def test_install_runtime_takes_the_path_of_resolution_json_and_checks_its_sha256(
    example_resolution, tmp_path, monkeypatch
):
    tool, directory = example_resolution.tool, example_resolution.directory
    record, digest = example_resolution.record, example_resolution.digest
    source = checkout(tmp_path)
    stub_identity(
        monkeypatch, record["source_sha"], record["source_tree"], record["pyproject_sha256"]
    )
    stub_build(monkeypatch)
    wrong = "0" * 64
    with pytest.raises(ValueError, match=f"resolution.json has sha256 {digest}, expected {wrong}"):
        provision.install_runtime(tool, directory, source, tmp_path / "envs" / "x", wrong)
    for malformed in (digest.upper(), digest[:-1]):
        with pytest.raises(ValueError, match="sha256 must be 64 lowercase hex digits"):
            provision.install_runtime(tool, directory, source, tmp_path / "envs" / "x", malformed)
    assert not (tmp_path / "envs").exists()

    location = directory / "resolution.json"
    by_path = provision.install_runtime(tool, location, source, tmp_path / "by-path")
    pinned = provision.install_runtime(tool, str(location), source, tmp_path / "pinned", digest)
    by_directory = provision.install_runtime(tool, directory, source, tmp_path / "dir", digest)
    assert by_path["source"] == pinned["source"] == by_directory["source"]
    assert by_path["source"]["resolution"] == {"profile": record["profile"], "sha256": digest}
    markers = {
        (tmp_path / name / "installation.json").read_bytes()
        for name in ("by-path", "pinned", "dir")
    }
    assert len(markers) == 1


@pytest.mark.parametrize("tool", sorted(set(TOOLS) - set(provision.BACKENDS)))
def test_install_runtime_refuses_other_tools_before_reading_anything(tool, tmp_path, monkeypatch):
    def forbidden(source):
        raise AssertionError("the source checkout was inspected")

    monkeypatch.setattr(provision, "source_identity", forbidden)
    staged = watch_staging(monkeypatch)
    message = f"Use the upstream installation recipe for {tool}"
    with pytest.raises(ValueError, match=message):
        provision.install_runtime(
            tool, tmp_path / "missing", tmp_path / "missing-source", tmp_path / "envs" / "x"
        )
    with pytest.raises(ValueError, match=message):
        provision.validate_resolution(tool, tmp_path / "missing")
    assert staged == [] and not (tmp_path / "envs").exists()


@pytest.mark.parametrize("tool", sorted(provision.BACKENDS))
def test_install_runtime_refuses_an_unregistered_checkout_before_reading_the_resolution(
    tool, tmp_path, monkeypatch
):
    source = checkout(tmp_path)
    stub_identity(monkeypatch, SHA_UNREGISTERED)
    staged = watch_staging(monkeypatch)
    registered = ", ".join(f"{r.id}={r.sha}" for r in revisions.lock(tool).revisions)
    with pytest.raises(revisions.UnregisteredRevision) as error:
        provision.install_runtime(tool, tmp_path / "missing", source, tmp_path / "envs" / "x")
    assert f"registered: {registered}" in str(error.value)
    assert staged == [] and not (tmp_path / "envs").exists()


def test_install_runtime_requires_an_adapter_api_the_adapter_serves(
    two_revision_registry, tmp_path, monkeypatch
):
    two_revision_registry.document["revisions"][0]["adapter_api"] = 2
    two_revision_registry.path.write_text(json.dumps(two_revision_registry.document))
    revisions._lock.cache_clear()
    staged = watch_staging(monkeypatch)
    stub_identity(monkeypatch, SHA_ONE)
    source = checkout(tmp_path)
    with pytest.raises(ValueError, match=r"needs adapter_api 2; this adapter serves \[1\]"):
        provision.install_runtime("rfd4", tmp_path / "missing", source, tmp_path / "envs" / "x")
    assert staged == [] and not (tmp_path / "envs").exists()


@pytest.mark.parametrize("head", [SHA_ONE, SHA_TWO])
def test_install_runtime_builds_a_resolution_of_the_head_revision(
    head, two_revision_registry, tmp_path, monkeypatch
):
    resolution = write_resolution(tmp_path / "resolution", source_sha=head)
    digest = file_digest(resolution / "resolution.json")
    source = checkout(tmp_path)
    stub_identity(monkeypatch, head)
    stub_build(monkeypatch)
    binding = provision.install_runtime("rfd4", resolution, source, tmp_path / "environment")
    assert binding["source"] == {
        "checkout": str(source.resolve()),
        "revision": head,
        "resolution": {"profile": "my-label", "sha256": digest},
    }
    marker = json.loads((tmp_path / "environment" / "installation.json").read_text())
    assert marker == {"source": str(source.resolve()), "resolution": digest, "profile": "my-label"}


@pytest.mark.parametrize(
    ("field", "resolved"),
    [("source_sha", SHA_TWO), ("source_tree", "6" * 40), ("pyproject_sha256", "7" * 64)],
)
def test_install_runtime_refuses_a_resolution_resolved_for_another_checkout(
    field, resolved, two_revision_registry, tmp_path, monkeypatch
):
    resolution = write_resolution(tmp_path / "resolution", **{field: resolved})
    source = checkout(tmp_path)
    stub_identity(monkeypatch, SHA_ONE)
    calls = stub_build(monkeypatch)
    with pytest.raises(ValueError, match=f"{field} differ$") as error:
        provision.install_runtime("rfd4", resolution, source, tmp_path / "envs" / "x")
    message = str(error.value)
    assert "'my-label'" in message and f"not for the checkout at r1 ({SHA_ONE})" in message
    assert not (tmp_path / "envs").exists()
    assert calls.run == [] and calls.packages == []


def test_a_resolution_of_an_unregistered_revision_is_refused(
    two_revision_registry, tmp_path, monkeypatch
):
    resolution = write_resolution(tmp_path / "resolution", source_sha=SHA_UNREGISTERED)
    registered = f"registered: r1={SHA_ONE}, r2={SHA_TWO}"
    with pytest.raises(revisions.UnregisteredRevision, match=registered):
        provision.validate_resolution("rfd4", resolution)
    stub_identity(monkeypatch, SHA_ONE)
    calls = stub_build(monkeypatch)
    with pytest.raises(revisions.UnregisteredRevision, match=SHA_UNREGISTERED):
        provision.install_runtime("rfd4", resolution, checkout(tmp_path), tmp_path / "envs" / "x")
    assert not (tmp_path / "envs").exists() and calls.run == []


@pytest.mark.parametrize(
    ("label", "policy"),
    [
        ("my-label", {"torch_backend": None, "extra": None}),
        ("cuda12", {"torch_backend": "cu128", "extra": "cuda12"}),
        ("A.b_c+d-1", {"torch_backend": "cpu", "extra": None}),
    ],
)
def test_validate_resolution_takes_any_label(label, policy, two_revision_registry, tmp_path):
    directory = write_resolution(tmp_path / "resolution", profile=label, policy=policy)
    record = provision.validate_resolution("rfd4", str(directory))
    assert record == json.loads((directory / "resolution.json").read_text())
    assert record["profile"] == label


def edited(name, text):
    """A valid resolution whose ``name`` file gains ``text`` after its digest was recorded."""

    def make(directory):
        write_resolution(directory)
        with (directory / name).open("a") as stream:
            stream.write(text)

    return make


def raw(text):
    """A valid resolution whose resolution.json is ``text``."""

    def make(directory):
        write_resolution(directory)
        (directory / "resolution.json").write_text(text)

    return make


def duplicated(directory):
    write_resolution(directory)
    path = directory / "resolution.json"
    path.write_text('{"profile": "other",' + path.read_text()[1:])


REQUIRED_KEYS = (
    "schema_version",
    "backend",
    "gpu_validation",
    "profile",
    "source_sha",
    "source_tree",
    "pyproject_sha256",
    "requirements_sha256",
    "conda_explicit_sha256",
    "packages",
    "conda_packages",
    "policy",
)
FIRST_URL, FIRST_DIGEST = CONDA_PACKAGES[0]
REQUIREMENTS_REFUSED = "Runtime requirements must be exact, SHA256-locked packages"
CONDA_REFUSED = "Conda explicit packages must be https URLs pinned by sha256"
LABEL_REFUSED = "resolution.json profile must be a label"
POLICY_REFUSED = "resolution.json policy must be an object whose torch_backend and extra"
SCHEMA_REFUSED = "resolution.json schema_version must be the integer 1"


def case(make, message, name):
    return pytest.param(make, message, id=name)


INVALID_RESOLUTIONS = [
    case(
        lambda d: write_resolution(d, backend="bindcraft2"),
        "backend must be 'rfd4-proteina'",
        "backend",
    ),
    case(lambda d: write_resolution(d, schema_version=2), SCHEMA_REFUSED, "schema-2"),
    case(lambda d: write_resolution(d, schema_version=True), SCHEMA_REFUSED, "schema-true"),
    case(lambda d: write_resolution(d, schema_version="1"), SCHEMA_REFUSED, "schema-string"),
    case(lambda d: write_resolution(d, schema_version=1.0), SCHEMA_REFUSED, "schema-float"),
    case(
        lambda d: write_resolution(d, gpu_validation="passed"),
        "resolution.json gpu_validation must be 'pending'",
        "gpu-validation",
    ),
    *(
        case(lambda d, label=label: write_resolution(d, profile=label), LABEL_REFUSED, f"label-{n}")
        for n, label in enumerate(
            ["", "-cuda", ".cuda", "cuda 12", "cuda/12", "cuda12\n", 12, None]
        )
    ),
    *(
        case(
            lambda d, key=key: write_resolution(d, drop=(key,)),
            f"resolution.json {key} must be",
            f"missing-{key}",
        )
        for key in REQUIRED_KEYS
    ),
    case(
        lambda d: write_resolution(d, source_sha="AB" * 20),
        "source_sha must be 40 lowercase",
        "sha-case",
    ),
    case(
        lambda d: write_resolution(d, pyproject_sha256="5" * 63),
        "pyproject_sha256 must be 64",
        "short-digest",
    ),
    case(raw("[]"), "resolution.json must be a JSON object", "json-array"),
    case(raw("null"), "resolution.json must be a JSON object", "json-null"),
    case(raw('"resolution"'), "resolution.json must be a JSON object", "json-string"),
    case(raw("{"), "resolution.json is not valid JSON", "json-truncated"),
    case(duplicated, "resolution.json is not valid JSON", "duplicate-key"),
    case(
        edited("requirements.txt", "# edited\n"),
        "requirements.txt differs from the requirements_sha256",
        "requirements-digest",
    ),
    case(
        edited("conda-explicit.txt", "# edited\n"),
        "conda-explicit.txt differs from the conda_explicit_sha256",
        "conda-digest",
    ),
    case(
        lambda d: write_resolution(
            d, requirements=SYNTHETIC_REQUIREMENTS.replace("alpha_pkg==", "alpha_pkg>=")
        ),
        REQUIREMENTS_REFUSED,
        "requirement-unpinned",
    ),
    case(
        lambda d: write_resolution(d, requirements="alpha_pkg==1.0\nbeta==2.0.post1\n"),
        REQUIREMENTS_REFUSED,
        "requirement-unhashed",
    ),
    case(
        lambda d: write_resolution(
            d,
            requirements=SYNTHETIC_REQUIREMENTS.replace(
                "alpha_pkg==1.0", "alpha_pkg @ https://example.org/alpha_pkg-1.0.whl"
            ),
        ),
        REQUIREMENTS_REFUSED,
        "requirement-direct-url",
    ),
    case(
        lambda d: write_resolution(
            d, requirements=SYNTHETIC_REQUIREMENTS + "--extra-index-url https://example.org\n"
        ),
        REQUIREMENTS_REFUSED,
        "requirement-index-option",
    ),
    case(
        lambda d: write_resolution(d, requirements="# no packages\n"),
        "Runtime requirements must contain locked packages",
        "requirements-empty",
    ),
    case(
        lambda d: write_resolution(d, packages={**SYNTHETIC_PACKAGES, "beta": "2.0"}),
        "requirements.txt and resolution.json packages differ",
        "packages-version",
    ),
    case(
        lambda d: write_resolution(d, packages={**SYNTHETIC_PACKAGES, "gamma": "1"}),
        "requirements.txt and resolution.json packages differ",
        "packages-extra",
    ),
    case(
        lambda d: write_resolution(d, packages={"alpha-pkg": "1.0"}),
        "requirements.txt and resolution.json packages differ",
        "packages-missing",
    ),
    case(
        lambda d: write_resolution(d, packages={**SYNTHETIC_PACKAGES, "beta": 2}),
        "resolution.json packages must be an object of package versions",
        "packages-type",
    ),
    case(
        lambda d: write_resolution(
            d, explicit=SYNTHETIC_EXPLICIT.replace("https://", "http://", 1)
        ),
        CONDA_REFUSED,
        "conda-http",
    ),
    case(
        lambda d: write_resolution(d, explicit=SYNTHETIC_EXPLICIT.replace(f"#{FIRST_DIGEST}", "")),
        CONDA_REFUSED,
        "conda-no-sha256",
    ),
    case(
        lambda d: write_resolution(
            d, explicit=SYNTHETIC_EXPLICIT.replace(FIRST_DIGEST, FIRST_DIGEST[:32])
        ),
        CONDA_REFUSED,
        "conda-md5-length",
    ),
    case(
        lambda d: write_resolution(
            d, explicit=SYNTHETIC_EXPLICIT.replace("https://", "https://user:secret@", 1)
        ),
        CONDA_REFUSED,
        "conda-credentials",
    ),
    case(
        lambda d: write_resolution(d, explicit=SYNTHETIC_EXPLICIT.replace("@EXPLICIT\n", "")),
        "A Conda explicit file must start with @EXPLICIT",
        "conda-no-explicit",
    ),
    case(
        lambda d: write_resolution(d, explicit="@EXPLICIT\n"),
        "A Conda explicit file must list locked packages",
        "conda-empty",
    ),
    case(
        lambda d: write_resolution(
            d,
            conda_packages=[
                {"name": "python", "url": FIRST_URL, "sha256": "f" * 64},
                {"name": "uv", "url": CONDA_PACKAGES[1][0], "sha256": CONDA_PACKAGES[1][1]},
            ],
        ),
        "conda-explicit.txt and resolution.json conda_packages differ",
        "conda-packages-digest",
    ),
    case(
        lambda d: write_resolution(
            d, conda_packages=[{"name": "python", "url": FIRST_URL, "sha256": FIRST_DIGEST}]
        ),
        "conda-explicit.txt and resolution.json conda_packages differ",
        "conda-packages-missing",
    ),
    *(
        case(
            lambda d, entry=entry: write_resolution(d, conda_packages=[entry]),
            "resolution.json conda_packages must be a list of objects with name, url and sha256",
            name,
        )
        for name, entry in [
            ("conda-packages-shape", {"name": "python", "url": FIRST_URL}),
            ("conda-packages-without-name", {"url": FIRST_URL, "sha256": FIRST_DIGEST}),
            (
                "conda-packages-list-name",
                {"name": ["python"], "url": FIRST_URL, "sha256": FIRST_DIGEST},
            ),
        ]
    ),
    case(
        lambda d: write_resolution(
            d,
            conda_packages=[
                {"name": name, "url": url, "sha256": digest}
                for name, (url, digest) in zip(("python", "pip"), CONDA_PACKAGES, strict=True)
            ],
        ),
        "resolution.json conda_packages name 'pip' differs from the package of",
        "conda-packages-name-not-of-url",
    ),
    case(
        lambda d: write_resolution(
            d,
            explicit=f"@EXPLICIT\n{FIRST_URL}#{FIRST_DIGEST}\n",
            conda_packages=[{"name": "python", "url": FIRST_URL, "sha256": FIRST_DIGEST}],
        ),
        "resolution.json conda_packages must provide uv",
        "conda-packages-without-uv",
    ),
    case(
        lambda d: write_resolution(
            d,
            explicit=SYNTHETIC_EXPLICIT + f"{FIRST_URL}#{FIRST_DIGEST}\n",
            conda_packages=[
                {"name": name, "url": url, "sha256": digest}
                for name, (url, digest) in zip(
                    ("python", "uv", "python"), (*CONDA_PACKAGES, CONDA_PACKAGES[0]), strict=True
                )
            ],
        ),
        "A Conda explicit file lists a package twice",
        "conda-duplicate-line",
    ),
    *(
        case(
            lambda d, url=url: write_resolution(
                d, explicit=SYNTHETIC_EXPLICIT.replace(FIRST_URL, url)
            ),
            CONDA_REFUSED,
            name,
        )
        for name, url in [
            ("conda-url-query", FIRST_URL + "?token=x"),
            ("conda-url-no-host", "https:///linux-64/python-3.12.0-h0_0.conda"),
        ]
    ),
    case(
        lambda d: write_resolution(
            d,
            explicit=SYNTHETIC_EXPLICIT.replace(
                FIRST_URL, "https://conda.example.org/linux-64/python.conda"
            ),
            conda_packages=[
                {
                    "name": "python",
                    "url": "https://conda.example.org/linux-64/python.conda",
                    "sha256": FIRST_DIGEST,
                },
                {"name": "uv", "url": CONDA_PACKAGES[1][0], "sha256": CONDA_PACKAGES[1][1]},
            ],
        ),
        "does not name <name>-<version>-<build>",
        "conda-url-without-version",
    ),
    *(
        case(lambda d, policy=policy: write_resolution(d, policy=policy), POLICY_REFUSED, name)
        for name, policy in [
            ("policy-spaces", {"torch_backend": "cu128 --index-url https://x", "extra": None}),
            ("policy-flag", {"torch_backend": "--x", "extra": None}),
            ("policy-extra-flag", {"torch_backend": None, "extra": "--x"}),
            ("policy-extra-spaces", {"torch_backend": None, "extra": "cuda12 x"}),
            ("policy-extra-brackets", {"torch_backend": None, "extra": "a]"}),
            ("policy-number", {"torch_backend": 128, "extra": None}),
            ("policy-missing-extra", {"torch_backend": None}),
            ("policy-null", None),
        ]
    ),
]


@pytest.mark.parametrize(("make", "message"), INVALID_RESOLUTIONS)
def test_validate_resolution_refuses_a_malformed_resolution(
    make, message, two_revision_registry, tmp_path
):
    directory = tmp_path / "resolution"
    make(directory)
    with pytest.raises(ValueError, match=re.escape(message)) as error:
        provision.validate_resolution("rfd4", directory)
    assert type(error.value) is ValueError


def test_stage_resolution_copies_or_downloads_the_three_files(server, tmp_path):
    directory = write_resolution(server.root / "rfd4" / "my-label")
    digest = file_digest(directory / "resolution.json")
    url = f"{server.base}/rfd4/my-label/resolution.json"
    locations = [
        (directory, None),
        (str(directory), digest),
        (directory / "resolution.json", None),
        (str(directory / "resolution.json"), digest),
        (url, digest),
    ]
    for index, (location, expected) in enumerate(locations):
        staging = tmp_path / f"staging-{index}"
        staging.mkdir()
        assert provision.stage_resolution(location, expected, staging) == staging
        for name in provision.RESOLUTION_FILES:
            assert (staging / name).read_bytes() == (directory / name).read_bytes()
    assert server.requested == ["/rfd4/my-label/" + name for name in provision.RESOLUTION_FILES]

    staging = tmp_path / "refused"
    staging.mkdir()
    for malformed in (digest.upper(), digest[:-1], "x" * 64):
        with pytest.raises(ValueError, match="64 lowercase hex digits"):
            provision.stage_resolution(directory, malformed, staging)
    with pytest.raises(ValueError, match=f"resolution.json has sha256 {digest}, expected"):
        provision.stage_resolution(directory, "0" * 64, staging)
    (tmp_path / "partial").mkdir()
    shutil.copyfile(directory / "resolution.json", tmp_path / "partial" / "resolution.json")
    with pytest.raises(OSError):
        provision.stage_resolution(tmp_path / "partial", None, staging)


def test_install_runtime_fetches_a_resolution_url_pinned_by_sha256(
    server, two_revision_registry, tmp_path, monkeypatch
):
    directory = write_resolution(server.root / "rfd4" / "my-label")
    digest = file_digest(directory / "resolution.json")
    url = f"{server.base}/rfd4/my-label/resolution.json"
    source = checkout(tmp_path)
    stub_identity(monkeypatch, SHA_ONE)
    stub_build(monkeypatch)

    with pytest.raises(ValueError, match="requires the sha256 of its resolution.json"):
        provision.install_runtime("rfd4", url, source, tmp_path / "envs" / "x")
    assert server.requested == []
    wrong = "0" * 64
    with pytest.raises(ValueError, match=f"resolution.json has sha256 {digest}, expected {wrong}"):
        provision.install_runtime("rfd4", url, source, tmp_path / "envs" / "x", wrong)
    assert server.requested == ["/rfd4/my-label/resolution.json"]
    assert not (tmp_path / "envs").exists()
    server.requested.clear()

    local = provision.install_runtime("rfd4", directory, source, tmp_path / "local")
    fetched = provision.install_runtime("rfd4", url, source, tmp_path / "fetched", digest)
    assert server.requested == ["/rfd4/my-label/" + name for name in provision.RESOLUTION_FILES]
    assert fetched["source"] == local["source"]
    assert fetched["source"]["resolution"] == {"profile": "my-label", "sha256": digest}
    assert (tmp_path / "fetched" / "installation.json").read_bytes() == (
        tmp_path / "local" / "installation.json"
    ).read_bytes()
    for name in provision.RESOLUTION_FILES:
        fetched_copy = tmp_path / "fetched" / "resolution" / name
        assert fetched_copy.read_bytes() == (directory / name).read_bytes()

    (directory / "conda-explicit.txt").unlink()
    missing = re.escape(f"cannot fetch {server.base}/rfd4/my-label/conda-explicit.txt")
    with pytest.raises(OSError, match=missing):
        provision.install_runtime("rfd4", url, source, tmp_path / "envs" / "x", digest)
    assert not (tmp_path / "envs").exists()


@pytest.mark.parametrize(
    "template",
    [
        "{base}/r/resolution.json?version=1",
        "{base}/r/resolution.json#top",
        "http://user:secret@{host}/r/resolution.json",
        "http://user@{host}/r/resolution.json",
        "ftp://{host}/r/resolution.json",
        "file:///r/resolution.json",
        "http:///r/resolution.json",
        "{base}/r/resolution.txt",
        "{base}/r/my-resolution.json",
        "{base}/r/",
    ],
)
def test_stage_resolution_refuses_a_malformed_url(template, server, tmp_path):
    directory = write_resolution(server.root / "r")
    digest = file_digest(directory / "resolution.json")
    staging = tmp_path / "staging"
    staging.mkdir()
    location = template.format(base=server.base, host=server.host)
    with pytest.raises(ValueError, match="A resolution URL must be an http"):
        provision.stage_resolution(location, digest, staging)
    with pytest.raises(ValueError, match="A resolution URL must be an http"):
        provision.stage_resolution(location, None, staging)
    assert server.requested == [] and list(staging.iterdir()) == []


def test_stage_resolution_refuses_an_oversized_file(server, tmp_path, monkeypatch):
    padding = "#" * 4096 + "\n"
    directory = write_resolution(server.root / "r", requirements=SYNTHETIC_REQUIREMENTS + padding)
    digest = file_digest(directory / "resolution.json")
    url = f"{server.base}/r/resolution.json"

    monkeypatch.setattr(provision, "MAX_RESOLUTION_FILE_BYTES", 16)
    staging = tmp_path / "small"
    staging.mkdir()
    with pytest.raises(ValueError, match=re.escape(f"{url} exceeds 16 bytes")):
        provision.stage_resolution(url, digest, staging)
    assert server.requested == ["/r/resolution.json"]

    limit = (directory / "resolution.json").stat().st_size
    assert (directory / "requirements.txt").stat().st_size > limit
    monkeypatch.setattr(provision, "MAX_RESOLUTION_FILE_BYTES", limit)
    staging = tmp_path / "sibling"
    staging.mkdir()
    sibling = re.escape(f"{server.base}/r/requirements.txt exceeds {limit} bytes")
    with pytest.raises(ValueError, match=sibling):
        provision.stage_resolution(url, digest, staging)


def test_install_without_apply_prints_the_plan_and_ignores_install_flags(tmp_path, capsys):
    main(
        [
            "install",
            "rfd4",
            "--resolution",
            "https://example.invalid/r/resolution.json",
            "--resolution-sha256",
            "not-hex",
            "--source",
            str(tmp_path / "source"),
            "--destination",
            str(tmp_path / "environment"),
        ]
    )
    assert json.loads(capsys.readouterr().out) == provision.install_plan("rfd4")
    assert not (tmp_path / "environment").exists()
    with pytest.raises(SystemExit) as refused:
        main(["install", "rfd4", "--profile", "cuda12"])
    assert refused.value.code == 2
    assert "unrecognized arguments: --profile cuda12" in capsys.readouterr().err


APPLY_REQUIRES = "--apply requires --resolution, --source and --destination"
URL = "https://example.invalid/r/resolution.json"


@pytest.mark.parametrize(
    ("tool", "options", "message"),
    [
        ("rfd4", ["--source", "{source}", "--destination", "{destination}"], APPLY_REQUIRES),
        (
            "rfd4",
            ["--resolution", "{resolution}", "--destination", "{destination}"],
            APPLY_REQUIRES,
        ),
        ("rfd4", ["--resolution", "{resolution}", "--source", "{source}"], APPLY_REQUIRES),
        (
            "rfd4",
            ["--resolution", URL, "--source", "{source}", "--destination", "{destination}"],
            "A --resolution URL requires --resolution-sha256",
        ),
        *(
            (
                "rfd4",
                [
                    "--resolution",
                    "{resolution}",
                    "--resolution-sha256",
                    malformed,
                    "--source",
                    "{source}",
                    "--destination",
                    "{destination}",
                ],
                "--resolution-sha256 must be 64 lowercase hex digits",
            )
            for malformed in ("ABC", "A" * 64, "0" * 63)
        ),
        (
            "colabfold",
            [
                "--resolution",
                "{resolution}",
                "--source",
                "{source}",
                "--destination",
                "{destination}",
            ],
            "Use the upstream installation recipe for colabfold",
        ),
    ],
)
def test_install_apply_usage_errors(tool, options, message, tmp_path, capsys, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("install_runtime was called")

    monkeypatch.setattr(provision, "install_runtime", forbidden)
    paths = {
        "resolution": str(tmp_path / "resolution"),
        "source": str(tmp_path),
        "destination": str(tmp_path / "envs" / "environment"),
    }
    argv = ["install", tool, *(option.format(**paths) for option in options), "--apply"]
    with pytest.raises(SystemExit) as refused:
        main(argv)
    assert refused.value.code == 2
    assert message in capsys.readouterr().err
    assert not (tmp_path / "envs").exists()


def test_install_cli_reports_an_unregistered_checkout_as_a_usage_error(
    tmp_path, capsys, monkeypatch
):
    stub_identity(monkeypatch, SHA_UNREGISTERED)
    staged = watch_staging(monkeypatch)
    arguments = [
        "--resolution",
        str(tmp_path / "resolution"),
        "--source",
        str(tmp_path),
        "--destination",
        str(tmp_path / "envs" / "environment"),
    ]
    with pytest.raises(SystemExit) as refused:
        main(["install", "rfd4", *arguments, "--apply"])
    assert refused.value.code == 2
    assert "is not registered" in capsys.readouterr().err
    assert staged == [] and not (tmp_path / "envs").exists()


def test_install_cli_applies_a_resolution(two_revision_registry, tmp_path, capsys, monkeypatch):
    resolution = write_resolution(tmp_path / "resolution")
    digest = file_digest(resolution / "resolution.json")
    source = checkout(tmp_path)
    destination = tmp_path / "environment"
    stub_identity(monkeypatch, SHA_ONE)
    stub_build(monkeypatch)
    arguments = ["--source", str(source), "--destination", str(destination), "--apply"]
    main(
        [
            "install",
            "rfd4",
            "--resolution",
            str(resolution),
            "--resolution-sha256",
            digest,
            *arguments,
        ]
    )
    binding = json.loads(capsys.readouterr().out)
    assert binding == json.loads((destination / "binding.json").read_text())
    assert binding["source"]["resolution"] == {"profile": "my-label", "sha256": digest}


def test_install_cli_ends_a_refused_resolution_with_one_line(
    two_revision_registry, tmp_path, capsys, monkeypatch
):
    resolution = write_resolution(tmp_path / "resolution", backend="bindcraft2")
    source = checkout(tmp_path)
    stub_identity(monkeypatch, SHA_ONE)
    calls = stub_build(monkeypatch)
    arguments = ["--source", str(source), "--destination", str(tmp_path / "envs" / "x")]
    with pytest.raises(SystemExit) as refused:
        main(["install", "rfd4", "--resolution", str(resolution), *arguments, "--apply"])
    # A string exit code is printed on stderr with exit status 1.
    message = refused.value.code
    assert isinstance(message, str) and "\n" not in message
    assert message.startswith("protrelay: cannot install rfd4: resolution.json backend must be")
    assert capsys.readouterr().out == ""
    assert not (tmp_path / "envs").exists() and calls.run == []


def test_install_cli_exits_with_status_one_and_one_line(tmp_path):
    completed = subprocess.run(
        [
            sys.executable,
            "-I",
            "-m",
            "protrelay.cli",
            "install",
            "rfd4",
            "--resolution",
            str(tmp_path / "resolution"),
            "--source",
            str(tmp_path / "missing-source"),
            "--destination",
            str(tmp_path / "envs" / "environment"),
            "--apply",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert completed.returncode == 1 and completed.stdout == ""
    (line,) = completed.stderr.splitlines()
    assert line.startswith("protrelay: cannot install rfd4: ")
    assert not (tmp_path / "envs").exists()


def test_install_help_names_the_resolution_options(capsys):
    with pytest.raises(SystemExit) as error:
        main(["install", "--help"])
    assert error.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert "--resolution LOCATION" in help_text and "--resolution-sha256 HEX" in help_text
    assert "--profile" not in help_text and "registered revision" in help_text


def test_install_cli_ends_a_failed_build_command_with_one_line(
    two_revision_registry, tmp_path, monkeypatch
):
    resolution = write_resolution(tmp_path / "resolution")
    source = checkout(tmp_path)
    stub_identity(monkeypatch, SHA_ONE)

    def fail(command, **kwargs):
        raise subprocess.CalledProcessError(7, command)

    monkeypatch.setattr(provision, "subprocess", SimpleNamespace(run=fail))
    arguments = ["--source", str(source), "--destination", str(tmp_path / "environment")]
    with pytest.raises(SystemExit) as refused:
        main(["install", "rfd4", "--resolution", str(resolution), *arguments, "--apply"])
    assert refused.value.code == (
        "protrelay: cannot install rfd4: conda create exited with status 7"
    )


def test_source_identity_refuses_a_directory_that_is_no_git_checkout(tmp_path, monkeypatch):
    # Keep git from finding a repository that encloses the temporary directory.
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    with pytest.raises(ValueError, match="is not a readable git checkout") as error:
        provision.source_identity(tmp_path)
    assert type(error.value) is ValueError
    completed = subprocess.run(
        [
            sys.executable,
            "-I",
            "-m",
            "protrelay.cli",
            "install",
            "rfd4",
            "--resolution",
            str(tmp_path / "resolution"),
            "--source",
            str(tmp_path),
            "--destination",
            str(tmp_path / "envs" / "environment"),
            "--apply",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert completed.returncode == 1 and completed.stdout == ""
    (line,) = completed.stderr.splitlines()
    assert line.startswith("protrelay: cannot install rfd4: Runtime source ")
    assert "is not a readable git checkout" in line
    assert not (tmp_path / "envs").exists()


@pytest.mark.parametrize("kind", ["empty", "unrelated-file", "symlink-to-installation"])
def test_install_runtime_refuses_a_destination_it_did_not_create(
    kind, two_revision_registry, tmp_path, monkeypatch
):
    resolution = write_resolution(tmp_path / "resolution")
    source = checkout(tmp_path)
    stub_identity(monkeypatch, SHA_ONE)
    installed = tmp_path / "installed"
    stub_build(monkeypatch)
    provision.install_runtime("rfd4", resolution, source, installed)
    calls = stub_build(monkeypatch)
    destination = tmp_path / "destination"
    if kind == "symlink-to-installation":
        destination.symlink_to(installed, target_is_directory=True)
    else:
        destination.mkdir()
        if kind == "unrelated-file":
            (destination / "notes.txt").write_text("keep")
    with pytest.raises(ValueError, match="Destination contains another installation"):
        provision.install_runtime("rfd4", resolution, source, destination)
    assert calls.run == [] and calls.packages == []
    if kind != "symlink-to-installation":
        assert not (destination / "resolution").exists()
        assert not (destination / "installation.json").exists()


def test_stage_resolution_reports_an_http_protocol_error_as_cannot_fetch(tmp_path, monkeypatch):
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.setenv(name, "127.0.0.1")
    listener = socket.create_server(("127.0.0.1", 0))

    def answer():
        connection, _ = listener.accept()
        with connection:
            connection.recv(65536)
            connection.sendall(b"HELLO THIS IS NOT HTTP\r\n\r\n")

    thread = threading.Thread(target=answer, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{listener.getsockname()[1]}/rfd4/my-label/resolution.json"
    staging = tmp_path / "staging"
    staging.mkdir()
    try:
        with pytest.raises(OSError, match=re.escape(f"cannot fetch {url}: BadStatusLine")):
            provision.stage_resolution(url, "0" * 64, staging)
    finally:
        thread.join(timeout=10)
        listener.close()


def test_install_cli_passes_the_resolution_sha256_on(
    two_revision_registry, server, tmp_path, monkeypatch
):
    resolution = write_resolution(server.root / "rfd4" / "my-label")
    digest = file_digest(resolution / "resolution.json")
    source = checkout(tmp_path)
    stub_identity(monkeypatch, SHA_ONE)
    calls = stub_build(monkeypatch)
    wrong = "0" * 64
    arguments = ["--source", str(source), "--apply"]
    with pytest.raises(SystemExit) as refused:
        main(
            [
                "install",
                "rfd4",
                "--resolution",
                str(resolution),
                "--resolution-sha256",
                wrong,
                "--destination",
                str(tmp_path / "local"),
                *arguments,
            ]
        )
    assert refused.value.code == (
        f"protrelay: cannot install rfd4: resolution.json has sha256 {digest}, expected {wrong}"
    )
    assert not (tmp_path / "local").exists() and calls.run == []

    url = f"{server.base}/rfd4/my-label/resolution.json"
    destination = tmp_path / "remote"
    main(
        [
            "install",
            "rfd4",
            "--resolution",
            url,
            "--resolution-sha256",
            digest,
            "--destination",
            str(destination),
            *arguments,
        ]
    )
    assert server.requested == ["/rfd4/my-label/" + name for name in provision.RESOLUTION_FILES]
    marker = json.loads((destination / "installation.json").read_text())
    assert marker == {"source": str(source.resolve()), "resolution": digest, "profile": "my-label"}


# The install route for every kind of project. A tool's checkout carries a pyproject.toml, a
# setup.py or no project file at all; its Backend states which. These tests build from a
# temporary Git checkout with stand-ins for conda, micromamba and the prefix's python and uv.
STAND_IN_HEADER = """import json, os, pathlib, shutil, sys
ROOT = pathlib.Path({root!r})
with open(ROOT / "calls.jsonl", "a") as stream:
    stream.write(json.dumps([os.path.basename(sys.argv[0]), *sys.argv[1:]]) + "\\n")
"""
CONDA_STAND_IN = """argv = sys.argv[1:]
prefix = pathlib.Path(argv[argv.index("--prefix") + 1])
(prefix / "conda-meta").mkdir(parents=True)
(prefix / "conda-meta" / "history").write_text("")
(prefix / "bin").mkdir()
for name in ("python", "uv"):
    shutil.copy2(ROOT / "prefix" / name, prefix / "bin" / name)
"""
PYTHON_STAND_IN = """sys.stdout.write((ROOT / "inspected.json").read_text())
"""
UV_STAND_IN = """if sys.argv[1:3] == ["pip", "freeze"]:
    sys.stdout.write("alpha-pkg==1.0\\nbeta==2.0.post1\\n")
"""


def git_checkout(directory, files):
    """Commit ``files`` ({relative path: text}) into a new Git checkout at ``directory``."""
    for name, text in files.items():
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    git = [
        "git",
        "-C",
        str(directory),
        "-c",
        "user.name=ProtRelay test",
        "-c",
        "user.email=test@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "-c",
        "core.hooksPath=/dev/null",
    ]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "--", *files], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "source"], check=True)
    sha, tree = subprocess.check_output(
        [*git, "rev-parse", "HEAD", "HEAD^{tree}"], text=True
    ).split()
    return SimpleNamespace(path=directory.resolve(), sha=sha, tree=tree)


@pytest.fixture
def register_head(tmp_path, monkeypatch):
    """Register one revision of a given source sha, served by the adapter, under given labels.

    ``transitive_sources``, when given, is the revision's ``transitive_sources`` list.
    """
    real = revisions.lock_path
    paths = {}
    monkeypatch.setattr(revisions, "lock_path", lambda tool: paths.get(tool) or real(tool))

    def register(sha, *tools, transitive_sources=None):
        for tool in tools:
            api = min(import_module(TOOLS[tool]).ADAPTER_API)
            revision = {"id": "head", "adapter_api": api, "source": {"sha": sha}}
            if transitive_sources is not None:
                revision["transitive_sources"] = transitive_sources
            document = {"schema_version": 2, "entrypoint": "python", "revisions": [revision]}
            path = tmp_path / "registry" / tool / "lock.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(document))
            paths[tool] = path
        revisions._lock.cache_clear()

    yield register
    revisions._lock.cache_clear()


@pytest.fixture
def stand_ins(tmp_path, monkeypatch):
    """Put stand-ins for conda and micromamba first on PATH; return their call log.

    Either creates the prefix it is given, with stand-ins for its python and uv. Every
    stand-in appends its name and arguments to the log. The python stand-in prints the
    record that ``imports`` writes in place of the inspection of the prefix; ``extra`` adds
    installed distributions to the two locked ones.
    """
    root = tmp_path / "stand-ins"
    (root / "bin").mkdir(parents=True)
    (root / "prefix").mkdir()
    header = f"#!{sys.executable}\n" + STAND_IN_HEADER.format(root=str(root))
    for path, body in (
        (root / "bin" / "conda", CONDA_STAND_IN),
        (root / "bin" / "micromamba", CONDA_STAND_IN),
        (root / "prefix" / "python", PYTHON_STAND_IN),
        (root / "prefix" / "uv", UV_STAND_IN),
    ):
        path.write_text(header + body)
        path.chmod(0o755)
    monkeypatch.setenv("PATH", f"{root / 'bin'}:{os.environ['PATH']}")

    def calls(name=None):
        log = root / "calls.jsonl"
        lines = log.read_text().splitlines() if log.exists() else []
        return [call for call in map(json.loads, lines) if name is None or call[0] == name]

    def imports(source, module, extra=()):
        origin = (
            None
            if module is None
            else {
                "origin": str(source / module / "__init__.py"),
                "locations": [str(source / module)],
            }
        )
        packages = [
            {"name": "alpha_pkg", "version": "1.0", "direct_url": None},
            {"name": "beta", "version": "2.0.post1", "direct_url": None},
            *extra,
        ]
        record = {
            "python": "3.12.0",
            "executable": "python",
            "libc": ["glibc", "2.39"],
            "packages": packages,
            "import_origin": origin,
        }
        (root / "inspected.json").write_text(json.dumps(record))

    return SimpleNamespace(calls=calls, imports=imports)


def create_call(name, destination):
    return [
        name,
        "create",
        "-y",
        "--prefix",
        str(destination / "prefix"),
        "--file",
        str(destination / "resolution" / "conda-explicit.txt"),
    ]


# The backend families whose upstream checkout is not a pyproject.toml project.
OTHER_PROJECT_FILES = {"protenix": "setup.py", "pxdesign": "setup.py", "ligandmpnn": None}


def test_registered_backends_keep_their_project_file():
    for backend in provision.BACKENDS.values():
        expected = OTHER_PROJECT_FILES.get(backend.name, "pyproject.toml")
        assert backend.project == expected, backend.name


def test_setup_py_project_is_identified_by_its_setup_file(
    register_head, stand_ins, tmp_path, monkeypatch
):
    monkeypatch.setitem(
        provision.BACKENDS, "protenix", provision.Backend("protenix", "protenix", "setup.py")
    )
    source = git_checkout(
        tmp_path / "source",
        {
            "setup.py": "from setuptools import setup\nsetup(name='protenix')\n",
            "pyproject.toml": "[build-system]\nrequires = ['setuptools']\n",
            "protenix/__init__.py": "",
        },
    )
    setup_digest = file_digest(source.path / "setup.py")
    assert setup_digest != file_digest(source.path / "pyproject.toml")
    identity = {"source_sha": source.sha, "source_tree": source.tree}
    assert provision.source_identity(source.path, "setup.py") == {
        **identity,
        "pyproject_sha256": setup_digest,
    }
    assert provision.source_identity(source.path)["pyproject_sha256"] == file_digest(
        source.path / "pyproject.toml"
    )

    register_head(source.sha, "protenix")
    stand_ins.imports(source.path, "protenix")
    fields = {"backend": "protenix", "project_file": "setup.py", **identity}
    resolution = write_resolution(tmp_path / "resolution", pyproject_sha256=setup_digest, **fields)
    assert provision.validate_resolution("protenix", resolution)["project_file"] == "setup.py"
    destination = tmp_path / "environment"
    provision.install_runtime("protenix", resolution, source.path, destination)
    editable = [call for call in stand_ins.calls("uv") if "--editable" in call]
    assert len(editable) == 1
    assert editable[0][editable[0].index("--editable") + 1] == str(source.path)
    installed = json.loads((destination / "installed.json").read_text())
    assert installed["pyproject_sha256"] == setup_digest
    assert installed["import_origin"]["origin"] == str(source.path / "protenix" / "__init__.py")

    pyproject_digest = file_digest(source.path / "pyproject.toml")
    other = write_resolution(tmp_path / "other", pyproject_sha256=pyproject_digest, **fields)
    with pytest.raises(ValueError, match="pyproject_sha256 differ$"):
        provision.install_runtime("protenix", other, source.path, tmp_path / "envs" / "x")
    assert not (tmp_path / "envs").exists()


def test_project_file_must_match_the_backend(tmp_path, monkeypatch):
    monkeypatch.setitem(
        provision.BACKENDS, "protenix", provision.Backend("protenix", "protenix", "setup.py")
    )
    fields = {
        "backend": "protenix",
        "source_sha": revisions.lock("protenix").revisions[0].sha,
        "pyproject_sha256": "6" * 64,
    }
    accepted = write_resolution(tmp_path / "accepted", project_file="setup.py", **fields)
    assert provision.validate_resolution("protenix", accepted)["project_file"] == "setup.py"
    refused = "resolution.json project_file must be 'setup.py' for protenix"
    for name, extra in (
        ("absent", {}),
        ("pyproject", {"project_file": "pyproject.toml"}),
        ("null", {"project_file": None}),
    ):
        directory = write_resolution(tmp_path / name, **fields, **extra)
        with pytest.raises(ValueError, match=refused):
            provision.validate_resolution("protenix", directory)
    without_digest = write_resolution(
        tmp_path / "without-digest", project_file="setup.py", **{**fields, "pyproject_sha256": None}
    )
    with pytest.raises(ValueError, match="pyproject_sha256 must be 64 lowercase hex digits"):
        provision.validate_resolution("protenix", without_digest)

    rfd4 = revisions.lock("rfd4").revisions[0].sha
    explicit = write_resolution(tmp_path / "rfd4", source_sha=rfd4, project_file="pyproject.toml")
    assert provision.validate_resolution("rfd4", explicit)["project_file"] == "pyproject.toml"
    setup = write_resolution(tmp_path / "rfd4-setup", source_sha=rfd4, project_file="setup.py")
    with pytest.raises(ValueError, match="project_file must be 'pyproject.toml' for rfd4"):
        provision.validate_resolution("rfd4", setup)


def test_projectless_tool_installs_requirements_only(
    register_head, stand_ins, tmp_path, monkeypatch
):
    monkeypatch.setitem(
        provision.BACKENDS, "ligandmpnn", provision.Backend("ligandmpnn", None, None)
    )
    source = git_checkout(tmp_path / "source", {"run.py": "print('run')\n"})
    assert provision.source_identity(source.path, None) == {
        "source_sha": source.sha,
        "source_tree": source.tree,
        "pyproject_sha256": None,
    }
    register_head(source.sha, "ligandmpnn")
    stand_ins.imports(source.path, None)
    resolution = write_resolution(
        tmp_path / "resolution",
        backend="ligandmpnn",
        project_file=None,
        pyproject_sha256=None,
        source_sha=source.sha,
        source_tree=source.tree,
        policy={"torch_backend": "cu128", "extra": None},
    )
    destination = tmp_path / "environment"
    binding = provision.install_runtime("ligandmpnn", resolution, source.path, destination)
    assert binding["prefix"] == str(destination / "prefix")
    assert stand_ins.calls("conda") == [create_call("conda", destination)]
    uv = stand_ins.calls("uv")
    assert [call[1:3] for call in uv] == [["pip", "install"], ["pip", "check"], ["pip", "freeze"]]
    assert "--require-hashes" in uv[0] and "--torch-backend" in uv[0]
    assert not any("--editable" in call for call in uv)
    (inspection,) = stand_ins.calls("python")
    assert inspection[1:3] == ["-I", "-c"] and len(inspection) == 4
    installed = json.loads((destination / "installed.json").read_text())
    assert installed["import_origin"] is None and installed["pyproject_sha256"] is None
    assert installed["source_sha"] == source.sha


def test_projectless_resolution_cannot_name_an_extra(tmp_path, monkeypatch):
    monkeypatch.setitem(
        provision.BACKENDS, "ligandmpnn", provision.Backend("ligandmpnn", None, None)
    )
    fields = {
        "backend": "ligandmpnn",
        "source_sha": revisions.lock("ligandmpnn").revisions[0].sha,
        "project_file": None,
        "pyproject_sha256": None,
    }
    accepted = write_resolution(
        tmp_path / "accepted", **fields, policy={"torch_backend": "cu128", "extra": None}
    )
    assert provision.validate_resolution("ligandmpnn", accepted)["project_file"] is None
    extra = write_resolution(
        tmp_path / "extra", **fields, policy={"torch_backend": "cu128", "extra": "cuda12"}
    )
    with pytest.raises(ValueError, match="policy extra must be null for ligandmpnn"):
        provision.validate_resolution("ligandmpnn", extra)
    digest = write_resolution(tmp_path / "digest", **{**fields, "pyproject_sha256": "6" * 64})
    with pytest.raises(ValueError, match="resolution.json pyproject_sha256 must be null"):
        provision.validate_resolution("ligandmpnn", digest)
    absent = write_resolution(tmp_path / "absent", drop=("project_file",), **fields)
    with pytest.raises(ValueError, match="project_file must be null for ligandmpnn"):
        provision.validate_resolution("ligandmpnn", absent)


def test_conda_executable_is_configurable(register_head, stand_ins, tmp_path, capsys):
    source = git_checkout(
        tmp_path / "source",
        {"pyproject.toml": "[project]\nname = 'rfd4'\n", "rfd4_proteina/__init__.py": ""},
    )
    register_head(source.sha, "rfd4")
    stand_ins.imports(source.path, "rfd4_proteina")
    resolution = write_resolution(
        tmp_path / "resolution",
        source_sha=source.sha,
        source_tree=source.tree,
        pyproject_sha256=file_digest(source.path / "pyproject.toml"),
    )
    by_call = tmp_path / "by-call"
    provision.install_runtime("rfd4", resolution, source.path, by_call, conda="micromamba")
    assert stand_ins.calls("micromamba") == [create_call("micromamba", by_call)]
    assert stand_ins.calls("conda") == []

    by_cli = tmp_path / "by-cli"
    arguments = ["--source", str(source.path), "--destination", str(by_cli)]
    main(
        [
            "install",
            "rfd4",
            "--resolution",
            str(resolution),
            *arguments,
            "--conda",
            "micromamba",
            "--apply",
        ]
    )
    assert json.loads(capsys.readouterr().out) == json.loads((by_cli / "binding.json").read_text())
    assert stand_ins.calls("micromamba")[1:] == [create_call("micromamba", by_cli)]

    by_default = tmp_path / "by-default"
    provision.install_runtime("rfd4", resolution, source.path, by_default)
    assert stand_ins.calls("conda") == [create_call("conda", by_default)]
    assert len(stand_ins.calls("micromamba")) == 2

    with pytest.raises(SystemExit):
        main(["install", "--help"])
    assert "--conda EXECUTABLE" in " ".join(capsys.readouterr().out.split())


def test_two_labels_of_one_family_accept_one_resolution(
    register_head, stand_ins, tmp_path, monkeypatch
):
    labels = ("esmfold2-fast", "esmfold2-full")
    for label in labels:
        monkeypatch.setitem(provision.BACKENDS, label, provision.Backend("esmfold2", "esm"))
    source = git_checkout(
        tmp_path / "source", {"pyproject.toml": "[project]\nname = 'esm'\n", "esm/__init__.py": ""}
    )
    register_head(source.sha, *labels)
    stand_ins.imports(source.path, "esm")
    resolution = write_resolution(
        tmp_path / "resolution",
        backend="esmfold2",
        source_sha=source.sha,
        source_tree=source.tree,
        pyproject_sha256=file_digest(source.path / "pyproject.toml"),
    )
    record = json.loads((resolution / "resolution.json").read_text())
    assert [provision.validate_resolution(label, resolution) for label in labels] == [record] * 2
    for label in labels:
        destination = tmp_path / label
        binding = provision.install_runtime(label, resolution, source.path, destination)
        assert binding["source"]["revision"] == source.sha
        installed = json.loads((destination / "installed.json").read_text())
        assert installed["import_origin"]["origin"] == str(source.path / "esm" / "__init__.py")
    inspections = stand_ins.calls("python")
    assert [call[-1] for call in inspections] == ["esm", "esm"]


# Git sources of a resolution: vendor packages a revision registers under transitive_sources,
# installed from Git at their pinned commit after the hashed requirements. The URLs are never
# fetched: the uv stand-in records the install and the python stand-in reports direct_url.json.
HELPER_URL, HELPER_SHA = "https://git.example.org/vendor/helper.git", "8" * 40
ZETA_URL, ZETA_SHA = "https://git.example.org/vendor/zeta-tools.git", "9" * 40
OTHER_URL, OTHER_SHA = "https://git.example.org/vendor/other.git", "a" * 40
HELPER = {"name": "helper", "url": HELPER_URL, "sha": HELPER_SHA}
ZETA = {"name": "zeta_tools", "url": ZETA_URL, "sha": ZETA_SHA}
# As a lock.json states them: the registry label need not be the distribution name.
REGISTERED = [
    {"name": "zeta-label", "url": ZETA_URL, "ref": "main", "sha": ZETA_SHA},
    {"name": "helper-label", "url": HELPER_URL, "ref": "v1.0", "sha": HELPER_SHA},
]


def installed_from_git(name, url, commit_id):
    """An inspected distribution whose direct_url.json records a Git commit."""
    direct_url = {"url": url, "vcs_info": {"vcs": "git", "commit_id": commit_id}}
    return {"name": name, "version": "0.1.0", "direct_url": json.dumps(direct_url)}


def git_source_checkout(tmp_path, register_head, stand_ins, extra):
    """A registered rfd4 checkout whose revision registers HELPER and ZETA, and its resolution."""
    source = git_checkout(
        tmp_path / "source",
        {"pyproject.toml": "[project]\nname = 'rfd4'\n", "rfd4_proteina/__init__.py": ""},
    )
    register_head(source.sha, "rfd4", transitive_sources=REGISTERED)
    stand_ins.imports(source.path, "rfd4_proteina", extra)
    resolution = write_resolution(
        tmp_path / "resolution",
        source_sha=source.sha,
        source_tree=source.tree,
        pyproject_sha256=file_digest(source.path / "pyproject.toml"),
        git_sources=[HELPER, ZETA],
    )
    return source, resolution


def test_git_sources_must_be_registered_transitive_sources(two_revision_registry, tmp_path):
    document = two_revision_registry.document
    document["revisions"][0]["transitive_sources"] = [*REGISTERED, "a note"]
    document["revisions"][1]["transitive_sources"] = [
        {"name": "other", "url": OTHER_URL, "sha": OTHER_SHA}
    ]
    two_revision_registry.path.write_text(json.dumps(document))
    revisions._lock.cache_clear()

    accepted = write_resolution(tmp_path / "accepted", git_sources=[HELPER, ZETA])
    assert provision.validate_resolution("rfd4", accepted)["git_sources"] == [HELPER, ZETA]
    single = write_resolution(tmp_path / "single", git_sources=[ZETA])
    assert provision.validate_resolution("rfd4", single)["git_sources"] == [ZETA]

    unregistered = {
        "unknown url": {**HELPER, "url": "https://git.example.org/vendor/unknown.git"},
        "wrong sha": {**HELPER, "sha": "b" * 40},
        "another revision's source": {"name": "helper", "url": OTHER_URL, "sha": OTHER_SHA},
        "url of one, sha of another": {**HELPER, "sha": ZETA_SHA},
        "url without .git": {**HELPER, "url": HELPER_URL.removesuffix(".git")},
    }
    for case, entry in unregistered.items():
        directory = write_resolution(tmp_path / case.replace(" ", "-"), git_sources=[entry])
        message = (
            f"resolution.json git_sources entry 'helper' ({entry['url']}@{entry['sha']}) "
            "is not a transitive source of revision r1"
        )
        with pytest.raises(ValueError, match=re.escape(message)):
            provision.validate_resolution("rfd4", directory)

    malformed = {
        "not a list": ({"helper": HELPER}, "git_sources must be a list"),
        "not an object": (["helper"], "git_sources must be a list"),
        "no sha": ([{"name": "helper", "url": HELPER_URL}], "entry 'helper' must have a sha of 40"),
        "short sha": ([{**HELPER, "sha": HELPER_SHA[:-1]}], "entry 'helper' must have a sha"),
        "upper sha": ([{**HELPER, "sha": "C" * 40}], "entry 'helper' must have a sha"),
        "plain http": (
            [{**HELPER, "url": "http://git.example.org/vendor/helper.git"}],
            "entry 'helper' must have a url that starts with https://",
        ),
        "ssh": (
            [{**HELPER, "url": "git@git.example.org:vendor/helper.git"}],
            "entry 'helper' must have a url that starts with https://",
        ),
        "name with a space": (
            [{**HELPER, "name": "helper tools"}],
            "entry 'helper tools' must have a package name",
        ),
        "name with a specifier": (
            [{**HELPER, "name": "helper>=1"}],
            "entry 'helper>=1' must have a package name",
        ),
        "unordered": ([ZETA, HELPER], "git_sources must be ordered by name"),
        "twice": ([HELPER, {**HELPER, "name": "Helper"}], "names 'Helper' twice"),
    }
    for case, (entries, message) in malformed.items():
        directory = write_resolution(tmp_path / case.replace(" ", "-"), git_sources=entries)
        with pytest.raises(ValueError, match=re.escape(message)):
            provision.validate_resolution("rfd4", directory)


def test_git_sources_install_between_packages_and_project(register_head, stand_ins, tmp_path):
    extra = [
        installed_from_git("helper", HELPER_URL, HELPER_SHA),
        installed_from_git("zeta-tools", ZETA_URL, ZETA_SHA),
    ]
    source, resolution = git_source_checkout(tmp_path, register_head, stand_ins, extra)
    destination = tmp_path / "environment"
    binding = provision.install_runtime("rfd4", resolution, source.path, destination)
    assert binding["source"]["revision"] == source.sha

    python = str(destination / "prefix" / "bin" / "python")
    requirements = str(destination / "resolution" / "requirements.txt")
    install = ["uv", "pip", "install", "--python", python]
    git = [*install, "--no-deps", "--constraint", requirements]
    assert stand_ins.calls("uv") == [
        [*install, "--require-hashes", "--requirements", requirements],
        [*git, f"helper @ git+{HELPER_URL}@{HELPER_SHA}"],
        [*git, f"zeta_tools @ git+{ZETA_URL}@{ZETA_SHA}"],
        [
            *install,
            "--editable",
            str(source.path),
            "--no-build-isolation",
            "--offline",
            "--constraint",
            requirements,
        ],
        ["uv", "pip", "check", "--python", python],
        ["uv", "pip", "freeze", "--python", python],
    ]
    installed = json.loads((destination / "installed.json").read_text())
    assert [p["name"] for p in installed["packages"]][-2:] == ["helper", "zeta-tools"]
    kept = json.loads((destination / "resolution" / "resolution.json").read_text())
    assert kept["git_sources"] == [HELPER, ZETA]


def test_installed_commit_must_equal_the_pin(register_head, stand_ins, tmp_path):
    helper = installed_from_git("helper", HELPER_URL, HELPER_SHA)
    stale = "c" * 40
    without_vcs = {**helper, "direct_url": json.dumps({"url": "file:///wheels/helper.whl"})}
    cases = {
        "another commit": (
            [helper, installed_from_git("zeta_tools", ZETA_URL, stale)],
            f"The installed zeta_tools records commit {stale}, not the pinned {ZETA_SHA}",
        ),
        "no direct_url.json": (
            [{**helper, "direct_url": None}, installed_from_git("Zeta.Tools", ZETA_URL, ZETA_SHA)],
            f"The installed helper records commit None, not the pinned {HELPER_SHA}",
        ),
        "no vcs_info": (
            [without_vcs, installed_from_git("zeta_tools", ZETA_URL, ZETA_SHA)],
            f"The installed helper records commit None, not the pinned {HELPER_SHA}",
        ),
        "not installed": (
            [helper],
            f"The installed zeta_tools records commit None, not the pinned {ZETA_SHA}",
        ),
    }
    source, resolution = git_source_checkout(tmp_path, register_head, stand_ins, ())
    for case, (extra, message) in cases.items():
        stand_ins.imports(source.path, "rfd4_proteina", extra)
        destination = tmp_path / case.replace(" ", "-")
        with pytest.raises(ValueError, match=re.escape(message)):
            provision.install_runtime("rfd4", resolution, source.path, destination)
        assert (destination / "prefix").is_dir()
        assert not (destination / "installed.json").exists()
        assert not (destination / "binding.json").exists()


def test_git_source_cannot_shadow_a_locked_package(two_revision_registry, tmp_path):
    document = two_revision_registry.document
    shadows = [
        {"name": "alpha_pkg", "url": HELPER_URL, "sha": HELPER_SHA},
        {"name": "Alpha.Pkg", "url": HELPER_URL, "sha": HELPER_SHA},
        {"name": "beta", "url": ZETA_URL, "sha": ZETA_SHA},
    ]
    document["revisions"][0]["transitive_sources"] = REGISTERED
    two_revision_registry.path.write_text(json.dumps(document))
    revisions._lock.cache_clear()
    for index, entry in enumerate(shadows):
        locked = re.sub(r"[-_.]+", "-", entry["name"]).lower()
        directory = write_resolution(tmp_path / str(index), git_sources=[entry])
        message = (
            f"resolution.json git_sources entry {entry['name']!r} shadows the locked "
            f"package {locked}"
        )
        with pytest.raises(ValueError, match=re.escape(message)):
            provision.validate_resolution("rfd4", directory)
    other_name = write_resolution(tmp_path / "other-name", git_sources=[HELPER])
    assert provision.validate_resolution("rfd4", other_name)["git_sources"] == [HELPER]


def test_resolution_without_git_sources_is_unchanged(register_head, stand_ins, tmp_path):
    examples = sorted(RESOLUTIONS.glob("*/*/*/resolution.json")) if RESOLUTIONS.is_dir() else []
    if not examples:
        pytest.skip("no example resolution beside the tests")
    # Every example validates to its own record, whether or not it lists Git sources.
    for path in examples:
        record = json.loads(path.read_bytes())
        assert provision.validate_resolution(path.parts[-4], path.parent) == record

    source = git_checkout(
        tmp_path / "source",
        {"pyproject.toml": "[project]\nname = 'rfd4'\n", "rfd4_proteina/__init__.py": ""},
    )
    register_head(source.sha, "rfd4")
    stand_ins.imports(source.path, "rfd4_proteina")
    fields = {
        "source_sha": source.sha,
        "source_tree": source.tree,
        "pyproject_sha256": file_digest(source.path / "pyproject.toml"),
    }
    for name, extra in (("absent", {}), ("empty", {"git_sources": []})):
        resolution = write_resolution(tmp_path / name, **fields, **extra)
        destination = tmp_path / f"environment-{name}"
        provision.install_runtime("rfd4", resolution, source.path, destination)
        python = str(destination / "prefix" / "bin" / "python")
        uv = stand_ins.calls("uv")[-4:]
        assert [call[1:3] for call in uv] == [["pip", "install"]] * 2 + [
            ["pip", "check"],
            ["pip", "freeze"],
        ]
        assert "--require-hashes" in uv[0] and "--editable" in uv[1]
        assert all("--no-deps" not in call for call in stand_ins.calls("uv"))
        assert uv[0][uv[0].index("--python") + 1] == python


# Overrides of a resolution: pins that replace what a package declares, so that a resolution
# can reproduce a validated environment that differs from the upstream metadata. The uv
# stand-in below also keeps the text of an --override file and answers `pip check` with a
# prepared report.
OVERRIDE_UV_STAND_IN = (
    UV_STAND_IN
    + """if "--override" in sys.argv:
    listed = pathlib.Path(sys.argv[sys.argv.index("--override") + 1])
    (ROOT / (listed.stem + ".seen")).write_text(listed.read_text())
if sys.argv[1:3] == ["pip", "check"] and (ROOT / "check.json").exists():
    report = json.loads((ROOT / "check.json").read_text())
    sys.stderr.write(report["text"])
    raise SystemExit(report["status"])
"""
)
GAMMA_REQUIREMENTS = SYNTHETIC_REQUIREMENTS + f"gamma==3.0+cu128 \\\n    --hash=sha256:{'f' * 64}\n"
GAMMA_PACKAGES = {**SYNTHETIC_PACKAGES, "gamma": "3.0+cu128"}


def policy(*overrides):
    return {"torch_backend": None, "extra": None, "overrides": list(overrides)}


def check_report(*conflicts, status=1):
    noun = "incompatibility" if len(conflicts) == 1 else "incompatibilities"
    lines = ["Checked 3 packages in 1ms", f"Found {len(conflicts)} {noun}", *conflicts]
    return {"text": "".join(f"{line}\n" for line in lines), "status": status}


def override_checkout(tmp_path, register_head, stand_ins, *overrides, gamma=False):
    """A registered rfd4 checkout, its resolution with ``overrides`` and the stand-in root.

    ``gamma`` also locks and installs ``gamma==3.0+cu128``, a version with a local suffix.
    """
    source = git_checkout(
        tmp_path / "source",
        {"pyproject.toml": "[project]\nname = 'rfd4'\n", "rfd4_proteina/__init__.py": ""},
    )
    register_head(source.sha, "rfd4")
    local = [{"name": "gamma", "version": "3.0+cu128", "direct_url": None}] if gamma else []
    stand_ins.imports(source.path, "rfd4_proteina", extra=local)
    root = tmp_path / "stand-ins"
    uv = root / "prefix" / "uv"
    header = f"#!{sys.executable}\n" + STAND_IN_HEADER.format(root=str(root))
    uv.write_text(header + OVERRIDE_UV_STAND_IN)
    fields = {
        "source_sha": source.sha,
        "source_tree": source.tree,
        "pyproject_sha256": file_digest(source.path / "pyproject.toml"),
    }
    if overrides:
        fields["policy"] = policy(*overrides)
    if gamma:
        fields.update(requirements=GAMMA_REQUIREMENTS, packages=GAMMA_PACKAGES)
    return source, write_resolution(tmp_path / "resolution", **fields), root


def test_resolution_overrides_must_name_locked_versions(two_revision_registry, tmp_path):
    def resolution(name, overrides):
        return write_resolution(
            tmp_path / name,
            requirements=GAMMA_REQUIREMENTS,
            packages=GAMMA_PACKAGES,
            policy={"torch_backend": None, "extra": None, "overrides": overrides},
        )

    accepted = (
        ["alpha_pkg==1.0"],
        ["Alpha.Pkg==1.0", "gamma==3.0"],
        ["gamma==3.0+cu128", "beta==2.0.post1"],
    )
    for index, overrides in enumerate(accepted):
        record = provision.validate_resolution("rfd4", resolution(f"accepted{index}", overrides))
        assert record["policy"]["overrides"] == overrides
    git = f"alpha-pkg @ git+{HELPER_URL}@{HELPER_SHA}"
    refused = (
        ([], "resolution.json policy overrides must be a non-empty list"),
        ("alpha-pkg==1.0", "resolution.json policy overrides must be a non-empty list"),
        ([1], "resolution.json policy override 1 must be NAME==VERSION"),
        (["beta>=2"], "resolution.json policy override 'beta>=2' must be NAME==VERSION"),
        ([git], f"resolution.json policy override {git!r} must be NAME==VERSION"),
        (["delta==1.0"], "resolution.json policy override 'delta==1.0' names no locked package"),
        (["beta==2.0"], "'beta==2.0' differs from the locked beta==2.0.post1"),
        (["gamma==3.0+cu129"], "'gamma==3.0+cu129' differs from the locked gamma==3.0+cu128"),
        (["alpha-pkg==1.0", "Alpha_Pkg==1.0"], "policy overrides name alpha-pkg twice"),
    )
    for index, (overrides, message) in enumerate(refused):
        with pytest.raises(ValueError, match=re.escape(message)):
            provision.validate_resolution("rfd4", resolution(f"refused{index}", overrides))


def test_install_passes_overrides_to_the_editable_install(register_head, stand_ins, tmp_path):
    overrides = ("beta==2.0.post1", "Alpha_Pkg==1.0")
    source, resolution, root = override_checkout(tmp_path, register_head, stand_ins, *overrides)
    destination = tmp_path / "environment"
    provision.install_runtime("rfd4", resolution, source.path, destination)

    python = str(destination / "prefix" / "bin" / "python")
    requirements = str(destination / "resolution" / "requirements.txt")
    install = ["uv", "pip", "install", "--python", python]
    packages, editable, check, freeze = stand_ins.calls("uv")
    assert packages == [*install, "--require-hashes", "--requirements", requirements]
    assert editable[:-1] == [
        *install,
        "--editable",
        str(source.path),
        "--no-build-isolation",
        "--offline",
        "--constraint",
        requirements,
        "--override",
    ]
    assert Path(editable[-1]).name == "overrides.txt" and not Path(editable[-1]).exists()
    assert (root / "overrides.seen").read_text() == "beta==2.0.post1\nAlpha_Pkg==1.0\n"
    assert check == ["uv", "pip", "check", "--python", python, "--color", "never"]
    assert freeze == ["uv", "pip", "freeze", "--python", python]
    assert sorted(path.name for path in destination.iterdir()) == [
        "binding.json",
        "installation.json",
        "installed.json",
        "prefix",
        "requirements.resolved.txt",
        "resolution",
    ]
    installed = json.loads((destination / "installed.json").read_text())
    assert installed["metadata_conflicts"] == []


def test_install_accepts_only_conflicts_an_override_explains(register_head, stand_ins, tmp_path):
    source, resolution, root = override_checkout(
        tmp_path, register_head, stand_ins, "beta==2.0.post1"
    )
    explained = "The package `rfd4` requires `beta==1.0`, but `2.0.post1` is installed"
    ranged = "The package `Other.Tool` requires `Beta>=0.1,<2`, but `2.0.post1` is installed"
    (root / "check.json").write_text(json.dumps(check_report(explained, ranged)))
    destination = tmp_path / "explained"
    provision.install_runtime("rfd4", resolution, source.path, destination)
    installed = json.loads((destination / "installed.json").read_text())
    assert installed["metadata_conflicts"] == [
        {"package": "rfd4", "requires": "beta==1.0", "installed": "2.0.post1"},
        {"package": "Other.Tool", "requires": "Beta>=0.1,<2", "installed": "2.0.post1"},
    ]

    unexplained = "uv pip check reports a conflict the resolution policy does not explain: "
    unrecognized = "uv pip check exited with status 1 and its report is not recognized"
    other = "The package `rfd4` requires `alpha-pkg<1`, but `1.0` is installed"
    dependent = "The package `beta` requires `alpha-pkg<1`, but `1.0` is installed"
    stale = "The package `rfd4` requires `beta==1.0`, but `9.9` is installed"
    missing = "The package `rfd4` requires `gamma`, but it's not installed"
    trailing = explained + " and `gamma` is missing"
    cases = {
        "another package": (check_report(explained, other), unexplained + other),
        "the overridden package as the dependent": (
            check_report(dependent),
            unexplained + dependent,
        ),
        "another installed version": (check_report(stale), unexplained + stale),
        "a missing dependency": (check_report(missing), unexplained + missing),
        "text after the conflict": (check_report(trailing), unexplained + trailing),
        "a wrong count": (
            {"text": f"Found 2 incompatibilities\n{explained}\n", "status": 1},
            unrecognized,
        ),
        "two counts": (
            {
                "text": f"Found 2 incompatibilities\n{explained}\nFound 1 incompatibility\n",
                "status": 1,
            },
            unrecognized,
        ),
        "no report": ({"text": "error: no environment\n", "status": 1}, unrecognized),
    }
    for case, (report, message) in cases.items():
        (root / "check.json").write_text(json.dumps(report))
        refused = tmp_path / case.replace(" ", "-")
        with pytest.raises(ValueError, match=re.escape(message)):
            provision.install_runtime("rfd4", resolution, source.path, refused)
        assert (refused / "prefix").is_dir()
        assert not (refused / "installed.json").exists()
        assert not (refused / "binding.json").exists()


def test_install_compares_a_conflict_with_the_locked_local_version(
    register_head, stand_ins, tmp_path
):
    source, resolution, root = override_checkout(
        tmp_path, register_head, stand_ins, "gamma==3.0", gamma=True
    )
    conflict = "The package `rfd4` requires `gamma==2.0`, but `{}` is installed"
    (root / "check.json").write_text(json.dumps(check_report(conflict.format("3.0+cu128"))))
    destination = tmp_path / "local"
    provision.install_runtime("rfd4", resolution, source.path, destination)
    assert (root / "overrides.seen").read_text() == "gamma==3.0\n"
    installed = json.loads((destination / "installed.json").read_text())
    assert installed["metadata_conflicts"] == [
        {"package": "rfd4", "requires": "gamma==2.0", "installed": "3.0+cu128"}
    ]

    # The installed version must be the locked one, local suffix included.
    for index, version in enumerate(("3.0", "3.0+cu129")):
        line = conflict.format(version)
        (root / "check.json").write_text(json.dumps(check_report(line)))
        refused = tmp_path / f"other{index}"
        with pytest.raises(ValueError, match=re.escape("does not explain: " + line)):
            provision.install_runtime("rfd4", resolution, source.path, refused)
        assert not (refused / "installed.json").exists()


def test_install_without_overrides_requires_a_clean_check(register_head, stand_ins, tmp_path):
    source, resolution, root = override_checkout(tmp_path, register_head, stand_ins)
    conflict = "The package `rfd4` requires `beta==1.0`, but `2.0.post1` is installed"
    (root / "check.json").write_text(json.dumps(check_report(conflict)))
    refused = tmp_path / "refused"
    with pytest.raises(subprocess.CalledProcessError):
        provision.install_runtime("rfd4", resolution, source.path, refused)
    assert not (refused / "installed.json").exists()

    (root / "check.json").unlink()
    destination = tmp_path / "environment"
    provision.install_runtime("rfd4", resolution, source.path, destination)
    assert not any("--override" in call for call in stand_ins.calls("uv"))
    assert not any("--color" in call for call in stand_ins.calls("uv"))
    assert not (root / "overrides.seen").exists()
    assert "metadata_conflicts" not in json.loads((destination / "installed.json").read_text())


# Excluded requirements of a resolution: distributions that locked packages require but that
# the environment must not install, such as the wheels of another CUDA major version.
NEVER = ' ; sys_platform == "never"\n'


def exclusion_checkout(tmp_path, register_head, stand_ins, excluded, *overrides, extra=()):
    """A registered rfd4 checkout and its resolution with ``excluded`` requirements."""
    source, _, root = override_checkout(tmp_path, register_head, stand_ins)
    stand_ins.imports(source.path, "rfd4_proteina", extra=list(extra))
    selected = {"torch_backend": None, "extra": None, "excluded_requirements": list(excluded)}
    if overrides:
        selected["overrides"] = list(overrides)
    resolution = write_resolution(
        tmp_path / "excluding",
        source_sha=source.sha,
        source_tree=source.tree,
        pyproject_sha256=file_digest(source.path / "pyproject.toml"),
        policy=selected,
    )
    return source, resolution, root


def test_resolution_excluded_requirements_must_be_absent_distributions(
    two_revision_registry, tmp_path
):
    two_revision_registry.document["revisions"][0]["transitive_sources"] = REGISTERED
    two_revision_registry.path.write_text(json.dumps(two_revision_registry.document))
    revisions._lock.cache_clear()

    def resolution(name, excluded, **fields):
        return write_resolution(
            tmp_path / name,
            policy={"torch_backend": None, "extra": None, "excluded_requirements": excluded},
            **fields,
        )

    accepted = ["gamma-ops-cu13", "Delta_Tool"]
    record = provision.validate_resolution("rfd4", resolution("accepted", accepted))
    assert record["policy"]["excluded_requirements"] == accepted
    prefix = "resolution.json policy excluded_requirements"
    refused = (
        ([], f"{prefix} must be a non-empty list", {}),
        ("gamma", f"{prefix} must be a non-empty list", {}),
        ([1], f"{prefix} entry 1 must be a package name", {}),
        (["gamma>=1"], f"{prefix} entry 'gamma>=1' must be a package name", {}),
        (["gamma ; python_version"], "must be a package name", {}),
        (["Alpha.Pkg"], f"{prefix} entry 'Alpha.Pkg' names the locked package alpha-pkg", {}),
        (["gamma", "Gamma"], f"{prefix} names gamma twice", {}),
        (["Helper"], f"{prefix} entry 'Helper' names a Git source", {"git_sources": [HELPER]}),
    )
    for index, (excluded, message, fields) in enumerate(refused):
        with pytest.raises(ValueError, match=re.escape(message)):
            provision.validate_resolution("rfd4", resolution(f"r{index}", excluded, **fields))


def test_install_excludes_requirements_from_both_installs(register_head, stand_ins, tmp_path):
    source, resolution, root = exclusion_checkout(
        tmp_path, register_head, stand_ins, ["Gamma_Ops", "delta"], "beta==2.0.post1"
    )
    destination = tmp_path / "environment"
    provision.install_runtime("rfd4", resolution, source.path, destination)

    python = str(destination / "prefix" / "bin" / "python")
    requirements = str(destination / "resolution" / "requirements.txt")
    install = ["uv", "pip", "install", "--python", python]
    packages, editable, check, _ = stand_ins.calls("uv")
    assert packages[:-1] == [
        *install,
        "--require-hashes",
        "--requirements",
        requirements,
        "--override",
    ]
    assert Path(packages[-1]).name == "exclusions.txt" and not Path(packages[-1]).exists()
    never = f"gamma-ops{NEVER}delta{NEVER}"
    assert (root / "exclusions.seen").read_text() == never
    assert Path(editable[-1]).name == "overrides.txt" and editable[-2] == "--override"
    assert (root / "overrides.seen").read_text() == "beta==2.0.post1\n" + never
    assert check == ["uv", "pip", "check", "--python", python, "--color", "never"]
    installed = json.loads((destination / "installed.json").read_text())
    assert installed["excluded_requirements"] == ["delta", "gamma-ops"]
    assert installed["metadata_conflicts"] == []


def test_install_accepts_only_missing_excluded_requirements(register_head, stand_ins, tmp_path):
    source, resolution, root = exclusion_checkout(
        tmp_path, register_head, stand_ins, ["gamma-ops", "delta"]
    )
    plain = "The package `beta` requires `Gamma.Ops>=0.13,<0.14`, but it's not installed"
    marked = (
        "The package `alpha_pkg` requires `delta>=13 ; sys_platform == 'linux'`, "
        "but it's not installed"
    )
    (root / "check.json").write_text(json.dumps(check_report(plain, marked)))
    destination = tmp_path / "explained"
    provision.install_runtime("rfd4", resolution, source.path, destination)
    installed = json.loads((destination / "installed.json").read_text())
    assert installed["metadata_conflicts"] == [
        {"package": "beta", "requires": "Gamma.Ops>=0.13,<0.14", "installed": None},
        {
            "package": "alpha_pkg",
            "requires": "delta>=13 ; sys_platform == 'linux'",
            "installed": None,
        },
    ]

    unexplained = "uv pip check reports a conflict the resolution policy does not explain: "
    cases = {
        "another missing package": "The package `beta` requires `epsilon`, but it's not installed",
        "a version conflict": "The package `beta` requires `delta<1`, but `13.0` is installed",
    }
    for case, line in cases.items():
        (root / "check.json").write_text(json.dumps(check_report(plain, line)))
        refused = tmp_path / case.replace(" ", "-")
        with pytest.raises(ValueError, match=re.escape(unexplained + line)):
            provision.install_runtime("rfd4", resolution, source.path, refused)
        assert not (refused / "installed.json").exists()


def test_install_refuses_an_installed_excluded_requirement(register_head, stand_ins, tmp_path):
    present = {"name": "Gamma_Ops", "version": "0.13.0", "direct_url": None}
    source, resolution, _ = exclusion_checkout(
        tmp_path, register_head, stand_ins, ["gamma-ops"], extra=[present]
    )
    destination = tmp_path / "environment"
    message = "The environment installs excluded requirements: gamma-ops"
    with pytest.raises(ValueError, match=re.escape(message)):
        provision.install_runtime("rfd4", resolution, source.path, destination)
    assert not (destination / "installed.json").exists()
    assert not (destination / "binding.json").exists()


def test_resolution_may_require_a_prebuild_file(two_revision_registry, tmp_path):
    def resolution(name, **selected):
        return write_resolution(
            tmp_path / name, policy={"torch_backend": None, "extra": None, **selected}
        )

    record = provision.validate_resolution("rfd4", resolution("declared", requires_prebuild=True))
    assert record["policy"]["requires_prebuild"] is True
    message = "resolution.json policy requires_prebuild must be true when present"
    for index, value in enumerate((False, None, 1, "true")):
        with pytest.raises(ValueError, match=message):
            provision.validate_resolution("rfd4", resolution(f"r{index}", requires_prebuild=value))

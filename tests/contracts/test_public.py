import glob
import json
import tomllib
from importlib.resources import files
from pathlib import Path
from types import SimpleNamespace

import pytest

from protrelay import provision, revisions
from protrelay.cli import main
from protrelay.contracts import Artifact, Component, Molecule, file_digest
from protrelay.tools import TOOLS, adapter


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


def test_packaged_resolution_and_instructions(capsys):
    from protrelay.provision import install_plan, validate_requirements
    from protrelay.contracts import file_digest

    for tool in TOOLS:
        plan = install_plan(tool)
        assert plan["instructions"].strip()
    locked = {tool for tool, _, _ in FROZEN_RESOLUTION_SHA256}
    assert locked == {"bindcraft2", "rfd4"}
    for tool in sorted(locked):
        plan = install_plan(tool)
        registry = revisions.lock(tool)
        assert [row["source_sha"] for row in plan["revisions"]] == [
            revision.sha for revision in registry.revisions
        ]
        assert plan["locked_profiles"] == sorted(
            {profile for revision in registry.revisions for profile in revision.environments}
        )
        environments = [
            (entry.sha, profile, relative)
            for entry in registry.revisions
            for profile, relative in entry.environments.items()
        ]
        for sha, profile, relative in environments:
            directory = files(TOOLS[tool]).joinpath(relative)
            resolution = json.loads(directory.joinpath("resolution.json").read_text())
            assert (resolution["source_sha"], resolution["profile"]) == (sha, profile)
            assert (
                file_digest(directory.joinpath("requirements.txt"))
                == resolution["requirements_sha256"]
            )
            assert (
                file_digest(directory.joinpath("conda-explicit.txt"))
                == resolution["conda_explicit_sha256"]
            )
            assert (
                validate_requirements(directory.joinpath("requirements.txt"))
                == resolution["packages"]
            )
    main(["install", "rfd4"])
    assert json.loads(capsys.readouterr().out)["tool"] == "rfd4"


def test_collect_checks_exact_model_variant(tmp_path):
    invocation = tmp_path / "invocation.json"
    invocation.write_text(json.dumps({"tool": "esmfold2-fast", "argv": [], "cwd": str(tmp_path)}))
    with pytest.raises(SystemExit) as error:
        main(["collect", "esmfold2-full", str(invocation), "--member", "one"])
    assert error.value.code == 2


# sha256 of every packaged resolution.json, by (tool, source sha, profile). installation.json
# markers of built prefixes store these digests, so the bytes must never change. The table is
# complete: each environment a newly registered revision declares appends one row.
FROZEN_RESOLUTION_SHA256 = {
    ("rfd4", "834392d06fd78883edb2b4ef358abdbbc39f3dd6", "local-blackwell"): (
        "2e7a691372e5a952342476fe5ad73a2e2204f20d36b23b58bc6bb8effed2aba9"
    ),
    ("rfd4", "834392d06fd78883edb2b4ef358abdbbc39f3dd6", "sherlock-h100"): (
        "dc1aab8d7c5b50cf8ceadee809572efff90bee99e5bba123ecdfa2f4fbeddabe"
    ),
    ("bindcraft2", "8c1a858fdc1bfc94c60846ff11a0d01c9aa44136", "local-blackwell"): (
        "5cb51f1d213459bba4deec07807a90110d669dd919f5a595c77cf0d01a5566dd"
    ),
    ("bindcraft2", "8c1a858fdc1bfc94c60846ff11a0d01c9aa44136", "sherlock-h100"): (
        "107305b6bb120fbe2d041f05db23a45bb25f14672f25c0d35ab8994a2eaaece0"
    ),
}
LOCKED_ENVIRONMENTS = sorted(FROZEN_RESOLUTION_SHA256)
SHA_ONE, SHA_TWO = "1" * 40, "2" * 40


def packaged_resolution(tool, sha, profile):
    """The resolution.json that registered revision `sha` of `tool` names for `profile`."""
    revision = revisions.lock(tool).select(sha)
    return revisions.lock_path(tool).parent / revision.environments[profile] / "resolution.json"


def test_every_packaged_environment_is_frozen():
    registered = {
        (tool, revision.sha, profile)
        for tool in TOOLS
        if (registry := revisions.lock(tool)) is not None
        for revision in registry.revisions
        for profile in revision.environments
    }
    assert registered == set(FROZEN_RESOLUTION_SHA256)


@pytest.fixture
def two_revision_registry(tmp_path, monkeypatch):
    """Register a toy two-revision lock under the rfd4 label, each revision with one profile."""
    document = {
        "schema_version": 2,
        "revisions": [
            {
                "id": "r1",
                "adapter_api": 1,
                "source": {"sha": SHA_ONE},
                "environments": {"alpha": "locks/alpha"},
            },
            {
                "id": "r2",
                "adapter_api": 1,
                "source": {"sha": SHA_TWO},
                "environments": {"beta": "envs/beta"},
            },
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


class Reached(Exception):
    """Raised by a stand-in for the resolution check to stop install_runtime there."""


def stub_identity(monkeypatch, source_sha, source_tree="0" * 40, pyproject_sha256="0" * 64):
    """Stand in for the Git inspection of the source checkout."""
    identity = {
        "source_sha": source_sha,
        "source_tree": source_tree,
        "pyproject_sha256": pyproject_sha256,
    }
    monkeypatch.setattr(provision, "source_identity", lambda source: dict(identity))


def stop_at_resolution(monkeypatch):
    reached = []

    def check(path, source):
        reached.append(path)
        raise Reached

    monkeypatch.setattr(provision, "_validated_resolution", check)
    return reached


def test_install_plan_lists_every_registered_revision():
    for tool in TOOLS:
        plan = provision.install_plan(tool)
        registry = revisions.lock(tool)
        assert "source_sha" not in plan
        assert plan["lock"] == json.loads(revisions.lock_path(tool).read_text())
        if registry is None:
            assert tool in revisions.NO_REVISIONS
            assert plan["revisions"] == [] and plan["locked_profiles"] == []
            continue
        assert plan["revisions"] == [
            {
                "id": revision.id,
                "source_sha": revision.sha,
                "adapter_api": revision.adapter_api,
                "profiles": sorted(revision.environments),
            }
            for revision in registry.revisions
        ]
        profiles = ["local-blackwell", "sherlock-h100"] if tool in {"rfd4", "bindcraft2"} else []
        assert plan["locked_profiles"] == profiles
        assert all(row["profiles"] == profiles for row in plan["revisions"])


def test_install_plan_with_several_revisions_unions_their_profiles(two_revision_registry):
    plan = provision.install_plan("rfd4")
    assert [(row["id"], row["source_sha"], row["profiles"]) for row in plan["revisions"]] == [
        ("r1", SHA_ONE, ["alpha"]),
        ("r2", SHA_TWO, ["beta"]),
    ]
    assert plan["locked_profiles"] == ["alpha", "beta"]
    assert plan["lock"] == two_revision_registry.document
    plan["lock"]["revisions"].clear()
    assert revisions.lock("rfd4").raw == two_revision_registry.document


def test_environment_directories_exist_and_are_all_registered():
    for tool in TOOLS:
        registry = revisions.lock(tool)
        if registry is None:
            continue
        base = revisions.lock_path(tool).parent
        declared = set()
        for revision in registry.revisions:
            for profile, relative in revision.environments.items():
                directory = base / relative
                declared.add(relative)
                for name in ("resolution.json", "requirements.txt", "conda-explicit.txt"):
                    assert (directory / name).is_file(), (tool, profile, name)
                record = json.loads((directory / "resolution.json").read_text())
                assert record["source_sha"] == revision.sha, (tool, profile)
        on_disk = {
            path.parent.relative_to(base).as_posix()
            for path in (base / "locks").rglob("resolution.json")
        }
        assert on_disk == declared, tool


def test_package_data_ships_nested_environment_locks(tmp_path):
    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    if not pyproject.is_file():
        pytest.skip("no pyproject.toml beside the tests")
    configuration = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    patterns = configuration["tool"]["setuptools"]["package-data"]["*"]
    for nested in ("locks/profile", "locks/v2/profile", "locks/v2/site/profile"):
        directory = tmp_path / nested
        directory.mkdir(parents=True)
        for name in ("resolution.json", "requirements.txt", "conda-explicit.txt"):
            (directory / name).write_text("x")
    shipped = {
        match
        for pattern in patterns
        for match in glob.glob(pattern, root_dir=tmp_path, recursive=True)
    }
    expected = {path.relative_to(tmp_path).as_posix() for path in (tmp_path / "locks").rglob("*.*")}
    assert len(expected) == 9 and expected <= shipped


@pytest.mark.parametrize(("tool", "sha", "profile"), LOCKED_ENVIRONMENTS)
def test_install_runtime_marker_is_unchanged(tool, sha, profile, tmp_path, monkeypatch):
    resolution = packaged_resolution(tool, sha, profile)
    digest = FROZEN_RESOLUTION_SHA256[tool, sha, profile]
    assert file_digest(resolution) == digest
    record = json.loads(resolution.read_text())
    source = tmp_path / "source"
    source.mkdir()
    destination = tmp_path / "environment"
    stub_identity(
        monkeypatch, record["source_sha"], record["source_tree"], record["pyproject_sha256"]
    )
    monkeypatch.setattr(provision, "_install_packages", lambda *args, **kwargs: None)
    monkeypatch.setattr(provision, "subprocess", SimpleNamespace(run=lambda *a, **k: None))
    binding = provision.install_runtime(tool, profile, source, destination)
    marker = {"source": str(source.resolve()), "resolution": digest}
    assert (destination / "installation.json").read_text() == json.dumps(marker, indent=2) + "\n"
    assert binding == {
        "kind": "conda",
        "entrypoint": "python",
        "prefix": str(destination / "prefix"),
        "source": {"checkout": str(source.resolve()), "revision": record["source_sha"]},
    }
    assert json.loads((destination / "binding.json").read_text()) == binding
    assert provision.install_runtime(tool, profile, source, destination) == binding


def test_install_runtime_refuses_unknown_profiles_and_unregistered_sources(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    destination = tmp_path / "environment"
    with pytest.raises(ValueError, match="Use the upstream installation recipe for boltzgen"):
        provision.install_runtime("boltzgen", "local-blackwell", source, destination)
    with pytest.raises(ValueError, match="Use the upstream installation recipe for colabfold"):
        provision.install_runtime("colabfold", "local-blackwell", source, destination)
    with pytest.raises(ValueError, match="locked profiles: local-blackwell, sherlock-h100"):
        provision.install_runtime("rfd4", "future-site", source, destination)
    stub_identity(monkeypatch, "0" * 40)
    registered = revisions.lock("rfd4").revisions[0]
    with pytest.raises(revisions.UnregisteredRevision) as error:
        provision.install_runtime("rfd4", "local-blackwell", source, destination)
    assert f"registered: {registered.id}={registered.sha}" in str(error.value)
    assert not destination.exists()


def test_install_runtime_takes_the_resolution_from_the_head_revision(
    two_revision_registry, tmp_path, monkeypatch
):
    source = tmp_path / "source"
    source.mkdir()
    reached = stop_at_resolution(monkeypatch)
    base = two_revision_registry.path.parent
    for head, profile, directory in (
        (SHA_ONE, "alpha", "locks/alpha"),
        (SHA_TWO, "beta", "envs/beta"),
    ):
        stub_identity(monkeypatch, head)
        with pytest.raises(Reached):
            provision.install_runtime("rfd4", profile, source, tmp_path / "environment")
        assert reached.pop() == base / directory / "resolution.json"
    stub_identity(monkeypatch, SHA_ONE)
    with pytest.raises(ValueError, match="rfd4 revision r1 has no locked profile 'beta'") as error:
        provision.install_runtime("rfd4", "beta", source, tmp_path / "environment")
    assert "locked profiles: alpha" in str(error.value)
    with pytest.raises(ValueError, match="locked profiles: alpha, beta"):
        provision.install_runtime("rfd4", "gamma", source, tmp_path / "environment")
    stub_identity(monkeypatch, "3" * 40)
    with pytest.raises(revisions.UnregisteredRevision, match=f"r1={SHA_ONE}, r2={SHA_TWO}"):
        provision.install_runtime("rfd4", "alpha", source, tmp_path / "environment")
    assert reached == [] and not (tmp_path / "environment").exists()


def test_install_profile_is_free_form_and_checked_against_the_registry(tmp_path, capsys):
    main(["install", "rfd4", "--profile", "future-site"])
    assert json.loads(capsys.readouterr().out)["tool"] == "rfd4"
    arguments = ["--source", str(tmp_path), "--destination", str(tmp_path / "environment")]
    with pytest.raises(SystemExit) as refused:
        main(["install", "rfd4", "--profile", "future-site", *arguments, "--apply"])
    assert refused.value.code == 2
    assert "locked profiles: local-blackwell, sherlock-h100" in capsys.readouterr().err
    assert not (tmp_path / "environment").exists()
    with pytest.raises(SystemExit) as refused:
        main(["install", "boltzgen", "--profile", "local-blackwell", *arguments, "--apply"])
    assert refused.value.code == 2
    assert "Use the upstream installation recipe for boltzgen" in capsys.readouterr().err
    with pytest.raises(SystemExit) as error:
        main(["install", "--help"])
    assert error.value.code == 0
    help_text = capsys.readouterr().out
    assert "--profile PROFILE" in help_text and "registered revision" in help_text
    assert "{local-blackwell" not in help_text


def test_install_cli_reports_an_unregistered_checkout_as_a_usage_error(
    tmp_path, capsys, monkeypatch
):
    stub_identity(monkeypatch, "0" * 40)
    arguments = ["--source", str(tmp_path), "--destination", str(tmp_path / "environment")]
    with pytest.raises(SystemExit) as refused:
        main(["install", "rfd4", "--profile", "local-blackwell", *arguments, "--apply"])
    assert refused.value.code == 2
    assert "is not registered" in capsys.readouterr().err
    assert not (tmp_path / "environment").exists()


@pytest.mark.parametrize("change", [{"profile": "sherlock-h100"}, {"source_sha": "0" * 40}])
def test_install_runtime_refuses_a_resolution_recorded_for_another_target(
    change, tmp_path, monkeypatch
):
    sha = revisions.lock("rfd4").revisions[0].sha
    record = json.loads(packaged_resolution("rfd4", sha, "local-blackwell").read_text())
    stub_identity(monkeypatch, sha, record["source_tree"], record["pyproject_sha256"])
    monkeypatch.setattr(
        provision, "_validated_resolution", lambda path, source: ({**record, **change}, [], [])
    )
    source = tmp_path / "source"
    source.mkdir()
    with pytest.raises(ValueError, match="records profile .* and source_sha") as refused:
        provision.install_runtime("rfd4", "local-blackwell", source, tmp_path / "environment")
    assert "local-blackwell" in str(refused.value) and sha in str(refused.value)
    assert not (tmp_path / "environment").exists()


def test_install_runtime_requires_an_adapter_api_the_adapter_serves(
    two_revision_registry, tmp_path, monkeypatch
):
    two_revision_registry.document["revisions"][0]["adapter_api"] = 2
    two_revision_registry.path.write_text(json.dumps(two_revision_registry.document))
    revisions._lock.cache_clear()
    reached = stop_at_resolution(monkeypatch)
    stub_identity(monkeypatch, SHA_ONE)
    source = tmp_path / "source"
    source.mkdir()
    with pytest.raises(ValueError, match=r"needs adapter_api 2; this adapter serves \[1\]"):
        provision.install_runtime("rfd4", "alpha", source, tmp_path / "environment")
    assert reached == [] and not (tmp_path / "environment").exists()

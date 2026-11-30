import json
from importlib.resources import files

import pytest

from protrelay.cli import main
from protrelay.contracts import Artifact, Component, Molecule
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
    for tool in ("bindcraft2", "rfd4"):
        plan = install_plan(tool)
        record = json.loads(
            files(TOOLS[tool]).joinpath("locks/local-blackwell/resolution.json").read_text()
        )
        assert record["source_sha"] == plan["source_sha"]
        assert plan["locked_profiles"] == ["local-blackwell", "sherlock-h100"]
        for profile in plan["locked_profiles"]:
            directory = files(TOOLS[tool]).joinpath("locks", profile)
            resolution = json.loads(directory.joinpath("resolution.json").read_text())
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

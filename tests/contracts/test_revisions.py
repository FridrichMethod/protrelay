"""The revision registry: schema 2 validation, lookups, packaged locks and frozen history."""

import ast
import copy
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from protrelay import revisions
from protrelay.revisions import (
    NO_REVISIONS,
    UnregisteredRevision,
    load_lock,
    lock,
    lock_path,
    parse_lock,
)
from protrelay.tools import TOOLS

SHA_A = "a" * 40
SHA_B = "b" * 40
DIGEST = "1" * 64

GOOD = {
    "schema_version": 2,
    "binding_kinds": ["executable", "venv"],
    "entrypoint": "python",
    "revisions": [
        {
            "id": "v1",
            "adapter_api": 1,
            "code_license": "MIT",
            "python": "3.12",
            "source": {"url": "https://example.invalid/x.git", "sha": SHA_A},
            "models": [{"id": "m1"}, {"id": "m2"}],
            "artifacts": [
                {"id": "a1", "sha256": DIGEST},
                {"id": "a2", "sha256": None},
                {"id": "a3"},
            ],
            "guarded_files": {"root": "src/pkg", "files": {"b/c.py": "2" * 64, "a.py": "3" * 64}},
            "environments": {"local": "locks/local", "site-2": "locks/site-2"},
        }
    ],
}


def second_revision(**changes):
    entry = {"id": "v2", "adapter_api": 2, "source": {"sha": SHA_B}, "models": [{"id": "m3"}]}
    entry.update(changes)
    return entry


def two_revisions():
    document = copy.deepcopy(GOOD)
    document["revisions"].append(second_revision())
    return parse_lock(json.dumps(document), "toy")


def edited(change):
    document = copy.deepcopy(GOOD)
    change(document)
    return json.dumps(document)


def revision_of(document):
    return document["revisions"][0]


def test_valid_lock_exposes_the_registered_revision():
    parsed = parse_lock(json.dumps(GOOD), "toy")
    assert parsed.tool == "toy"
    assert parsed.binding == {"binding_kinds": ["executable", "venv"], "entrypoint": "python"}
    assert parsed.raw == GOOD
    (entry,) = parsed.revisions
    assert (entry.id, entry.adapter_api, entry.code_license, entry.sha) == ("v1", 1, "MIT", SHA_A)
    assert entry.source["url"] == "https://example.invalid/x.git"
    assert entry.model_ids == ("m1", "m2")
    assert [model["id"] for model in entry.models] == ["m1", "m2"]
    assert entry.artifact("a1")["sha256"] == DIGEST
    assert entry.raw == GOOD["revisions"][0]
    assert entry.environments == {"local": "locks/local", "site-2": "locks/site-2"}
    root, files = entry.guarded
    assert root == "src/pkg"
    assert list(files) == ["b/c.py", "a.py"]
    files["extra"] = "x"
    assert "extra" not in entry.guarded[1]
    entry.environments["extra"] = "x"
    assert "extra" not in entry.environments


def test_optional_revision_fields_default_to_empty():
    document = {
        "schema_version": 2,
        "revisions": [{"id": "r", "adapter_api": 3, "source": {"sha": SHA_A}}],
    }
    (entry,) = parse_lock(json.dumps(document), "toy").revisions
    assert entry.guarded is None
    assert entry.environments == {}
    assert entry.models == () and entry.model_ids == ()
    assert entry.code_license is None
    assert parse_lock(json.dumps(document), "toy").binding == {}
    with pytest.raises(ValueError, match="no artifact 'x'"):
        entry.artifact("x")


def test_artifact_lookup_fails_closed_and_lists_ids():
    (entry,) = parse_lock(json.dumps(GOOD), "toy").revisions
    with pytest.raises(ValueError, match=r"no artifact 'nope'.*a1"):
        entry.artifact("nope")


REJECTED = {
    "schema missing": (lambda d: d.pop("schema_version"), "schema_version"),
    "schema 1": (lambda d: d.update(schema_version=1), "schema_version"),
    "schema 3": (lambda d: d.update(schema_version=3), "schema_version"),
    "schema bool": (lambda d: d.update(schema_version=True), "schema_version"),
    "schema float": (lambda d: d.update(schema_version=2.0), "schema_version"),
    "schema string": (lambda d: d.update(schema_version="2"), "schema_version"),
    "tool key unknown": (lambda d: d.update(bogus=1), "unsupported tool-level keys"),
    "tool key source": (lambda d: d.update(source={"sha": SHA_A}), "half-migrated"),
    "tool key models": (lambda d: d.update(models=[]), "half-migrated"),
    "tool key artifacts": (lambda d: d.update(artifacts=[]), "half-migrated"),
    "tool key code_license": (lambda d: d.update(code_license="MIT"), "half-migrated"),
    "tool key python": (lambda d: d.update(python="3.12"), "half-migrated"),
    "binding_kinds string": (lambda d: d.update(binding_kinds="venv"), "binding_kinds"),
    "binding_kinds item": (lambda d: d.update(binding_kinds=[1]), "binding_kinds"),
    "entrypoint empty": (lambda d: d.update(entrypoint=""), "entrypoint"),
    "binding_entry type": (lambda d: d.update(binding_entry=3), "binding_entry"),
    "revisions missing": (lambda d: d.pop("revisions"), "revisions"),
    "revisions empty": (lambda d: d.update(revisions=[]), "revisions"),
    "revisions object": (lambda d: d.update(revisions={}), "revisions"),
    "revision not object": (lambda d: d.update(revisions=[1]), "must be an object"),
    "revision key unknown": (lambda d: revision_of(d).update(bogus=1), "unsupported keys"),
    "id missing": (lambda d: revision_of(d).pop("id"), "id"),
    "id number": (lambda d: revision_of(d).update(id=5), "id"),
    "id empty": (lambda d: revision_of(d).update(id=""), "id"),
    "id space": (lambda d: revision_of(d).update(id="a b"), "id"),
    "id slash": (lambda d: revision_of(d).update(id="a/b"), "id"),
    "id non-ascii": (lambda d: revision_of(d).update(id="v" + chr(0xE9)), "id"),
    "id sha": (lambda d: revision_of(d).update(id=SHA_A), "hex digest"),
    "id sha upper": (lambda d: revision_of(d).update(id=SHA_A.upper()), "hex digest"),
    "id digest": (lambda d: revision_of(d).update(id=DIGEST), "hex digest"),
    "id duplicate": (lambda d: d["revisions"].append(second_revision(id="v1")), "Duplicate"),
    "source missing": (lambda d: revision_of(d).pop("source"), "source.sha"),
    "source not object": (lambda d: revision_of(d).update(source=SHA_A), "source.sha"),
    "sha missing": (lambda d: revision_of(d)["source"].pop("sha"), "source.sha"),
    "sha upper": (lambda d: revision_of(d)["source"].update(sha=SHA_A.upper()), "source.sha"),
    "sha short": (lambda d: revision_of(d)["source"].update(sha=SHA_A[:39]), "source.sha"),
    "sha long": (lambda d: revision_of(d)["source"].update(sha=SHA_A + "a"), "source.sha"),
    "sha prefix": (lambda d: revision_of(d)["source"].update(sha=SHA_A[:7]), "source.sha"),
    "sha number": (lambda d: revision_of(d)["source"].update(sha=5), "source.sha"),
    "sha not hex": (lambda d: revision_of(d)["source"].update(sha="g" * 40), "source.sha"),
    "sha duplicate": (
        lambda d: d["revisions"].append(second_revision(source={"sha": SHA_A})),
        "Duplicate",
    ),
    "api missing": (lambda d: revision_of(d).pop("adapter_api"), "adapter_api"),
    "api zero": (lambda d: revision_of(d).update(adapter_api=0), "adapter_api"),
    "api negative": (lambda d: revision_of(d).update(adapter_api=-1), "adapter_api"),
    "api bool": (lambda d: revision_of(d).update(adapter_api=True), "adapter_api"),
    "api string": (lambda d: revision_of(d).update(adapter_api="1"), "adapter_api"),
    "api float": (lambda d: revision_of(d).update(adapter_api=1.0), "adapter_api"),
    "models not list": (lambda d: revision_of(d).update(models={"id": "m"}), "models"),
    "model not object": (lambda d: revision_of(d).update(models=["m"]), "needs a string id"),
    "model no id": (lambda d: revision_of(d).update(models=[{}]), "needs a string id"),
    "model id number": (lambda d: revision_of(d).update(models=[{"id": 1}]), "needs a string id"),
    "model id empty": (lambda d: revision_of(d).update(models=[{"id": ""}]), "needs a string id"),
    "model duplicate": (
        lambda d: revision_of(d).update(models=[{"id": "m"}, {"id": "m"}]),
        "Duplicate id",
    ),
    "artifacts not list": (lambda d: revision_of(d).update(artifacts={}), "artifacts"),
    "artifact no id": (lambda d: revision_of(d).update(artifacts=[{}]), "needs a string id"),
    "artifact duplicate": (
        lambda d: revision_of(d).update(artifacts=[{"id": "a"}, {"id": "a"}]),
        "Duplicate id",
    ),
    "artifact sha short": (
        lambda d: revision_of(d).update(artifacts=[{"id": "a", "sha256": "1" * 63}]),
        "sha256",
    ),
    "artifact sha upper": (
        lambda d: revision_of(d).update(artifacts=[{"id": "a", "sha256": "A" * 64}]),
        "sha256",
    ),
    "artifact sha number": (
        lambda d: revision_of(d).update(artifacts=[{"id": "a", "sha256": 7}]),
        "sha256",
    ),
    "license type": (lambda d: revision_of(d).update(code_license=3), "code_license"),
    "python type": (lambda d: revision_of(d).update(python=3.12), "python"),
    "weights type": (lambda d: revision_of(d).update(bundled_source_weights={}), "bundled"),
    "policy type": (lambda d: revision_of(d).update(asset_policy=[]), "asset_policy"),
    "transitive type": (lambda d: revision_of(d).update(transitive_sources={}), "transitive"),
    "overrides type": (lambda d: revision_of(d).update(metadata_overrides=[]), "metadata"),
    "exceptions type": (lambda d: revision_of(d).update(source_snapshot_exceptions=[]), "snapshot"),
    "guarded not object": (lambda d: revision_of(d).update(guarded_files=[]), "guarded_files"),
    "guarded no files": (
        lambda d: revision_of(d).update(guarded_files={"root": "."}),
        "exactly root and files",
    ),
    "guarded extra key": (
        lambda d: revision_of(d)["guarded_files"].update(extra=1),
        "exactly root and files",
    ),
    "guarded empty": (
        lambda d: revision_of(d)["guarded_files"].update(files={}),
        "non-empty object",
    ),
    "guarded files list": (
        lambda d: revision_of(d)["guarded_files"].update(files=[]),
        "non-empty object",
    ),
    "guarded root absolute": (
        lambda d: revision_of(d)["guarded_files"].update(root="/abs"),
        "relative",
    ),
    "guarded root parent": (
        lambda d: revision_of(d)["guarded_files"].update(root=".."),
        "relative",
    ),
    "guarded root dotdot": (
        lambda d: revision_of(d)["guarded_files"].update(root="a/../b"),
        "relative",
    ),
    "guarded root empty": (lambda d: revision_of(d)["guarded_files"].update(root=""), "root"),
    "guarded root unnormalized": (
        lambda d: revision_of(d)["guarded_files"].update(root="a//b"),
        "normalized",
    ),
    "guarded root dot slash": (
        lambda d: revision_of(d)["guarded_files"].update(root="./a"),
        "normalized",
    ),
    "guarded root backslash": (
        lambda d: revision_of(d)["guarded_files"].update(root="a\\b"),
        "separators",
    ),
    "guarded root number": (lambda d: revision_of(d)["guarded_files"].update(root=3), "root"),
    "guarded file absolute": (
        lambda d: revision_of(d)["guarded_files"].update(files={"/x.py": DIGEST}),
        "relative",
    ),
    "guarded file parent": (
        lambda d: revision_of(d)["guarded_files"].update(files={"..": DIGEST}),
        "relative",
    ),
    "guarded file dotdot": (
        lambda d: revision_of(d)["guarded_files"].update(files={"a/../b.py": DIGEST}),
        "relative",
    ),
    "guarded file dot slash": (
        lambda d: revision_of(d)["guarded_files"].update(files={"./a.py": DIGEST}),
        "normalized",
    ),
    "guarded file double slash": (
        lambda d: revision_of(d)["guarded_files"].update(files={"a//b.py": DIGEST}),
        "normalized",
    ),
    "guarded file trailing slash": (
        lambda d: revision_of(d)["guarded_files"].update(files={"a/": DIGEST}),
        "normalized",
    ),
    "guarded file backslash": (
        lambda d: revision_of(d)["guarded_files"].update(files={"a\\b.py": DIGEST}),
        "separators",
    ),
    "guarded file dot": (
        lambda d: revision_of(d)["guarded_files"].update(files={".": DIGEST}),
        "name a file",
    ),
    "guarded file empty": (
        lambda d: revision_of(d)["guarded_files"].update(files={"": DIGEST}),
        "non-empty",
    ),
    "guarded sha short": (
        lambda d: revision_of(d)["guarded_files"].update(files={"a.py": "1" * 63}),
        "sha256",
    ),
    "guarded sha upper": (
        lambda d: revision_of(d)["guarded_files"].update(files={"a.py": "A" * 64}),
        "sha256",
    ),
    "guarded sha number": (
        lambda d: revision_of(d)["guarded_files"].update(files={"a.py": 1}),
        "sha256",
    ),
    "environments not object": (
        lambda d: revision_of(d).update(environments=["a"]),
        "environments",
    ),
    "environment absolute": (
        lambda d: revision_of(d).update(environments={"a": "/abs"}),
        "relative",
    ),
    "environment parent": (
        lambda d: revision_of(d).update(environments={"a": "../x"}),
        "relative",
    ),
    "environment dotdot": (
        lambda d: revision_of(d).update(environments={"a": "x/../y"}),
        "relative",
    ),
    "environment number": (lambda d: revision_of(d).update(environments={"a": 3}), "environment"),
    "environment name space": (
        lambda d: revision_of(d).update(environments={"a b": "x"}),
        "not a valid label",
    ),
    "environment name empty": (
        lambda d: revision_of(d).update(environments={"": "x"}),
        "not a valid label",
    ),
}


@pytest.mark.parametrize("change,message", REJECTED.values(), ids=REJECTED)
def test_validator_rejects(change, message):
    with pytest.raises(ValueError, match=message):
        parse_lock(edited(change), "toy")


def test_validator_rejects_a_non_object_document():
    for text in ("[]", "2", "null", '"x"'):
        with pytest.raises(ValueError):
            parse_lock(text, "toy")


def test_validator_rejects_duplicate_json_keys():
    text = json.dumps(GOOD)
    assert '"id": "v1"' in text
    nested = text.replace('"id": "v1"', '"id": "v1", "id": "v1"')
    with pytest.raises(ValueError, match="Duplicate JSON key 'id'"):
        parse_lock(nested, "toy")
    top = text.replace('"schema_version": 2', '"schema_version": 2, "schema_version": 2')
    with pytest.raises(ValueError, match="Duplicate JSON key 'schema_version'"):
        parse_lock(top, "toy")
    inner = text.replace('"id": "m1"', '"id": "m1", "id": "m9"')
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        parse_lock(inner, "toy")


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity", "1e999", "-1e999"])
def test_validator_rejects_non_finite_numbers(literal):
    document = copy.deepcopy(GOOD)
    revision_of(document)["asset_policy"] = {"cutoff": 0}
    text = json.dumps(document)
    assert parse_lock(text, "toy").revisions[0].raw["asset_policy"] == {"cutoff": 0}
    with pytest.raises(ValueError, match="Non-finite"):
        parse_lock(text.replace('"cutoff": 0', f'"cutoff": {literal}'), "toy")


def test_validator_rejects_malformed_json():
    with pytest.raises(ValueError):
        parse_lock('{"schema_version": 2,', "toy")


def test_load_lock_reads_files_and_names_the_path(tmp_path):
    path = tmp_path / "toy" / "lock.json"
    path.parent.mkdir()
    path.write_text(json.dumps(GOOD))
    loaded = load_lock(path)
    assert loaded.tool == "toy" and loaded.sole().sha == SHA_A
    assert load_lock(str(path), tool="label").tool == "label"
    with pytest.raises(ValueError, match="Cannot read lock"):
        load_lock(tmp_path / "missing.json")
    path.write_text(edited(lambda d: d.update(schema_version=1)))
    with pytest.raises(ValueError, match=r"Invalid lock .*lock\.json"):
        load_lock(path)


def test_select_is_exact_and_lists_registered_revisions():
    parsed = two_revisions()
    assert parsed.select(SHA_A).id == "v1"
    assert parsed.select(SHA_B).id == "v2"
    for bad in (SHA_A[:7], SHA_A.upper(), "c" * 40, "", None, 5, SHA_A + "\n"):
        with pytest.raises(UnregisteredRevision) as caught:
            parsed.select(bad)
        message = str(caught.value)
        assert "toy" in message and f"v1={SHA_A}" in message and f"v2={SHA_B}" in message
        assert repr(bad) in message  # the observed value is named
        assert isinstance(caught.value, ValueError)


def test_by_id_is_a_secondary_label_lookup():
    parsed = two_revisions()
    assert parsed.by_id("v2").sha == SHA_B
    assert parsed.by_id("v1") is parsed.select(SHA_A)
    for bad in (SHA_A, "V1", "", None):
        with pytest.raises(UnregisteredRevision, match=f"v1={SHA_A}") as caught:
            parsed.by_id(bad)
        assert "toy" in str(caught.value) and repr(bad) in str(caught.value)


def test_sole_and_resolve():
    single = parse_lock(json.dumps(GOOD), "toy")
    assert single.sole() is single.revisions[0]
    assert single.resolve() is single.revisions[0]
    assert single.resolve(SHA_A) is single.revisions[0]
    with pytest.raises(UnregisteredRevision):
        single.resolve(SHA_B)
    with pytest.raises(UnregisteredRevision):
        single.resolve("")
    several = two_revisions()
    with pytest.raises(ValueError, match="declare runtime.source_sha") as caught:
        several.sole()
    assert not isinstance(caught.value, UnregisteredRevision)
    assert "toy" in str(caught.value) and "2 registered revisions" in str(caught.value)
    assert f"v1={SHA_A}" in str(caught.value) and f"v2={SHA_B}" in str(caught.value)
    with pytest.raises(ValueError, match="declare runtime.source_sha"):
        several.resolve()
    assert several.resolve(SHA_B).id == "v2"


def test_load_lock_names_the_path_for_undecodable_and_overnested_files(tmp_path):
    binary = tmp_path / "binary.json"
    binary.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(ValueError, match=r"Cannot read lock .*binary\.json"):
        load_lock(binary, "toy")
    deep = tmp_path / "deep.json"
    deep.write_text("[" * 100_000 + "]" * 100_000)
    with pytest.raises(ValueError, match=r"Invalid lock .*deep\.json.*too deep"):
        load_lock(deep, "toy")


def test_second_revision_keeps_its_own_fields():
    several = two_revisions()
    older, newer = several.revisions
    assert (older.adapter_api, newer.adapter_api) == (1, 2)
    assert older.model_ids == ("m1", "m2") and newer.model_ids == ("m3",)
    assert newer.guarded is None and newer.environments == {}
    assert newer.code_license is None


def test_every_tool_label_resolves_to_a_valid_lock():
    assert NO_REVISIONS == {"colabfold"}
    for tool in TOOLS:
        loaded = lock(tool)
        if tool in NO_REVISIONS:
            assert loaded is None
            continue
        assert loaded is not None, tool
        assert loaded.tool == tool
        assert lock(tool) is loaded
        assert loaded.revisions
        path = lock_path(tool)
        assert path.name == "lock.json" and path.is_file()
        assert load_lock(path, tool).raw == loaded.raw


def test_shared_adapters_share_one_lock_file():
    assert lock_path("esmfold2-fast") == lock_path("esmfold2-full")
    assert lock_path("esm3dg") == lock_path("saprotdg")
    assert lock("esmfold2-fast").raw == lock("esmfold2-full").raw
    assert lock("esm3dg").raw == lock("saprotdg").raw


def test_lock_path_follows_the_dotted_module_path():
    package = Path(revisions.__file__).resolve().parent
    for tool, module in TOOLS.items():
        expected = package.joinpath(*module.split(".")[1:], "lock.json")
        assert lock_path(tool).resolve() == expected.resolve()


def test_unknown_labels_and_typos_never_disable_the_registry():
    for label in ("colabfolf", "COLABFOLD", "", "opendde ", "nope"):
        with pytest.raises(ValueError, match="Unknown tool"):
            lock(label)
        with pytest.raises(ValueError, match="Unknown tool"):
            lock_path(label)


@pytest.fixture
def fresh_cache():
    revisions._lock.cache_clear()
    yield
    revisions._lock.cache_clear()


def test_a_broken_packaged_lock_fails_closed(monkeypatch, tmp_path, fresh_cache):
    broken = tmp_path / "lock.json"
    monkeypatch.setattr(revisions, "lock_path", lambda tool: broken)
    with pytest.raises(ValueError, match="Cannot read lock"):
        lock("opendde")
    broken.write_text(edited(lambda d: d.update(schema_version=1)))
    with pytest.raises(ValueError, match="schema_version"):
        lock("opendde")
    broken.write_text(json.dumps(GOOD))
    assert lock("opendde").sole().sha == SHA_A
    assert lock("colabfold") is None


def test_stdlib_only_registry_resolves_in_an_isolated_interpreter():
    """Selecting a revision needs neither numpy, gemmi, rdkit nor yaml, and no adapter package."""
    root = Path(revisions.__file__).resolve().parents[1]
    sha = "9d0d9c975178074c1ce722d2d6eefac8b7057062"
    child = """
import json, sys
for name in ("numpy", "gemmi", "rdkit", "yaml", "Bio", "scipy", "torch"):
    sys.modules[name] = None
sys.path.insert(0, sys.argv[1])
import protrelay.revisions as registry
opendde = registry.lock("opendde")
revision = opendde.select(sys.argv[2])
bioemu2 = registry.lock("bioemu2").sole()
boltzgen = registry.lock("boltzgen").sole()
print(json.dumps({
    "origin": registry.__file__,
    "opendde": [revision.id, revision.sha, list(revision.model_ids)],
    "bioemu2": bioemu2.sha,
    "guarded": boltzgen.guarded[0],
    "colabfold": registry.lock("colabfold"),
    "loaded": sorted(name for name in sys.modules if name.startswith("protrelay")),
}))
"""
    done = subprocess.run(
        [sys.executable, "-I", "-c", child, str(root), sha],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    record = json.loads(done.stdout)
    assert Path(record["origin"]).resolve() == Path(revisions.__file__).resolve()
    assert record["opendde"] == ["v1.2.0", sha, ["opendde_v1"]]
    assert record["bioemu2"] == "8d4a2b7238716a94543ceaf411dfe32f99c1ae7c"
    assert record["guarded"] == "src/boltzgen"
    assert record["colabfold"] is None
    assert set(record["loaded"]) <= {"protrelay", "protrelay.revisions", "protrelay.tools"}


# Every registered revision, by (tool label, source sha): its id and the sha256 of its
# canonical entry, json.dumps(entry, sort_keys=True, separators=(",", ":")). The table is
# append-only and complete: registering a revision adds one row per tool label that reads the
# lock, and no row is ever changed or removed.
FROZEN_REVISIONS = {
    ("rfd4", "834392d06fd78883edb2b4ef358abdbbc39f3dd6"): (
        "v0.0.3-22-g834392d",
        "dd6f3822f075f1d48b847c892409a27f91902b1a877f30f258f422fa4f205bd3",
    ),
    ("bindcraft2", "8c1a858fdc1bfc94c60846ff11a0d01c9aa44136"): (
        "v1.0.4-4-g8c1a858",
        "eb91882c89f8a512cf95516539a4e8b49e86a5676e928675c15737a6f38fbd3e",
    ),
    ("boltzgen", "bbf7e8ff0011620d8d3529f3b931af2d7d7fc8ce"): (
        "v0.3.2-150-gbbf7e8f",
        "96ad2061a91e599addfe7a0f3ca602a89328ceb4edfe604ff5127c641c13d334",
    ),
    ("pxdesign", "f788441313c84c3074fe9596ac2433f96b15c763"): (
        "gf788441",
        "44997b27a51e2475900190e66f935eec128474e39f64f1f9d9c80f5b6f4fdbb9",
    ),
    ("ligandmpnn", "26ec57ac976ade5379920dbd43c7f97a91cf82de"): (
        "g26ec57a",
        "ef872a6c3d799adb6b91596236891a1ff29e41e81b39bf11562af6aba5ebd84a",
    ),
    ("esmfold2-fast", "8f0834cbc350aeaf507f755475873f7c61fa44a1"): (
        "v3.4.2",
        "cf0cb0cc6b12841692b93ea3924a47a6b74bf20597d3f9977e9609a09c1b2d5e",
    ),
    ("esmfold2-full", "8f0834cbc350aeaf507f755475873f7c61fa44a1"): (
        "v3.4.2",
        "cf0cb0cc6b12841692b93ea3924a47a6b74bf20597d3f9977e9609a09c1b2d5e",
    ),
    ("boltz", "b1ebfc46ecf57f5414e0d1a6f9027bbb122c53bc"): (
        "v2.2.1-6-gb1ebfc4",
        "4dcfcd1472d6347e4f3c91f59a820ae4adf7bd1b34e4a50f6e671c5f294f44d5",
    ),
    ("protenix", "85767b811c40ed46e73a9b39519cf6bfca8701ba"): (
        "v2.0.0-14-g85767b8",
        "a0fa005f69fe051cce2faef89007066bca7562a26aa68129161cf885906dfa61",
    ),
    ("opendde", "9d0d9c975178074c1ce722d2d6eefac8b7057062"): (
        "v1.2.0",
        "31cd83000cad911407b41ad18abb7d531dad30377be738aae0d3c8e219afd30a",
    ),
    ("bioemu2", "8d4a2b7238716a94543ceaf411dfe32f99c1ae7c"): (
        "v0.1.0rc0-14-g8d4a2b7",
        "bfcd7163f2fb654afb7db070ce732835cb7166d788bc87450e7e7e130b156576",
    ),
    ("esm3dg", "c55db530f67dcaefb083954750af66212e4da76b"): (
        "gc55db53",
        "2ed4e9429ce8d71f9fffe5ebee69cca439260e988a4c372f502e8e21d161a580",
    ),
    ("saprotdg", "c55db530f67dcaefb083954750af66212e4da76b"): (
        "gc55db53",
        "2ed4e9429ce8d71f9fffe5ebee69cca439260e988a4c372f502e8e21d161a580",
    ),
}

# The first registered revision of each tool label. The tables below freeze its values.
HISTORY = {
    "rfd4": ("v0.0.3-22-g834392d", "834392d06fd78883edb2b4ef358abdbbc39f3dd6"),
    "bindcraft2": ("v1.0.4-4-g8c1a858", "8c1a858fdc1bfc94c60846ff11a0d01c9aa44136"),
    "boltzgen": ("v0.3.2-150-gbbf7e8f", "bbf7e8ff0011620d8d3529f3b931af2d7d7fc8ce"),
    "pxdesign": ("gf788441", "f788441313c84c3074fe9596ac2433f96b15c763"),
    "ligandmpnn": ("g26ec57a", "26ec57ac976ade5379920dbd43c7f97a91cf82de"),
    "esmfold2-fast": ("v3.4.2", "8f0834cbc350aeaf507f755475873f7c61fa44a1"),
    "esmfold2-full": ("v3.4.2", "8f0834cbc350aeaf507f755475873f7c61fa44a1"),
    "boltz": ("v2.2.1-6-gb1ebfc4", "b1ebfc46ecf57f5414e0d1a6f9027bbb122c53bc"),
    "protenix": ("v2.0.0-14-g85767b8", "85767b811c40ed46e73a9b39519cf6bfca8701ba"),
    "opendde": ("v1.2.0", "9d0d9c975178074c1ce722d2d6eefac8b7057062"),
    "bioemu2": ("v0.1.0rc0-14-g8d4a2b7", "8d4a2b7238716a94543ceaf411dfe32f99c1ae7c"),
    "esm3dg": ("gc55db53", "c55db530f67dcaefb083954750af66212e4da76b"),
    "saprotdg": ("gc55db53", "c55db530f67dcaefb083954750af66212e4da76b"),
}
CHECKPOINTS = {
    ("opendde", "opendde.pt"): "7b826620390afad877ee2babc6a4d0df81b94d3a0be030959853d6a7da0807cc",
    ("bioemu2", "checkpoint.ckpt"): (
        "3b4ba9236b7b458f47b40b694847b6bb4110c744becd6d2c53de7b1d04c07a81"
    ),
    ("bioemu2", "config.yaml"): "90326e3b77e524420f5aad68a777355ecbbbe07bc006ddf88f7ee921b0f772e3",
}
BOLTZGEN_GUARDED = {
    "model/modules/utils.py": "4e495117a75f93a2d79b43e53a0192ae5d85946341201bd02fd2216e5d326bfc",
    "model/models/boltz.py": "349dd853fcf06d5816a44ec1b9f86c8f96f471d33a050d4ece1908dd7e2c0109",
    "data/parse/schema.py": "5cc43df8eed3f6717f79581305d3c6f2c01cc63aededd346c351e808df2c0e0e",
    "data/tokenize/tokenizer.py": (
        "1de1517cb927e7f4b10c4199dd25f90b948d0a136db0c16b01f9b000d16fa9b6"
    ),
    "model/modules/masker.py": "d5d151cc49ec99820a170860825fb3a86fa22062f1120aa575e43a12fad0fb58",
    "model/modules/trunk.py": "873f8e7515041f31c1700dcee67e19255908706ddb465f7abf54a7dedb0f0257",
    "model/modules/encoders.py": "8a3cd3fab8480226b7666d3c0c5f53b42c0c8650f5bd47d94da1be7f958a0e7d",
    "data/parse/mmcif.py": "20c5e19a70915cdd30fdca3a7537777ac5d55762de39f28fec9c02c6d86678bc",
    "data/data.py": "214d7346745e4f0f652ce982dd2b70635272cb2380a3eb068a88de778b631951",
    "data/write/mmcif.py": "135d1b1d046cda4488b1cc60a96a548d82477058553c424902a5ee1bdd7f88c3",
    "model/modules/diffusion.py": (
        "dc9b4a686cfc82578228956970b18dfcbcc272e0a33b4c6006c169c5395cfb3c"
    ),
    "data/feature/featurizer.py": (
        "c5064e7a8419b7bbf6907bc00ee7026d3f864f42f9c954990c3469b4b373258b"
    ),
    "task/predict/data_from_yaml.py": (
        "4dd518849cf70569d0c2005d6e34623ce547f7768981a180bf2b88c1f483f789"
    ),
    "task/predict/writer.py": "0723f59d6ef1fe1a288c03193023a9b36ae8b2eabcc733f881b5889e007ccf77",
    "model/loss/diffusion.py": "91a175d7506ab7e435271a9061b3e54e624aa29388265a5ee068495f575409de",
}
LIGANDMPNN_DRIVER = "10c588aeb8eb7280289b317bbbc78caab98760c15cf19a4c09517dd8eeeb1bd1"
ENVIRONMENTS = {"local-blackwell": "locks/local-blackwell", "sherlock-h100": "locks/sherlock-h100"}

# sha256 of json.dumps(old, sort_keys=True, separators=(",", ":")) for the schema 1 file at
# `git show 75cc0f72:src/protrelay/tools/<family>/<tool>/lock.json`. The schema 2 file minus its
# schema_version and the per-revision id, adapter_api, guarded_files and environments keys,
# with tool-level keys merged back into revisions[0], must reproduce exactly that document.
SCHEMA1_DIGESTS = {
    "rfd4": "eb2cbbcb15195ee76b6cc0dcc0ae7c8f4e1430d010ea96d28e38fceb41fd4ff2",
    "bindcraft2": "2922be908260d92cfc0705df71add4212b712ea1452e4723c5ab9fbf79534951",
    "boltzgen": "61a91c74cd2dc6413e86e415763597612682a1285deb5899401ecf1022437d99",
    "pxdesign": "180c06aa3558d303c86a6f68e448423304097b59919d537c097f021406c81fad",
    "ligandmpnn": "1f75064b41a7cd2a3bc61465c9c4ee5dbd3caba85730d420234a4638195989db",
    "esmfold2-fast": "6fd00f81563c508f9c32ab26bbe9a1b9c7bcb6ac1098494d7b1522292942c2b0",
    "boltz": "1c6ac6e10b7554247ce4c9075f067395fed691144bbde5f3b2e095d83c759e8e",
    "protenix": "9d6a460c1d4dbfd9edd8d4b5b467d5a006cd45b2224b6fb2efe5d54abb2d3d78",
    "opendde": "17152a3687e8d2970fbd83cb1790bb2d2ad95843c524baa4d13a12136a14bdf4",
    "bioemu2": "4428a2f503666f2294aff7d27e74dd95e66ee2eef1df707bcac67732dde98914",
    "esm3dg": "966a67170334f23486544063e5c54746a4dce8e3417c6951279da8677a3d6626",
}
COLABFOLD_LOCK_SHA256 = "2346400328fcea5bcae4fc61be9aa17c6bcbf6eabd2e557584056dad325db4b4"
ADDED_KEYS = {"id", "adapter_api", "guarded_files", "environments"}
FROZEN_LOCK_FILES = {
    ("bindcraft2", "local-blackwell", "resolution.json"): (
        "5cb51f1d213459bba4deec07807a90110d669dd919f5a595c77cf0d01a5566dd"
    ),
    ("bindcraft2", "local-blackwell", "requirements.txt"): (
        "358c1758e5da2422938f11a5bce293498fb6d6089b110d844c0a690f19dfa5be"
    ),
    ("bindcraft2", "local-blackwell", "conda-explicit.txt"): (
        "ac5427d5d5f3f672f965b5c94809950436dfb8ed8bc1e81b9d0139a9060bca35"
    ),
    ("bindcraft2", "sherlock-h100", "resolution.json"): (
        "107305b6bb120fbe2d041f05db23a45bb25f14672f25c0d35ab8994a2eaaece0"
    ),
    ("bindcraft2", "sherlock-h100", "requirements.txt"): (
        "75defccbffa886ece51e61a1f5d075b1697302c9ec37962e1beac969f499b72f"
    ),
    ("bindcraft2", "sherlock-h100", "conda-explicit.txt"): (
        "ac5427d5d5f3f672f965b5c94809950436dfb8ed8bc1e81b9d0139a9060bca35"
    ),
    ("rfd4", "local-blackwell", "resolution.json"): (
        "2e7a691372e5a952342476fe5ad73a2e2204f20d36b23b58bc6bb8effed2aba9"
    ),
    ("rfd4", "local-blackwell", "requirements.txt"): (
        "123c0cd2b386c8373db7b52b9f82a81dace7033aebb603fc1fe798d9e38be354"
    ),
    ("rfd4", "local-blackwell", "conda-explicit.txt"): (
        "ac5427d5d5f3f672f965b5c94809950436dfb8ed8bc1e81b9d0139a9060bca35"
    ),
    ("rfd4", "sherlock-h100", "resolution.json"): (
        "dc1aab8d7c5b50cf8ceadee809572efff90bee99e5bba123ecdfa2f4fbeddabe"
    ),
    ("rfd4", "sherlock-h100", "requirements.txt"): (
        "4aa4f815fe78e61bcbbe43f2c9437eb22d8d74c97ec791995299439bbb698fd0"
    ),
    ("rfd4", "sherlock-h100", "conda-explicit.txt"): (
        "ac5427d5d5f3f672f965b5c94809950436dfb8ed8bc1e81b9d0139a9060bca35"
    ),
}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_digest(value) -> str:
    return digest(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def registered_revisions():
    return {
        (tool, revision.sha): (revision.id, canonical_digest(revision.raw))
        for tool in TOOLS
        if (registry := lock(tool)) is not None
        for revision in registry.revisions
    }


def test_every_registered_revision_is_frozen():
    """A new revision fails here until its row is appended; an edited one fails for good."""
    registered = registered_revisions()
    changed = {key for key in FROZEN_REVISIONS.keys() & registered.keys()
               if FROZEN_REVISIONS[key] != registered[key]}
    assert changed == set()
    assert FROZEN_REVISIONS.keys() - registered.keys() == set(), "a revision was removed"
    assert registered.keys() - FROZEN_REVISIONS.keys() == set(), "append a FROZEN_REVISIONS row"


@pytest.mark.parametrize("tool", HISTORY)
def test_registered_history_is_append_only(tool):
    identifier, sha = HISTORY[tool]
    registered = lock(tool)
    assert registered.revisions[0].sha == sha
    assert registered.select(sha).id == identifier
    assert registered.by_id(identifier).sha == sha
    assert registered.select(sha).adapter_api == 1


def test_registered_checkpoint_digests_are_frozen():
    for (tool, artifact), expected in CHECKPOINTS.items():
        revision = lock(tool).select(HISTORY[tool][1])
        assert revision.artifact(artifact)["sha256"] == expected


def test_guarded_digests_are_frozen():
    root, files = lock("boltzgen").select(HISTORY["boltzgen"][1]).guarded
    assert root == "src/boltzgen"
    assert files == BOLTZGEN_GUARDED
    assert list(files) == list(BOLTZGEN_GUARDED)
    assert lock("ligandmpnn").select(HISTORY["ligandmpnn"][1]).guarded == (
        ".",
        {"run.py": LIGANDMPNN_DRIVER},
    )
    for tool, (_, sha) in HISTORY.items():
        if tool not in {"boltzgen", "ligandmpnn"}:
            assert lock(tool).select(sha).guarded is None


@pytest.mark.parametrize("tool", SCHEMA1_DIGESTS)
def test_migration_preserved_every_schema_1_value(tool):
    registered = lock(tool)
    assert len(registered.revisions) >= 1
    revision = registered.select(HISTORY[tool][1])
    assert registered.revisions[0] is revision
    old = {
        key: value
        for key, value in registered.raw.items()
        if key not in {"schema_version", "revisions"}
    }
    old.update({key: value for key, value in revision.raw.items() if key not in ADDED_KEYS})
    canonical = json.dumps(old, sort_keys=True, separators=(",", ":")).encode()
    assert digest(canonical) == SCHEMA1_DIGESTS[tool]


def test_migration_additions_are_exactly_the_registry_keys():
    for tool in SCHEMA1_DIGESTS:
        raw = lock(tool).raw
        assert raw["schema_version"] == 2 and "revisions" in raw
        revision = raw["revisions"][0]
        assert list(revision)[:2] == ["id", "adapter_api"]
        extra = set(revision) & (ADDED_KEYS - {"id", "adapter_api"})
        expected = {"guarded_files"} if tool in {"boltzgen", "ligandmpnn"} else set()
        expected |= {"environments"} if tool in {"bindcraft2", "rfd4"} else set()
        assert extra == expected, tool
        assert len(raw["revisions"]) >= 1


def test_colabfold_lock_is_unchanged_and_not_a_registry_entry():
    data = lock_path("colabfold").read_bytes()
    assert digest(data) == COLABFOLD_LOCK_SHA256
    assert "revisions" not in json.loads(data)
    assert lock("colabfold") is None


def test_shipped_locks_use_canonical_ascii_json():
    for tool in TOOLS:
        if tool in NO_REVISIONS:
            continue
        data = lock_path(tool).read_bytes()
        data.decode("ascii")
        document = json.loads(data)
        assert data.decode("ascii") == json.dumps(document, indent=2) + "\n", tool


def test_environment_directories_exist_and_match_their_revision():
    seen = set()
    for tool in TOOLS:
        registered = lock(tool)
        if registered is None or lock_path(tool) in seen:
            continue
        seen.add(lock_path(tool))
        for revision in registered.revisions:
            for name, relative in revision.environments.items():
                directory = lock_path(tool).parent / relative
                assert directory.is_dir(), (tool, name)
                for member in ("resolution.json", "requirements.txt", "conda-explicit.txt"):
                    assert (directory / member).is_file(), (tool, name, member)
                resolution = json.loads((directory / "resolution.json").read_text())
                assert resolution["source_sha"] == revision.sha, (tool, name)
    for tool in ("bindcraft2", "rfd4"):
        assert lock(tool).select(HISTORY[tool][1]).environments == ENVIRONMENTS


def test_frozen_environment_bytes_are_unchanged():
    for (tool, environment, member), expected in FROZEN_LOCK_FILES.items():
        revision = lock(tool).select(HISTORY[tool][1])
        directory = lock_path(tool).parent / revision.environments[environment]
        assert digest((directory / member).read_bytes()) == expected


# -- no revision-bound literal remains in Python -----------------------------------------------

REMOVED_CONSTANTS = frozenset({"SOURCE_SHA", "CHECKPOINT_SHA", "VENDOR_HASHES", "DRIVER_SHA256"})
HEX_LITERAL = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")


def package_modules():
    root = Path(revisions.__file__).parent
    return [
        (path, ast.parse(path.read_text(encoding="utf-8"))) for path in sorted(root.rglob("*.py"))
    ]


def test_no_python_module_carries_a_source_or_asset_digest_literal():
    """Every 40- or 64-hex string belongs in a lock.json revision, never in code."""
    found = [
        (path.name, node.lineno, node.value[:12])
        for path, tree in package_modules()
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and HEX_LITERAL.fullmatch(node.value)
    ]
    assert found == []


def test_no_python_module_assigns_a_removed_revision_constant():
    """Only lazy read-only module __getattr__ shims may still answer to the old names."""
    assigned = []
    for path, tree in package_modules():
        for node in ast.walk(tree):
            targets = (
                node.targets
                if isinstance(node, ast.Assign)
                else [node.target]
                if isinstance(node, (ast.AnnAssign, ast.AugAssign))
                else []
            )
            assigned += [
                (path.name, node.lineno, target.id)
                for target in targets
                if isinstance(target, ast.Name) and target.id in REMOVED_CONSTANTS
            ]
    assert assigned == []


def test_compat_shims_answer_from_the_lock_and_stay_read_only():
    from protrelay.tools.ensemble.bioemu2 import _bioemu2_driver as bioemu2
    from protrelay.tools.fold.opendde import _opendde_driver as opendde

    assert bioemu2.SOURCE_SHA == lock("bioemu2").sole().sha
    assert opendde.SOURCE_SHA == lock("opendde").sole().sha
    assert opendde.CHECKPOINT_SHA == lock("opendde").sole().artifact("opendde.pt")["sha256"]
    for module, name in ((bioemu2, "NOT_A_CONSTANT"), (opendde, "CHECKPOINT_SHA_V2")):
        with pytest.raises(AttributeError):
            getattr(module, name)
    assert "SOURCE_SHA" not in vars(opendde) and "CHECKPOINT_SHA" not in vars(opendde)
    assert "SOURCE_SHA" not in vars(bioemu2)

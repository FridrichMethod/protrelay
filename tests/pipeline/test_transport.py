import gzip
import json
import shutil
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import pytest

from protrelay.contracts import Artifact, ToolResult
from protrelay.execution.checkpoints import checkpoint_return
from protrelay.pipeline import (
    read_checkpoint,
    read_staged_parents,
    select_artifact,
    stage_parents,
    view_result,
)
from protrelay.tools.stability import absolute_stability as stability

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "handoff"
CIF = (FIXTURES / "ligand_mg.cif").read_bytes()
PDB = (FIXTURES / "design_clean.pdb").read_bytes()


def checkpoint(tmp_path, result, name="ck"):
    destination = tmp_path / name
    envelope = {
        "schema_version": 2,
        "kind": "worker_result",
        "shard_id": "s",
        "attempt": "a",
        "task_id": "t",
        "protocol_id": "p",
        "results": [asdict(result)],
    }
    roles = [a.role for a in result.artifacts]
    checkpoint_return(envelope, {"directory": str(destination), "roles": roles})
    return destination


def make(tmp_path, tool, files):
    """A result with one artifact per file name; the role is the name before its first dot."""
    arts = []
    for name, data in files.items():
        path = tmp_path / "src" / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(data)
        arts.append(Artifact.from_path(name.partition(".")[0], path))
    return ToolResult("m", tool, "complete", tuple(arts))


def stability_spec(path, tmp_path):
    return {
        "structure": str(path),
        "variant": "esm3dg",
        "weights": str(tmp_path),
        "cache": str(tmp_path),
        "chain": "A",
    }


def test_a_checkpoint_reads_back_its_suffixed_objects(tmp_path):
    result = make(tmp_path, "site-tool", {"model.pdb": PDB, "report.json": b'{"x": 1}\n'})
    ck = checkpoint(tmp_path, result)
    provenance, (stored,) = read_checkpoint(ck)
    assert provenance["shard_id"] == "s"
    assert [(a.role, a.sha256) for a in stored.artifacts] == [
        (a.role, a.sha256) for a in result.artifacts
    ]
    assert [Path(a.path) for a in stored.artifacts] == [
        ck / "objects" / (result.artifacts[0].sha256 + ".pdb"),
        ck / "objects" / (result.artifacts[1].sha256 + ".json"),
    ]
    spec = stability_spec(stored.artifacts[0].path, tmp_path)
    assert stability.prepare(spec, tmp_path / "w").settings["structure_sha256"] == (
        result.artifacts[0].sha256
    )


def test_a_changed_or_foreign_checkpoint_file_is_refused(tmp_path):
    result = make(tmp_path, "site-tool", {"model.pdb": PDB})
    ck = checkpoint(tmp_path, result)
    (obj,) = [p for p in (ck / "objects").iterdir()]
    document = json.loads((ck / "return.json").read_text())
    # A path that is not the stored object of the bundle is outside the verified payload.
    for path in (result.artifacts[0].path, "objects/" + result.artifacts[0].sha256 + ".cif"):
        outside = json.loads(json.dumps(document))
        outside["results"][0]["artifacts"][0]["path"] = path
        foreign = tmp_path / "foreign"
        shutil.rmtree(foreign, ignore_errors=True)
        shutil.copytree(ck, foreign, symlinks=True)
        (foreign / "return.json").write_text(json.dumps(outside))
        with pytest.raises(ValueError, match="return.json changed"):
            read_checkpoint(foreign)
        digest = sha256((foreign / "return.json").read_bytes()).hexdigest()
        lines = (foreign / "SHA256SUMS").read_text().splitlines()
        (foreign / "SHA256SUMS").write_text(
            "".join(
                (f"{digest}  return.json\n" if line.endswith("  return.json") else line + "\n")
                for line in lines
            )
        )
        with pytest.raises(ValueError, match="outside the verified checkpoint"):
            read_checkpoint(foreign)
    sums = (ck / "SHA256SUMS").read_text()
    (ck / "SHA256SUMS").write_text(sums.replace("return.json", "extra.json"))
    with pytest.raises(ValueError, match="missing"):
        read_checkpoint(ck)
    (ck / "SHA256SUMS").write_text(sums)
    obj.chmod(0o644)
    obj.write_bytes(PDB + b"REMARK\n")
    with pytest.raises(ValueError, match="changed"):
        read_checkpoint(ck)


def test_checkpoint_and_stage_keep_fasta_and_json_roles_and_digests(tmp_path):
    result = make(tmp_path, "colabfold", {"a3m_A.a3m": b">query\nACD\n", "scores.json": b"{}"})
    ck = checkpoint(tmp_path, result)
    _, (stored,) = read_checkpoint(ck)
    suffixes = {"a3m_A": ".a3m", "scores": ".json"}
    for a in stored.artifacts:
        assert Path(a.path).name == a.sha256 + suffixes[a.role]
    destination = tmp_path / "staged"
    staged = stage_parents({a.role: a for a in stored.artifacts}, destination)
    assert read_staged_parents(destination) == staged
    assert {k: Path(a.path).name for k, a in staged.items()} == {
        a.role: Path(a.path).name for a in stored.artifacts
    }
    assert all(Path(a.path).parent == destination for a in staged.values())


def test_compressed_structures_keep_their_digest_or_are_decompressed_on_request(tmp_path):
    result = make(tmp_path, "site-tool", {"model.cif.gz": gzip.compress(CIF), "other.pdb": PDB})
    _, (stored,) = read_checkpoint(checkpoint(tmp_path, result))
    assert Path(stored.artifacts[0].path).name == result.artifacts[0].sha256 + ".cif.gz"
    with pytest.raises(ValueError, match="PDB or CIF"):
        stability.prepare(stability_spec(stored.artifacts[0].path, tmp_path), tmp_path / "a")

    converted, (record,) = view_result(stored, tmp_path / "plain", decompress=["model"])
    assert record.role == "model" and record.source_sha256 == result.artifacts[0].sha256
    assert record.sha256 == sha256(CIF).hexdigest() != record.source_sha256
    plain, other = converted.artifacts
    assert (plain.sha256, plain.path) == (record.sha256, record.path)
    assert other == stored.artifacts[1]
    assert Path(plain.path).name == record.sha256 + ".cif"
    assert Path(plain.path).read_bytes() == CIF
    invocation = stability.prepare(stability_spec(plain.path, tmp_path), tmp_path / "b")
    assert invocation.settings["structure_sha256"] == record.sha256
    # A second call reuses the copy with the right digest.
    assert view_result(stored, tmp_path / "plain", decompress=True) == (converted, (record,))


def test_two_roles_on_one_file_share_one_object(tmp_path):
    native = tmp_path / "native.cif"
    native.write_bytes(CIF)
    native_artifact = Artifact.from_path("native_structure", native)
    result = ToolResult(
        "m",
        "boltzgen",
        "complete",
        (native_artifact, Artifact("backbone", native_artifact.path, native_artifact.sha256)),
        {"sequence_is_placeholder": False},
    )
    _, (stored,) = read_checkpoint(checkpoint(tmp_path, result))
    # The checkpoint stores one object for the two roles.
    assert len(list((tmp_path / "ck" / "objects").iterdir())) == 1
    first = select_artifact(stored, role="native_structure")
    second = select_artifact(stored, role="backbone")
    assert first.path == second.path and first.path.suffix == ".cif"
    assert first.artifact.sha256 == second.artifact.sha256 == native_artifact.sha256


def shared_gzip_result(tmp_path):
    packed = tmp_path / "native.cif.gz"
    packed.write_bytes(gzip.compress(CIF))
    native = Artifact.from_path("native_structure", packed)
    result = ToolResult(
        "m",
        "boltzgen",
        "complete",
        (native, Artifact("backbone", native.path, native.sha256)),
        {"sequence_is_placeholder": False},
    )
    _, (stored,) = read_checkpoint(checkpoint(tmp_path, result))
    assert len(list((tmp_path / "ck" / "objects").iterdir())) == 1
    return stored


def test_two_roles_on_one_compressed_object_share_one_decompressed_copy(tmp_path):
    stored = shared_gzip_result(tmp_path)
    copies = tmp_path / "plain"
    converted, conversions = view_result(stored, copies, decompress=True)
    first, second = converted.artifacts
    assert (first.role, second.role) == ("native_structure", "backbone")
    assert first.path == second.path and Path(first.path).name.endswith(".cif")
    assert first.sha256 == second.sha256 == sha256(CIF).hexdigest()
    assert Path(first.path).read_bytes() == CIF
    assert len(list(copies.iterdir())) == 1
    # Each role reports its conversion from the one stored object.
    assert [c.role for c in conversions] == ["native_structure", "backbone"]
    assert {c.source_sha256 for c in conversions} == {stored.artifacts[0].sha256}
    assert {c.sha256 for c in conversions} == {sha256(CIF).hexdigest()}


def test_a_foreign_file_under_the_name_of_a_copy_is_refused(tmp_path):
    stored = shared_gzip_result(tmp_path)
    copies = tmp_path / "plain"
    view_result(stored, copies, decompress=True)
    (existing,) = copies.iterdir()
    existing.chmod(0o644)
    existing.write_bytes(CIF + b"# changed\n")
    with pytest.raises(FileExistsError):
        view_result(stored, copies, decompress=True)
    assert existing.read_bytes() == CIF + b"# changed\n"
    # A link under the name is refused even when its target holds the right bytes.
    target = tmp_path / "right.cif"
    target.write_bytes(CIF)
    existing.unlink()
    existing.symlink_to(target)
    with pytest.raises(FileExistsError):
        view_result(stored, copies, decompress=True)
    assert sorted(p.name for p in copies.iterdir()) == [existing.name]


def sums_lines(ck):
    return (ck / "SHA256SUMS").read_text().splitlines(keepends=True)


def test_sha256sums_must_list_return_json(tmp_path):
    # The writers of every release list return.json; a bundle without it is unverified.
    ck = checkpoint(tmp_path, make(tmp_path, "site-tool", {"model.pdb": PDB}))
    assert any(line.endswith("  return.json\n") for line in sums_lines(ck))
    tampered = json.loads((ck / "return.json").read_text())
    tampered["results"][0]["metadata"]["tampered"] = True
    (ck / "return.json").write_text(json.dumps(tampered))
    (ck / "SHA256SUMS").write_text(
        "".join(line for line in sums_lines(ck) if not line.endswith("  return.json\n"))
    )
    with pytest.raises(ValueError, match="lacks return.json"):
        read_checkpoint(ck)


def test_checksum_lines_with_parent_parts_absolute_names_or_links_are_refused(tmp_path):
    ck = checkpoint(tmp_path, make(tmp_path, "site-tool", {"model.pdb": PDB}))
    (obj,) = (ck / "objects").iterdir()
    good = sums_lines(ck)
    digest = sha256(PDB).hexdigest()
    outside = tmp_path / "outside"
    outside.write_bytes(PDB)
    for name in ("objects/../objects/" + obj.name, "../outside", str(outside), "objects//..//x"):
        (ck / "SHA256SUMS").write_text("".join(good) + f"{digest}  {name}\n")
        with pytest.raises(ValueError, match="Invalid line"):
            read_checkpoint(ck)
    # A repeated name is as invalid as a path that leaves the bundle.
    (ck / "SHA256SUMS").write_text("".join(good) + good[0])
    with pytest.raises(ValueError, match="Invalid line"):
        read_checkpoint(ck)
    # A listed link is refused even though its target has the listed digest.
    (ck / "SHA256SUMS").write_text("".join(good) + f"{digest}  link\n")
    (ck / "link").symlink_to(obj)
    with pytest.raises(ValueError, match="link is missing"):
        read_checkpoint(ck)
    (ck / "link").unlink()
    (ck / "SHA256SUMS").write_text("".join(good))
    (obj.parent / "moved").write_bytes(PDB)
    obj.unlink()
    obj.symlink_to("moved")
    with pytest.raises(ValueError, match="missing"):
        read_checkpoint(ck)


def test_checksums_that_are_not_text_are_a_value_error(tmp_path):
    ck = checkpoint(tmp_path, make(tmp_path, "site-tool", {"model.pdb": PDB}))
    (ck / "SHA256SUMS").write_bytes(b"\xff\xfe" + (ck / "SHA256SUMS").read_bytes())
    with pytest.raises(ValueError, match="not UTF-8"):
        read_checkpoint(ck)


@pytest.mark.parametrize(
    "damaged",
    [
        b"",
        gzip.compress(CIF * 40)[:-9],
        gzip.compress(b"data_x\n" + b"#" * 40)[:-9],
        gzip.compress(CIF * 40)[:20] + b"\xff" * 40 + gzip.compress(CIF * 40)[60:],
    ],
)
def test_a_damaged_gzip_object_is_a_value_error_that_leaves_no_file(tmp_path, damaged):
    ck = checkpoint(tmp_path, make(tmp_path, "site-tool", {"model.cif.gz": damaged}))
    _, (stored,) = read_checkpoint(ck)
    copies = tmp_path / "plain"
    with pytest.raises(ValueError, match=stored.artifacts[0].sha256):
        view_result(stored, copies, decompress=True)
    assert list(copies.iterdir()) == []


def test_decompression_is_bounded_and_checks_the_stored_digest(tmp_path, monkeypatch):
    from protrelay.pipeline import transport

    ck = checkpoint(tmp_path, make(tmp_path, "site-tool", {"model.cif.gz": gzip.compress(CIF)}))
    _, (stored,) = read_checkpoint(ck)
    copies = tmp_path / "plain"
    monkeypatch.setattr(transport, "DEFAULT_MAX_DECOMPRESSED_BYTES", len(CIF) - 1)
    with pytest.raises(ValueError, match=f"exceeds {len(CIF) - 1} bytes"):
        view_result(stored, copies, decompress=True)
    monkeypatch.setattr(transport, "DEFAULT_MAX_DECOMPRESSED_BYTES", len(CIF))
    assert view_result(stored, copies, decompress=True)[1][0].sha256 == sha256(CIF).hexdigest()
    forged = ToolResult(
        "m", "site-tool", "complete", (Artifact("model", stored.artifacts[0].path, "0" * 64),)
    )
    with pytest.raises(ValueError, match="Content changed for model"):
        view_result(forged, tmp_path / "forged", decompress=True)


def test_return_json_is_parsed_from_the_bytes_that_were_verified(tmp_path, monkeypatch):
    from protrelay.pipeline import transport

    ck = checkpoint(tmp_path, make(tmp_path, "site-tool", {"model.pdb": PDB}))
    genuine = json.loads((ck / "return.json").read_text())
    forged = json.loads(json.dumps(genuine))
    forged["results"][0]["state"] = "failed"
    forged["results"][0]["metadata"]["forged"] = True
    sums = transport._sums

    def swapped(root, keep=()):
        verified = sums(root, keep)
        (root / "return.json").write_text(json.dumps(forged))  # replaced after the check
        return verified

    monkeypatch.setattr(transport, "_sums", swapped)
    _, (result,) = read_checkpoint(ck)
    assert result.state == "complete" and "forged" not in result.metadata


def test_decompress_by_role_converts_only_the_listed_roles(tmp_path):
    result = make(
        tmp_path,
        "site-tool",
        {
            "backbone.cif.gz": gzip.compress(CIF),
            "other.pdb.gz": gzip.compress(PDB),
            "plain.pdb": PDB,
        },
    )
    _, (stored,) = read_checkpoint(checkpoint(tmp_path, result))
    one, conversions = view_result(stored, tmp_path / "one", decompress=["backbone"])
    assert [c.role for c in conversions] == ["backbone"]
    names = {a.role: Path(a.path).name for a in one.artifacts}
    assert names["backbone"].endswith(".cif") and names["other"].endswith(".pdb.gz")
    assert one.artifacts[1:] == stored.artifacts[1:]
    # A role template selects the roles it matches, and an empty list selects none.
    assert view_result(stored, tmp_path / "none", decompress=[]) == (stored, ())
    both = view_result(stored, tmp_path / "both", decompress=["backbone", "other"])[1]
    assert [c.role for c in both] == ["backbone", "other"]
    assert view_result(stored, tmp_path / "all", decompress=True)[1][1].role == "other"
    assert view_result(stored, tmp_path / "off", decompress=False) == (stored, ())


def test_a_staged_bundle_names_each_member_by_its_basename_and_never_by_a_link(tmp_path):
    source = tmp_path / "m.cif"
    source.write_bytes(CIF)
    artifact = Artifact.from_path("model", source)
    bundle = tmp_path / "bundle"
    stage_parents({"p": artifact}, bundle)
    manifest = json.loads((bundle / "manifest.json").read_text())
    name = manifest["members"]["p"]["path"]
    assert name == artifact.sha256 + ".cif"
    (bundle / "sub").mkdir()
    (bundle / "sub" / name).write_bytes(CIF)
    for bad in (f"sub/{name}", f"../{name}", f"./{name}", "", ".", "..", "manifest.json"):
        forged = json.loads(json.dumps(manifest))
        forged["members"]["p"]["path"] = bad
        (bundle / "manifest.json").write_text(json.dumps(forged))
        with pytest.raises(ValueError, match="Invalid staged filename"):
            read_staged_parents(bundle)
    (bundle / "manifest.json").write_text(json.dumps(manifest))
    assert read_staged_parents(bundle)["p"].sha256 == artifact.sha256
    # A member that is a link is refused even when its target has the listed bytes.
    (bundle / name).unlink()
    (bundle / name).symlink_to(source)
    with pytest.raises(ValueError, match="Expected a regular staged file"):
        read_staged_parents(bundle)
    (bundle / name).unlink()
    with pytest.raises(ValueError, match="Expected a regular staged file"):
        read_staged_parents(bundle)

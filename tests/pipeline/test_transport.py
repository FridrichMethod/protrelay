import bz2
import gzip
import json
import lzma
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
    view_artifact,
    view_result,
)
from protrelay.tools.stability import absolute_stability as stability

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "handoff"
CIF = (FIXTURES / "ligand_mg.cif").read_bytes()
PDB = (FIXTURES / "design_clean.pdb").read_bytes()
LEGACY = Path(__file__).resolve().parents[1] / "compat" / "legacy"


def checkpoint(tmp_path, result, name="ck"):
    destination = tmp_path / name
    envelope = {
        "schema_version": 1,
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
    arts = []
    for role, data in files.items():
        path = tmp_path / "src" / role.replace("/", "_")
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(data)
        arts.append(Artifact.from_path(role, path))
    return ToolResult("m", tool, "complete", tuple(arts))


def stability_spec(path, tmp_path):
    return {
        "structure": str(path),
        "variant": "esm3dg",
        "weights": str(tmp_path),
        "cache": str(tmp_path),
        "chain": "A",
    }


def test_a_checkpoint_reads_back_with_verified_suffixed_views(tmp_path):
    result = make(tmp_path, "site-tool", {"model": PDB, "report": b'{"x": 1}\n'})
    ck = checkpoint(tmp_path, result)
    provenance, (plain,) = read_checkpoint(ck)
    assert provenance["shard_id"] == "s" and Path(plain.artifacts[0].path).suffix == ""
    _, (viewed,) = read_checkpoint(ck, views=tmp_path / "views")
    assert [(a.role, a.sha256) for a in viewed.artifacts] == [
        (a.role, a.sha256) for a in result.artifacts
    ]
    assert [Path(a.path).name for a in viewed.artifacts] == [
        viewed.artifacts[0].sha256 + ".pdb",
        viewed.artifacts[1].sha256 + ".json",
    ]
    # Reading again into the same directory reuses the views.
    assert read_checkpoint(ck, views=tmp_path / "views")[1][0] == viewed
    spec = stability_spec(viewed.artifacts[0].path, tmp_path)
    assert stability.prepare(spec, tmp_path / "w").settings["structure_sha256"] == (
        result.artifacts[0].sha256
    )


def test_a_changed_or_foreign_checkpoint_file_is_refused(tmp_path):
    result = make(tmp_path, "site-tool", {"model": PDB})
    ck = checkpoint(tmp_path, result)
    (obj,) = [p for p in (ck / "objects").iterdir()]
    document = json.loads((ck / "return.json").read_text())
    # A path that is not the stored object of the bundle is outside the verified payload.
    outside = json.loads(json.dumps(document))
    outside["results"][0]["artifacts"][0]["path"] = result.artifacts[0].path
    foreign = tmp_path / "foreign"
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


def test_objects_stored_by_the_old_wheel_read_with_views(tmp_path):
    ck = tmp_path / "old"
    shutil.copytree(LEGACY / "checkpoint", ck)
    provenance, results = read_checkpoint(ck, views=tmp_path / "views")
    names = {a.role: Path(a.path).name for r in results for a in r.artifacts}
    assert set(names) == {"a3m_A", "scores"}
    for r in results:
        for a in r.artifacts:
            assert Path(a.path).name == a.sha256 + (".a3m" if a.role == "a3m_A" else ".json")
            assert Path(a.path).read_bytes() == (ck / "objects" / a.sha256).read_bytes()
    assert provenance["task_id"]
    # The staged bundle of the old wheel already carries suffixes and is read in place.
    staged = read_staged_parents(LEGACY / "staged", views=tmp_path / "staged-views")
    assert {a.role for a in staged.values()} == {"a3m_A", "provenance"}
    assert all(Path(a.path).parent == LEGACY / "staged" for a in staged.values())
    assert not (tmp_path / "staged-views").exists() or not any(
        (tmp_path / "staged-views").iterdir()
    )


def test_a_staged_member_without_a_suffix_gets_a_view(tmp_path):
    result = make(tmp_path, "site-tool", {"model": CIF})
    _, (stored,) = read_checkpoint(checkpoint(tmp_path, result))
    object_artifact = stored.artifacts[0]
    staged = stage_parents({"p": object_artifact}, tmp_path / "bundle")
    assert Path(staged["p"].path).suffix == ""
    got = read_staged_parents(tmp_path / "bundle", views=tmp_path / "views")
    assert Path(got["p"].path).name == object_artifact.sha256 + ".cif"
    assert got["p"].sha256 == object_artifact.sha256 and got["p"].role == "model"
    assert read_staged_parents(tmp_path / "bundle")["p"] == staged["p"]


@pytest.mark.parametrize(
    ("compress", "ending", "name"),
    [(gzip.compress, ".gz", "gz"), (bz2.compress, ".bz2", "bz2"), (lzma.compress, ".xz", "xz")],
)
def test_compressed_structures_keep_their_digest_or_are_converted_on_request(
    tmp_path, compress, ending, name
):
    result = make(tmp_path, "site-tool", {"model": compress(CIF), "other": PDB})
    _, (stored,) = read_checkpoint(checkpoint(tmp_path, result))
    kept = view_result(stored, tmp_path / "kept")
    assert kept.conversions == ()
    assert [a.sha256 for a in kept.result.artifacts] == [a.sha256 for a in result.artifacts]
    assert Path(kept.result.artifacts[0].path).name.endswith(".cif" + ending)
    with pytest.raises(ValueError, match="PDB or CIF"):
        stability.prepare(stability_spec(kept.result.artifacts[0].path, tmp_path), tmp_path / "a")

    converted = view_result(stored, tmp_path / "plain", decompress=["model"])
    (record,) = converted.conversions
    assert (record.role, record.operation, record.compression) == ("model", "decompress", name)
    assert record.source_sha256 == result.artifacts[0].sha256
    assert record.sha256 == sha256(CIF).hexdigest() != record.source_sha256
    plain, other = converted.result.artifacts
    assert (plain.sha256, other.sha256) == (record.sha256, result.artifacts[1].sha256)
    assert Path(plain.path).name == record.source_sha256 + ".cif"
    assert Path(plain.path).read_bytes() == CIF
    invocation = stability.prepare(stability_spec(plain.path, tmp_path), tmp_path / "b")
    assert invocation.settings["structure_sha256"] == record.sha256
    everything = view_result(stored, tmp_path / "all", decompress=True)
    assert [c.role for c in everything.conversions] == ["model"]


def test_a_file_with_a_suffix_is_used_in_place_and_verified(tmp_path):
    path = tmp_path / "prediction.cif"
    path.write_bytes(CIF)
    artifact = Artifact.from_path("structure", path)
    view = view_artifact(artifact, tool="boltz")
    assert view.path == path and not view.converted
    path.write_bytes(CIF + b"#\n")
    with pytest.raises(ValueError, match="Content changed"):
        view_artifact(artifact, tool="boltz")


def test_the_declared_format_decides_or_checks_the_suffix(tmp_path):
    # Alignment text sniffs as FASTA; the ColabFold declaration says A3M.
    a3m = make(tmp_path, "colabfold", {"a3m_A": b">q\nAGT\n>h\nAG-\n"})
    _, (stored,) = read_checkpoint(checkpoint(tmp_path, a3m))
    assert Path(view_result(stored, tmp_path / "v1").result.artifacts[0].path).suffix == ".a3m"
    # Unsniffable bytes take the declared format.
    xtc = make(tmp_path, "bioemu2", {"1/samples.xtc": b"\x00\x01\x02 binary"})
    _, (stored,) = read_checkpoint(checkpoint(tmp_path, xtc, "ck2"))
    assert Path(view_result(stored, tmp_path / "v2").result.artifacts[0].path).suffix == ".xtc"
    # PDB bytes under a role that declares mmCIF are not silently relabeled.
    wrong = make(tmp_path, "pxdesign", {"native_structure": PDB})
    _, (stored,) = read_checkpoint(checkpoint(tmp_path, wrong, "ck3"))
    with pytest.raises(ValueError, match="declaration accepts"):
        view_result(stored, tmp_path / "v3")
    assert not (tmp_path / "v3").exists() or not any((tmp_path / "v3").iterdir())


def test_two_roles_on_one_file_share_one_view(tmp_path):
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
    viewed = view_result(stored, tmp_path / "views").result
    first = select_artifact(viewed, role="native_structure")
    second = select_artifact(viewed, role="backbone")
    assert first.path == second.path and first.path.suffix == ".cif"
    assert len(list((tmp_path / "views").iterdir())) == 1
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


def test_two_roles_on_one_compressed_object_share_one_decompressed_view(tmp_path):
    stored = shared_gzip_result(tmp_path)
    views = tmp_path / "views"
    converted = view_result(stored, views, decompress=True)
    first, second = converted.result.artifacts
    assert (first.role, second.role) == ("native_structure", "backbone")
    assert first.path == second.path and Path(first.path).name.endswith(".cif")
    assert first.sha256 == second.sha256 == sha256(CIF).hexdigest()
    assert Path(first.path).read_bytes() == CIF
    assert len(list(views.iterdir())) == 1
    # Each role reports its conversion from the one stored object.
    assert [c.role for c in converted.conversions] == ["native_structure", "backbone"]
    assert {c.source_sha256 for c in converted.conversions} == {stored.artifacts[0].sha256}
    assert {c.sha256 for c in converted.conversions} == {sha256(CIF).hexdigest()}
    # Closing the call removes the one file once; the second view owns nothing.
    converted.close()
    assert list(views.iterdir()) == []


def test_a_shared_decompressed_view_is_verified_against_the_decompressed_object(tmp_path):
    stored = shared_gzip_result(tmp_path)
    views = tmp_path / "views"
    view_result(stored, views, decompress=True)
    (existing,) = views.iterdir()
    # A foreign file under the name of the view is refused, never adopted.
    existing.chmod(0o644)
    existing.write_bytes(CIF + b"# changed\n")
    with pytest.raises(FileExistsError):
        view_result(stored, views, decompress=True)
    assert existing.read_bytes() == CIF + b"# changed\n"


def sums_lines(ck):
    return (ck / "SHA256SUMS").read_text().splitlines(keepends=True)


def test_sha256sums_must_list_return_json(tmp_path):
    # The writers of every release list return.json; a bundle without it is unverified.
    ck = checkpoint(tmp_path, make(tmp_path, "site-tool", {"model": PDB}))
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
    ck = checkpoint(tmp_path, make(tmp_path, "site-tool", {"model": PDB}))
    (obj,) = (ck / "objects").iterdir()
    good = sums_lines(ck)
    digest = obj.name
    outside = tmp_path / "outside"
    outside.write_bytes(PDB)
    for name in ("objects/../objects/" + digest, "../outside", str(outside), "objects//..//x"):
        (ck / "SHA256SUMS").write_text("".join(good) + f"{sha256(PDB).hexdigest()}  {name}\n")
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
    ck = checkpoint(tmp_path, make(tmp_path, "site-tool", {"model": PDB}))
    (ck / "SHA256SUMS").write_bytes(b"\xff\xfe" + (ck / "SHA256SUMS").read_bytes())
    with pytest.raises(ValueError, match="not UTF-8"):
        read_checkpoint(ck)


def test_a_damaged_compressed_object_of_a_checkpoint_is_a_value_error(tmp_path):
    long = gzip.compress(CIF * 40)[:-9]
    ck = checkpoint(tmp_path, make(tmp_path, "site-tool", {"model": long}))
    _, (stored,) = read_checkpoint(ck)
    with pytest.raises(ValueError, match=stored.artifacts[0].sha256):
        view_result(stored, tmp_path / "plain", decompress=True)
    # A short stream is read to its end while the inner format is sniffed.
    short = gzip.compress(b"data_x\n" + b"#" * 40)[:-9]
    ck = checkpoint(tmp_path, make(tmp_path, "site-tool", {"model": short}), "short")
    _, (stored,) = read_checkpoint(ck)
    with pytest.raises(ValueError, match=stored.artifacts[0].sha256):
        read_checkpoint(ck, views=tmp_path / "views")


def test_return_json_is_parsed_from_the_bytes_that_were_verified(tmp_path, monkeypatch):
    from protrelay.pipeline import transport

    ck = checkpoint(tmp_path, make(tmp_path, "site-tool", {"model": PDB}))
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


def test_view_result_removes_the_views_it_made_when_a_later_artifact_fails(tmp_path, monkeypatch):
    import tempfile

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    good = make(tmp_path, "site-tool", {"model": PDB, "report": b'{"x": 1}\n'})
    _, (stored,) = read_checkpoint(checkpoint(tmp_path, good))
    bad = Artifact("report", stored.artifacts[1].path, "0" * 64)
    broken = ToolResult("m", "site-tool", "complete", (stored.artifacts[0], bad))
    with pytest.raises(ValueError, match="changed"):
        view_result(broken)
    assert list(scratch.iterdir()) == []
    # Views that the caller placed in a directory of its own are removed as well.
    own = tmp_path / "own"
    with pytest.raises(ValueError, match="changed"):
        view_result(broken, own)
    assert list(own.iterdir()) == []


def test_decompress_by_role_converts_only_the_listed_roles(tmp_path):
    result = make(
        tmp_path,
        "site-tool",
        {"backbone": gzip.compress(CIF), "other": gzip.compress(PDB), "plain": PDB},
    )
    _, (stored,) = read_checkpoint(checkpoint(tmp_path, result))
    one = view_result(stored, tmp_path / "one", decompress=["backbone"])
    assert [c.role for c in one.conversions] == ["backbone"]
    names = {a.role: Path(a.path).name for a in one.result.artifacts}
    assert names["backbone"].endswith(".cif") and names["other"].endswith(".pdb.gz")
    assert one.result.artifacts[1].sha256 == result.artifacts[1].sha256
    # A role template selects the roles it matches, and an empty list selects none.
    none = view_result(stored, tmp_path / "none", decompress=[])
    assert none.conversions == ()
    both = view_result(stored, tmp_path / "both", decompress=["backbone", "other"])
    assert [c.role for c in both.conversions] == ["backbone", "other"]
    assert view_result(stored, tmp_path / "all", decompress=True).conversions[1].role == "other"
    assert view_result(stored, tmp_path / "off", decompress=False).conversions == ()


def test_a_staged_bundle_names_each_member_by_its_basename_and_never_by_a_link(tmp_path):
    source = tmp_path / "m.cif"
    source.write_bytes(CIF)
    artifact = Artifact.from_path("model", source)
    bundle = tmp_path / "bundle"
    stage_parents({"p": artifact}, bundle)
    manifest = json.loads((bundle / "manifest.json").read_text())
    name = manifest["members"]["p"]["path"]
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

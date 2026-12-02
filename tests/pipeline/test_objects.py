import bz2
import gzip
import hashlib
import io
import lzma
import os
import tarfile
from pathlib import Path

import numpy as np
import pytest

from protrelay.contracts import Artifact
from protrelay.pipeline import stage_inputs
from protrelay.pipeline.objects import object_view

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "handoff"
CIF = (FIXTURES / "ligand_mg.cif").read_bytes()
PDB = (FIXTURES / "design_clean.pdb").read_bytes()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def stored(tmp_path, data, role="backbone"):
    """Store bytes as a legacy checkpoint object: objects/<sha> with no suffix."""
    objects = tmp_path / "objects"
    objects.mkdir(exist_ok=True)
    path = objects / digest(data)
    path.write_bytes(data)
    return Artifact(role, str(path), digest(data))


@pytest.mark.parametrize(
    ("data", "suffix"),
    [(CIF, ".cif"), (PDB, ".pdb"), (b'{"a": 1}\n', ".json"), (b">x\nAG\n", ".fa")],
)
def test_suffix_comes_from_content(tmp_path, data, suffix):
    artifact = stored(tmp_path, data)
    assert Path(artifact.path).suffix == ""
    with object_view(artifact) as view:
        assert view.path.name == artifact.sha256 + suffix and view.suffix == suffix
        assert view.path.read_bytes() == data
        assert (view.sha256, view.source_sha256, view.converted) == (artifact.sha256,) * 2 + (
            False,
        )
        assert view.verify() == view.path and view.compression is None
        assert view.path.parent != Path(artifact.path).parent


def test_numpy_zip_and_declared_format_and_role(tmp_path):
    buffer = io.BytesIO()
    np.savez(buffer, a=np.arange(3))
    npz = stored(tmp_path, buffer.getvalue(), "confidence")
    with object_view(npz) as view:
        assert view.suffix == ".npz" and np.load(view.path)["a"].tolist() == [0, 1, 2]
    odd = stored(tmp_path, b"data without a signature\n", "a3m_A")
    with object_view(odd) as view:
        assert view.suffix == ".a3m"
    with object_view(odd, format="txt") as view:
        assert view.suffix == ".txt"
    with object_view(odd, format=".cfg") as view:
        assert view.suffix == ".cfg"
    with pytest.raises(ValueError, match="Cannot determine"):
        object_view(stored(tmp_path, b"\x00\x01 mystery", "blob"))
    with pytest.raises(ValueError, match="Unknown format"):
        object_view(odd, format="weird")
    with pytest.raises(ValueError, match="Invalid suffix"):
        object_view(odd, format=".a/b")


@pytest.mark.parametrize(
    ("compress", "ending"),
    [(gzip.compress, ".gz"), (bz2.compress, ".bz2"), (lzma.compress, ".xz")],
)
def test_compressed_object_keeps_its_bytes_or_is_decompressed(tmp_path, compress, ending):
    artifact = stored(tmp_path, compress(CIF))
    with object_view(artifact) as view:
        assert view.suffix == ".cif" + ending and view.compression == ending[1:]
        assert not view.converted and view.sha256 == view.source_sha256 == artifact.sha256
        assert view.path.read_bytes() == compress(CIF)
    with object_view(artifact, decompress=True) as view:
        assert view.suffix == ".cif" and view.converted and view.compression is None
        assert view.path.read_bytes() == CIF
        assert view.source_sha256 == artifact.sha256 and view.sha256 == digest(CIF)
        assert view.artifact("backbone") == Artifact("backbone", str(view.path), digest(CIF))
    with object_view(artifact, decompress=True, expected_view_sha256=digest(CIF)):
        pass
    with pytest.raises(ValueError, match="expected digest"):
        object_view(artifact, decompress=True, expected_view_sha256="0" * 64)


def test_gzip_pdb_declared_suffix_and_tar(tmp_path):
    artifact = stored(tmp_path, gzip.compress(PDB))
    with object_view(artifact, format=".pdb.gz") as view:
        assert view.suffix == ".pdb.gz"
    with object_view(artifact, format=".pdb.gz", decompress=True) as view:
        assert view.suffix == ".pdb" and view.path.read_bytes() == PDB
    plain = stored(tmp_path, PDB)
    with pytest.raises(ValueError, match="not compressed"):
        object_view(plain, format=".pdb.gz")
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        info = tarfile.TarInfo("a.txt")
        info.size = 2
        archive.addfile(info, io.BytesIO(b"hi"))
    with object_view(stored(tmp_path, buffer.getvalue(), "response")) as view:
        assert view.suffix == ".tar.gz"


def test_decompression_is_bounded_and_failures_leave_nothing(tmp_path):
    artifact = stored(tmp_path, gzip.compress(b"0" * 10_000))
    target = tmp_path / "views"
    with pytest.raises(ValueError, match="exceeds"):
        object_view(
            artifact, format=".txt", decompress=True, directory=target, max_decompressed_bytes=100
        )
    assert list(target.iterdir()) == []
    with pytest.raises(ValueError, match="Cannot determine"):
        object_view(artifact)


def test_object_digest_is_verified_before_and_the_view_is_isolated(tmp_path):
    artifact = stored(tmp_path, CIF)
    Path(artifact.path).write_bytes(CIF + b"#\n")
    with pytest.raises(ValueError, match="Object content changed"):
        object_view(artifact)
    Path(artifact.path).write_bytes(CIF)
    with object_view(artifact) as view:
        assert view.path.stat().st_mode & 0o222 == 0
        view.path.chmod(0o644)
        view.path.write_bytes(b"tampered")
        with pytest.raises(ValueError, match="changed"):
            view.verify()
        assert Path(artifact.path).read_bytes() == CIF
    with pytest.raises(ValueError):
        object_view(stored(tmp_path, CIF, "x"), expected_view_sha256="1" * 64)


def test_cleanup_is_deterministic_and_idempotent(tmp_path):
    artifact = stored(tmp_path, CIF)
    view = object_view(artifact)
    folder = view.path.parent
    assert folder.is_dir() and folder.name.startswith("protrelay-object-")
    view.close()
    view.close()
    assert not view.path.exists() and not folder.exists()
    with object_view(artifact) as inner:
        path = inner.path
    assert not path.exists()
    with pytest.raises(RuntimeError), object_view(artifact) as inner:
        path = inner.path
        raise RuntimeError
    assert not path.exists()
    shared = tmp_path / "shared"
    first = object_view(artifact, directory=shared)
    with pytest.raises(FileExistsError):
        object_view(artifact, directory=shared)
    first.close()
    assert shared.is_dir() and list(shared.iterdir()) == []


def test_view_artifact_feeds_exact_one_stage_inputs(tmp_path):
    artifact = stored(tmp_path, gzip.compress(CIF), "native_structure")
    with object_view(artifact, decompress=True) as view:
        staged = stage_inputs([view.artifact()], ["native_structure"])
        assert staged["native_structure"].suffix == ".cif"


def test_declared_formats_pick_or_check_the_suffix(tmp_path):
    fasta = stored(tmp_path, b">x\nAG\n", "a3m_A")
    with object_view(fasta, formats=(".a3m",)) as view:
        assert view.suffix == ".a3m"
    with object_view(fasta, formats=(".fa", ".a3m")) as view:
        assert view.suffix == ".fa"
    blob = stored(tmp_path, b"\x00\x01 binary", "traj")
    with object_view(blob, formats=(".xtc",)) as view:
        assert view.suffix == ".xtc"
    with pytest.raises(ValueError, match="declaration accepts"):
        object_view(stored(tmp_path, PDB, "model"), formats=(".cif",))
    packed = stored(tmp_path, gzip.compress(CIF), "model")
    with object_view(packed, formats=(".cif",)) as view:
        assert view.suffix == ".cif.gz"
    with pytest.raises(ValueError, match="declaration accepts"):
        object_view(packed, formats=(".pdb",))


def test_reuse_accepts_only_an_existing_view_with_the_right_digest(tmp_path):
    artifact = stored(tmp_path, CIF)
    folder = tmp_path / "views"
    first = object_view(artifact, directory=folder)
    with pytest.raises(FileExistsError):
        object_view(artifact, directory=folder)
    second = object_view(artifact, directory=folder, reuse=True)
    assert second.path == first.path and second.sha256 == artifact.sha256
    second.close()
    assert first.path.exists()
    first.close()
    assert not first.path.exists()
    first.path.write_bytes(b"foreign")
    with pytest.raises(FileExistsError):
        object_view(artifact, directory=folder, reuse=True)
    first.path.unlink()
    # A decompressed view is reused against the decompressed object, or a stated digest.
    packed = stored(tmp_path, gzip.compress(CIF), "model")
    plain = object_view(packed, decompress=True, directory=folder)
    shared = object_view(packed, decompress=True, directory=folder, reuse=True)
    assert shared.path == plain.path and shared.converted and shared.sha256 == digest(CIF)
    assert shared.source_sha256 == packed.sha256 != shared.sha256
    shared.close()
    assert plain.path.exists()
    again = object_view(
        packed,
        decompress=True,
        directory=folder,
        reuse=True,
        expected_view_sha256=digest(CIF),
    )
    assert again.path == plain.path and again.converted and again.sha256 == digest(CIF)
    plain.path.unlink()
    plain.path.write_bytes(b"foreign")
    with pytest.raises(FileExistsError):
        object_view(packed, decompress=True, directory=folder, reuse=True)
    with pytest.raises(FileExistsError):
        object_view(packed, decompress=True, directory=folder)


@pytest.mark.parametrize("reuse", [False, True])
@pytest.mark.parametrize("compressed", [False, True])
def test_a_link_at_the_view_name_is_refused_and_never_written_through(tmp_path, reuse, compressed):
    artifact = stored(tmp_path, gzip.compress(CIF) if compressed else CIF, "model")
    folder = tmp_path / "views"
    folder.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    name = artifact.sha256 + ".cif"
    options = {"decompress": compressed, "directory": folder, "reuse": reuse, "format": ".cif"}
    # A dangling link must not make the view create or chmod the file behind it.
    dangling = outside / "victim"
    (folder / name).symlink_to(dangling)
    with pytest.raises(FileExistsError):
        object_view(artifact, **options)
    assert not dangling.exists() and (folder / name).is_symlink()
    (folder / name).unlink()
    # A link to an existing file with the right bytes is a link, not a regular view.
    existing = outside / "existing"
    existing.write_bytes(CIF)
    existing.chmod(0o640)
    (folder / name).symlink_to(existing)
    with pytest.raises(FileExistsError):
        object_view(artifact, **options)
    assert existing.read_bytes() == CIF and existing.stat().st_mode & 0o777 == 0o640
    (folder / name).unlink()
    # A directory at the name is neither reused nor replaced.
    (folder / name).mkdir()
    with pytest.raises(FileExistsError):
        object_view(artifact, **options)
    (folder / name).rmdir()
    with object_view(artifact, **options) as view:
        assert view.path == folder / name and not view.path.is_symlink()
        assert view.path.stat().st_mode & 0o777 == 0o444


def test_a_view_that_fails_never_removes_a_link_it_did_not_create(tmp_path):
    artifact = stored(tmp_path, CIF)
    folder = tmp_path / "views"
    folder.mkdir()
    keep = tmp_path / "keep"
    keep.write_bytes(b"mine")
    (folder / (artifact.sha256 + ".cif")).symlink_to(keep)
    with pytest.raises(FileExistsError):
        object_view(artifact, directory=folder)
    assert (folder / (artifact.sha256 + ".cif")).is_symlink() and keep.read_bytes() == b"mine"


def _damaged(compress, how):
    if how == "truncated":  # short enough to be read completely while sniffing the format
        return compress(b"data_x\n" + b"#" * 40)[:-9]
    data = compress(CIF * 40)
    return data[:20] + b"\xff" * 40 + data[60:]


@pytest.mark.parametrize("how", ["truncated", "corrupt"])
@pytest.mark.parametrize("compress", [gzip.compress, bz2.compress, lzma.compress])
def test_a_damaged_compressed_object_is_a_value_error_naming_its_digest(tmp_path, compress, how):
    artifact = stored(tmp_path, _damaged(compress, how))
    folder = tmp_path / "views"
    # Sniffing the inner format reads the stream, with or without decompression.
    for options in ({}, {"decompress": True}):
        with pytest.raises(ValueError, match=artifact.sha256):
            object_view(artifact, directory=folder, **options)
    # An explicit format skips the sniffing, so the copy itself reads the damaged stream.
    with pytest.raises(ValueError, match=artifact.sha256):
        object_view(artifact, directory=folder, decompress=True, format=".cif")
    assert not folder.exists() or list(folder.iterdir()) == []
    # A long stream cut short passes the sniffing and fails when the copy reaches the end.
    long = stored(tmp_path, compress(CIF * 40)[:-9], "long")
    object_view(long, directory=folder).close()
    with pytest.raises(ValueError, match=long.sha256):
        object_view(long, directory=folder, decompress=True)
    # A view that is only to be reused reads the stream to learn the digest it must have.
    folder.mkdir(exist_ok=True)
    (folder / (artifact.sha256 + ".cif")).write_bytes(b"foreign")
    with pytest.raises(ValueError, match=artifact.sha256):
        object_view(artifact, directory=folder, decompress=True, format=".cif", reuse=True)


def test_a_damaged_zstd_object_is_a_value_error_and_a_disk_error_is_not(tmp_path, monkeypatch):
    class Broken(Exception):  # stands for zstandard.ZstdError
        pass

    class Reader:
        def __init__(self, stream, error):
            self.error = error

        def read(self, size=-1):
            raise self.error

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

    data = b"\x28\xb5\x2f\xfd" + b"not zstd"
    artifact = stored(tmp_path, data)
    for error, expected in ((Broken("bad frame"), ValueError), (OSError(5, "I/O error"), OSError)):
        decompressor = type(
            "D", (), {"stream_reader": lambda self, stream, error=error: Reader(stream, error)}
        )
        monkeypatch.setitem(
            __import__("sys").modules,
            "zstandard",
            type("M", (), {"ZstdDecompressor": decompressor})(),
        )
        monkeypatch.setitem(__import__("sys").modules, "compression", None)
        with pytest.raises(expected) as raised:
            object_view(artifact, format=".cif", decompress=True)
        if expected is ValueError:
            assert artifact.sha256 in str(raised.value) and "zst" in str(raised.value)


def swap_during(monkeypatch, path, during, after):
    """Replace the object's bytes in place while they are copied and restore them afterwards."""
    from protrelay.pipeline import objects

    original = objects._copy_digest

    def wrapped(*args, **kwargs):
        path.write_bytes(during)
        try:
            return original(*args, **kwargs)
        finally:
            path.write_bytes(after)

    monkeypatch.setattr(objects, "_copy_digest", wrapped)


def test_the_bytes_that_are_materialized_are_the_bytes_that_were_verified(tmp_path, monkeypatch):
    packed = gzip.compress(CIF)
    artifact = stored(tmp_path, packed, "model")
    folder = tmp_path / "views"
    # Another valid stream is read in place of the verified one, which is restored afterwards:
    # the object looks right again at the end, but the view would hold other bytes.
    with monkeypatch.context() as patch:
        swap_during(patch, Path(artifact.path), gzip.compress(PDB), packed)
        with pytest.raises(ValueError, match="changed while materializing"):
            object_view(artifact, decompress=True, format=".cif", directory=folder)
    assert list(folder.iterdir()) == []
    # A plain object is copied and hashed in one pass.
    plain = stored(tmp_path, CIF, "plain")
    with monkeypatch.context() as patch:
        swap_during(patch, Path(plain.path), PDB, CIF)
        with pytest.raises(ValueError, match="Object plain changed while materializing"):
            object_view(plain, directory=folder)
    assert list(folder.iterdir()) == []
    with object_view(artifact, decompress=True, format=".cif", directory=folder) as view:
        assert view.path.read_bytes() == CIF


def corrupt_the_written_file(monkeypatch, wrong=b"\0"):
    """Copy and hash correctly, then damage the first written byte as a failing disk would."""
    from protrelay.pipeline import objects

    original = objects._copy_digest

    def wrapped(source, target, limit):
        result = original(source, target, limit)
        target.flush()
        target.seek(0)
        target.write(wrong)
        return result

    monkeypatch.setattr(objects, "_copy_digest", wrapped)


@pytest.mark.parametrize("data", [CIF, gzip.compress(CIF)])
def test_the_written_file_is_read_back_and_checked_before_it_is_made_read_only(
    tmp_path, monkeypatch, data
):
    artifact = stored(tmp_path, data, "plain" if data == CIF else "packed")
    folder = tmp_path / "views"
    modes = []
    real_fchmod = os.fchmod
    monkeypatch.setattr(os, "fchmod", lambda fd, mode: (modes.append(mode), real_fchmod(fd, mode)))
    with monkeypatch.context() as patch:
        corrupt_the_written_file(patch)
        with pytest.raises(ValueError, match="View of .* changed while materializing"):
            object_view(artifact, decompress=True, format=".cif", directory=folder)
    assert modes == [] and list(folder.iterdir()) == []
    with object_view(artifact, decompress=True, format=".cif", directory=folder) as view:
        assert modes == [0o444] and view.path.read_bytes() == CIF
        assert view.verify() == view.path

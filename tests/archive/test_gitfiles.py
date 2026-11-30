"""Read exact object or commit/path locators from an explicit local Git database."""

import hashlib
import os
import subprocess

import pytest

from protrelay.archive.gitfiles import read_git_blob, read_git_file
from protrelay.archive.members import ByteIdentity


def git(repo, *args):
    return (
        subprocess.check_output(
            [
                "git",
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.invalid",
                "-c",
                "commit.gpgsign=false",
                "-C",
                str(repo),
                *args,
            ],
            env={k: v for k, v in os.environ.items() if not k.startswith("GIT_")},
        )
        .decode()
        .strip()
    )


@pytest.fixture(params=["sha1", "sha256"])
def objects(tmp_path, request):
    git(tmp_path, "init", "--quiet", f"--object-format={request.param}")
    data = b"archive\x00\n"
    (tmp_path / "a").write_bytes(data)
    (tmp_path / "b").write_bytes(data)
    (tmp_path / "c").write_bytes(b"other")
    (tmp_path / "link").symlink_to("a")
    git(tmp_path, "add", "a", "b", "c", "link")
    git(tmp_path, "commit", "--quiet", "-m", "Objects")
    return tmp_path, git(tmp_path, "rev-parse", "HEAD"), git(tmp_path, "rev-parse", "HEAD:a"), data


def identity(data):
    return ByteIdentity(len(data), hashlib.sha256(data).hexdigest())


def test_local_objects_and_reused_paths(objects, tmp_path, monkeypatch):
    repo, commit, blob, data = objects
    git(repo, "replace", blob, git(repo, "rev-parse", "HEAD:c"))
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "elsewhere.git"))
    monkeypatch.setenv("GIT_OBJECT_DIRECTORY", str(tmp_path / "other-objects"))
    assert read_git_blob(repo, oid=blob, expected=identity(data)) == data
    for name in ("a", "b"):
        assert (
            read_git_file(repo, commit=commit, relative_path=name, expected=identity(data)) == data
        )


def test_git_locator_types_and_content(objects):
    repo, commit, blob, data = objects
    expected = identity(data)
    tree = git(repo, "rev-parse", "HEAD^{tree}")
    git(repo, "tag", "-a", "release", "-m", "Tag")
    tag = git(repo, "rev-parse", "release")
    for wrong in [tree, commit, tag, "HEAD", blob[:12]]:
        with pytest.raises(ValueError):
            read_git_blob(repo, oid=wrong, expected=expected)
    for wrong in [blob, tree, tag, "HEAD", commit[:12]]:
        with pytest.raises(ValueError):
            read_git_file(repo, commit=wrong, relative_path="a", expected=expected)
    for name in ["../a", "/a", "./a", "link"]:
        with pytest.raises(ValueError):
            read_git_file(repo, commit=commit, relative_path=name, expected=identity(b"a"))
    with pytest.raises(FileNotFoundError):
        read_git_blob(repo, oid="0" * len(blob), expected=expected)
    with pytest.raises(FileNotFoundError):
        read_git_file(repo, commit=commit, relative_path="absent", expected=expected)
    with pytest.raises(ValueError):
        read_git_blob(repo, oid=blob, expected=identity(b"X" * len(data)))
    with pytest.raises(ValueError):
        read_git_file(repo, commit=commit, relative_path="c", expected=expected)
    subdir = repo / "nested"
    subdir.mkdir()
    with pytest.raises((FileNotFoundError, ValueError)):
        read_git_blob(subdir, oid=blob, expected=expected)


def test_record_with_only_a_content_digest(objects):
    repo, commit, _, data = objects
    digest = identity(data).sha256
    assert read_git_file(repo, commit=commit, relative_path="a", expected=digest) == data
    for invalid in ["0" * 64, digest.upper(), digest[:12]]:
        with pytest.raises(ValueError):
            read_git_file(repo, commit=commit, relative_path="a", expected=invalid)


def test_partial_clone_reads_only_local_objects(objects, tmp_path_factory):
    repo, _, blob, data = objects
    git(repo, "config", "uploadpack.allowFilter", "true")
    partial = tmp_path_factory.mktemp("partial")
    git(partial, "clone", "--bare", "--quiet", "--filter=blob:none", repo.as_uri(), ".")
    packs = set((partial / "objects/pack").iterdir())
    with pytest.raises(FileNotFoundError):
        read_git_blob(partial, oid=blob, expected=identity(data))
    assert set((partial / "objects/pack").iterdir()) == packs

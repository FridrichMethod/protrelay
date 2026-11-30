import hashlib
import json
import os
import resource
import signal
import stat

import pytest


@pytest.fixture
def tree(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    root.chmod(0o750)
    (root / "empty").mkdir()
    (root / "empty").chmod(0o710)
    (root / "data").mkdir()
    (root / "data").chmod(0o700)
    (root / "data" / "a").write_bytes(b"one\n")
    (root / "data" / "a").chmod(0o640)
    (root / "link").symlink_to("data/a")
    return root


def test_tree_records_exact_members_and_restores_modes_and_link_text(tree, tmp_path):
    from protrelay.archive.inventory import inventory_tree, restore_tree, verify_tree

    entries = [
        {"path": ".", "type": "directory", "mode": 0o750, "size": 0},
        {"path": "data", "type": "directory", "mode": 0o700, "size": 0},
        {
            "path": "data/a",
            "type": "file",
            "mode": 0o640,
            "size": 4,
            "sha256": hashlib.sha256(b"one\n").hexdigest(),
        },
        {"path": "empty", "type": "directory", "mode": 0o710, "size": 0},
        {"path": "link", "type": "symlink", "mode": 0o777, "size": 6, "link_target": "data/a"},
    ]
    digest = hashlib.sha256(json.dumps(entries, sort_keys=True, separators=(",", ":")).encode())
    manifest = {"entries": entries, "bytes": 4, "content_sha256": digest.hexdigest()}
    assert inventory_tree(tree) == manifest
    verified = {"status": "verified", "content_sha256": digest.hexdigest(), "bytes": 4}
    assert verify_tree(manifest, tree) == verified
    dest = tmp_path / "copy"
    assert restore_tree(manifest, tree, dest) == {
        **verified,
        "source_unchanged": True,
        "destination": str(dest),
    }
    assert inventory_tree(tree) == inventory_tree(dest) == manifest
    assert os.readlink(dest / "link") == "data/a"
    assert (dest / "data/a").read_bytes() == b"one\n"
    assert stat.S_IMODE((dest / "empty").stat().st_mode) == 0o710


@pytest.mark.parametrize("change", ["changed bytes", "missing", "extra", "permissions"])
def test_tree_verification_requires_exact_members(tree, tmp_path, change):
    from protrelay.archive.inventory import inventory_tree, restore_tree, verify_tree

    manifest = inventory_tree(tree)
    if change == "changed bytes":
        (tree / "data/a").write_bytes(b"two\n")
    elif change == "missing":
        (tree / "empty").rmdir()
    elif change == "extra":
        (tree / "extra").touch()
    else:
        (tree / "data/a").chmod(0o400)
    with pytest.raises(ValueError):
        verify_tree(manifest, tree)
    dest = tmp_path / "copy"
    with pytest.raises(ValueError):
        restore_tree(manifest, tree, dest)
    assert not dest.exists()


@pytest.mark.parametrize("target", ["unknown", "empty", "link", "../outside", "/etc/passwd"])
def test_links_must_target_recorded_regular_files_directly(tree, target):
    from protrelay.archive.inventory import inventory_tree

    (tree / "other").symlink_to(target)
    with pytest.raises(ValueError, match="symlink"):
        inventory_tree(tree)


def test_tree_refuses_fifos_and_distinguishes_a_missing_root(tree):
    from protrelay.archive.inventory import inventory_tree

    os.mkfifo(tree / "pipe")
    with pytest.raises(ValueError):
        inventory_tree(tree)
    with pytest.raises(FileNotFoundError):
        inventory_tree(tree / "missing")


@pytest.mark.parametrize("path", ["/escape", "../escape", "data/../escape", "data//a", "data\\a"])
def test_invalid_manifest_path_cannot_leave_destination(tree, tmp_path, path):
    from protrelay.archive.inventory import inventory_tree, restore_tree

    manifest = inventory_tree(tree)
    manifest["entries"][2]["path"] = path
    with pytest.raises(ValueError):
        restore_tree(manifest, tree, tmp_path / "copy")
    assert not (tmp_path / "copy").exists()


def test_tree_validates_content_digest_and_file_byte_count_separately(tree):
    from protrelay.archive.inventory import inventory_tree, validate_tree_manifest

    manifest = inventory_tree(tree)
    assert validate_tree_manifest(manifest) is None
    for field, bad_value in [("content_sha256", "f" * 64), ("bytes", 5), ("bytes", 4.0)]:
        with pytest.raises(ValueError):
            validate_tree_manifest({**manifest, field: bad_value})


def test_roots_require_a_physical_directory_and_restore_requires_an_absent_sibling(tree, tmp_path):
    from protrelay.archive.inventory import inventory_tree, restore_tree

    manifest = inventory_tree(tree)
    alias = tmp_path / "alias"
    alias.symlink_to(tree, target_is_directory=True)
    for root in (alias, alias / "data"):
        with pytest.raises(ValueError, match="symlink"):
            inventory_tree(root)
    for dest in (tree, tmp_path, tree / "nested", alias / "nested"):
        with pytest.raises(ValueError):
            restore_tree(manifest, tree, dest)
    existing = tmp_path / "existing"
    existing.write_bytes(b"keep")
    with pytest.raises(ValueError, match="exists"):
        restore_tree(manifest, tree, existing)
    assert existing.read_bytes() == b"keep"
    assert not (tree / "nested").exists()


def test_interrupted_copy_preserves_partial_destination_for_inspection(tree, tmp_path):
    from protrelay.archive.inventory import inventory_tree, restore_tree

    manifest = inventory_tree(tree)
    dest = tmp_path / "copy"
    original_limit = resource.getrlimit(resource.RLIMIT_FSIZE)
    handler = signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    try:
        resource.setrlimit(resource.RLIMIT_FSIZE, (2, original_limit[1]))
        with pytest.raises(OSError):
            restore_tree(manifest, tree, dest)
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, original_limit)
        signal.signal(signal.SIGXFSZ, handler)
    assert (dest / "data/a").read_bytes() == b"on"
    with pytest.raises(ValueError, match="exists"):
        restore_tree(manifest, tree, dest)
    assert inventory_tree(tree) == manifest


def test_existing_destination_link_is_preserved(tree, tmp_path):
    from protrelay.archive.inventory import inventory_tree, restore_tree

    dest = tmp_path / "destination"
    dest.symlink_to(tree, target_is_directory=True)
    with pytest.raises(ValueError, match="exists"):
        restore_tree(inventory_tree(tree), tree, dest)
    assert dest.readlink() == tree


@pytest.mark.skipif(os.geteuid() == 0, reason="Permission bits do not restrict root")
def test_failed_directory_scan_is_reported(tree):
    from protrelay.archive.inventory import inventory_tree

    subdir = tree / "data"
    subdir.chmod(0)
    try:
        with pytest.raises(PermissionError):
            inventory_tree(tree)
    finally:
        subdir.chmod(0o700)


@pytest.mark.parametrize("updated", [b"longer replacement", b"two\n"])
def test_file_changes_during_hashing_invalidate_inventory(tree, monkeypatch, updated):
    from protrelay.archive.inventory import inventory_tree

    member = tree / "data/a"
    os.utime(member, ns=(0, 0))
    original_digest = hashlib.file_digest

    def digest_after_write(stream, algorithm):
        member.write_bytes(updated)
        return original_digest(stream, algorithm)

    monkeypatch.setattr(hashlib, "file_digest", digest_after_write)
    with pytest.raises(ValueError, match="changed"):
        inventory_tree(tree)


@pytest.mark.parametrize("parent", [".", "data"])
def test_source_alias_cannot_make_restore_write_inside_the_archive(tree, parent):
    from pathlib import Path

    from protrelay.archive.inventory import inventory_tree, restore_tree

    alias = Path("//") / tree.relative_to("/")
    if not alias.exists() or not alias.samefile(tree):
        pytest.skip("The host uses a distinct double-slash namespace")
    manifest = inventory_tree(tree)
    dest = tree / parent / "restored"
    with pytest.raises(ValueError, match="isolated"):
        restore_tree(manifest, alias, dest)
    assert not dest.exists()
    assert inventory_tree(tree) == manifest

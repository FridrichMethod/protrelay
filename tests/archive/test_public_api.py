import hashlib

import pytest

from protrelay.archive import ByteIdentity, verify_file
from protrelay.contracts import Artifact


def test_worker_artifact_and_archive_member_can_share_the_same_bytes(tmp_path):
    primary = tmp_path / "result.txt"
    primary.write_bytes(b"result\n")
    alias = tmp_path / "worker-result.txt"
    alias.symlink_to(primary.name)
    artifact = Artifact.from_path("worker-result", alias)
    expected = ByteIdentity(7, hashlib.sha256(b"result\n").hexdigest())

    assert artifact.verify() == alias
    assert artifact.sha256 == expected.sha256
    assert verify_file(tmp_path, primary.name, expected) == primary
    with pytest.raises(ValueError):
        verify_file(tmp_path, alias.name, expected)

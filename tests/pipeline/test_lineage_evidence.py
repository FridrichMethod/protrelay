"""What `structure_lineage` says it verified: frozen statements or the files as they are now.

The results are the fixture results of the four producers (BoltzGen and PXDesign run their real
`prepare` and `collect`), the record comes from the real `ligandmpnn.prepare`. Fixture evidence
only: no native tool ran.
"""

import shutil
from pathlib import Path

import pytest

from protrelay.contracts import Artifact
from protrelay.pipeline import select_artifact
from protrelay.pipeline.handoff import (
    EVIDENCE,
    backbone_input,
    read_placeholder_receipt,
    structure_lineage,
)
from protrelay.tools.sequence import ligandmpnn


def handed(tmp_path, result, role="backbone", tool=None, **extra):
    """The record of a LigandMPNN call that was handed `role` of `result`, and the PDB it read."""
    selected = select_artifact(result, role=role)
    invocation = ligandmpnn.prepare(
        {
            **backbone_input(selected, tool=tool or result.tool),
            "seed": 1,
            "chains_to_design": ["A"],
            "runtime": {"source_dir": str(tmp_path / "s"), "assets": {"checkpoint": {"path": "w"}}},
            **extra,
        },
        tmp_path / "lm",
    )
    return ligandmpnn.read_conversion(invocation), Path(
        invocation.settings["resident"]["request"]["input"]
    )


def edit(path):
    """Change the bytes without making a document unreadable."""
    path.write_bytes(path.read_bytes() + b"\n")


def test_an_unchanged_original_is_verified_and_the_lineage_says_so(tmp_path, producers):
    result = producers.rfd4()
    record, pdb = handed(tmp_path, result)
    lineage = structure_lineage(result, record)
    assert EVIDENCE == ("frozen_receipt", "current_file_verified", "partial_file_verified")
    # the converted PDB is a recorded digest that the call did not hash: partial
    assert (lineage.evidence, lineage.verified) == ("partial_file_verified", ("backbone",))
    assert lineage.to_dict()["evidence"] == "partial_file_verified"
    assert lineage.to_dict()["verified"] == ["backbone"]
    assert lineage.pdb_sha256 == record.output["sha256"]
    with_pdb = structure_lineage(result, record, pdb=pdb)
    assert with_pdb.verified == ("backbone", "converted_pdb")
    assert with_pdb.evidence == "current_file_verified"
    assert with_pdb.to_dict()["evidence"] == "current_file_verified"


def test_a_modified_original_is_refused_as_the_artifact_refuses_it(tmp_path, producers):
    result = producers.rfd4()
    record, _ = handed(tmp_path, result)
    edit(Path(result.artifacts[0].path))
    with pytest.raises(ValueError, match="Content changed for backbone"):
        result.artifacts[0].verify()
    with pytest.raises(ValueError, match="Content changed for backbone"):
        structure_lineage(result, record)
    with pytest.raises(ValueError, match="Content changed for backbone"):
        structure_lineage(result, record, verify=True)


def test_a_missing_original_is_a_value_error_naming_the_role(tmp_path, producers):
    result = producers.rfd4()
    record, _ = handed(tmp_path, result)
    Path(result.artifacts[0].path).unlink()
    with pytest.raises(ValueError, match="role 'backbone' cannot be read"):
        structure_lineage(result, record)


def test_a_frozen_receipt_still_reads_and_says_it_checked_no_file(tmp_path, producers):
    result = producers.rfd4()
    record, _ = handed(tmp_path, result)
    checked = structure_lineage(result, record)
    edit(Path(result.artifacts[0].path))
    frozen = structure_lineage(result, record, verify=False)
    assert (frozen.evidence, frozen.verified) == ("frozen_receipt", ())
    assert frozen.to_dict() | {"evidence": None, "verified": None} == checked.to_dict() | {
        "evidence": None,
        "verified": None,
    }
    Path(result.artifacts[0].path).unlink()
    assert structure_lineage(result, record, verify=False).evidence == "frozen_receipt"


def test_the_evidence_follows_what_was_hashed_for_every_combination_of_verify_and_pdb(
    tmp_path, producers
):
    result = producers.rfd4()
    record, pdb = handed(tmp_path, result)
    said = {
        (verify, with_pdb): structure_lineage(
            result, record, verify=verify, pdb=pdb if with_pdb else None
        )
        for verify in (True, False)
        for with_pdb in (True, False)
    }
    assert {key: (v.evidence, v.verified) for key, v in said.items()} == {
        (True, True): ("current_file_verified", ("backbone", "converted_pdb")),
        (True, False): ("partial_file_verified", ("backbone",)),
        (False, True): ("partial_file_verified", ("converted_pdb",)),
        (False, False): ("frozen_receipt", ()),
    }
    assert all(v.evidence in EVIDENCE for v in said.values())
    # a converted PDB that changed is refused, not reported as partly verified
    edit(pdb)
    assert structure_lineage(result, record).evidence == "partial_file_verified"
    for verify in (True, False):
        with pytest.raises(ValueError, match="converted PDB differs from the output digest"):
            structure_lineage(result, record, verify=verify, pdb=pdb)


def test_the_statements_of_a_frozen_receipt_are_still_compared_with_the_record(tmp_path, producers):
    result = producers.rfd4()
    record, _ = handed(tmp_path, result)
    other = result.artifacts[0].__class__("backbone", result.artifacts[0].path, "0" * 64)
    changed = type(result)(result.member_id, result.tool, result.state, (other,), result.metadata)
    with pytest.raises(ValueError, match="describes another file than the result's artifact"):
        structure_lineage(changed, record, verify=False)


def test_the_converted_pdb_is_checked_only_when_it_is_handed_in(tmp_path, producers):
    result = producers.rfd4()
    record, pdb = handed(tmp_path, result)
    assert "converted_pdb" not in structure_lineage(result, record).verified
    assert structure_lineage(result, record, pdb=Artifact.from_path("pdb", pdb)).verified[-1] == (
        "converted_pdb"
    )
    edit(pdb)
    with pytest.raises(ValueError, match="converted PDB differs from the output digest"):
        structure_lineage(result, record, pdb=pdb)
    with pytest.raises(ValueError, match="converted PDB differs from the output digest"):
        structure_lineage(result, record, verify=False, pdb=pdb)
    with pytest.raises(ValueError, match="cannot be read"):
        structure_lineage(result, record, pdb=tmp_path / "gone.pdb")


@pytest.mark.parametrize("role", ["native_structure", "placeholder", "backbone"])
def test_every_file_of_a_placeholder_lineage_is_checked_against_its_bytes(
    tmp_path, producers, role
):
    result = producers.boltzgen(replaced=True)
    record, pdb = handed(tmp_path, result, structure={"chain_map": {"TT": "T"}})
    lineage = structure_lineage(result, record)
    assert lineage.mode == "placeholder" and lineage.evidence == "partial_file_verified"
    assert lineage.verified == ("backbone", "native_structure", "placeholder")
    full = structure_lineage(result, record, pdb=pdb)
    assert full.evidence == "current_file_verified"
    assert full.verified == ("backbone", "native_structure", "placeholder", "converted_pdb")
    edit(Path(select_artifact(result, role=role, verify=False).artifact.path))
    with pytest.raises(
        ValueError, match=f"Content changed for {role}|differs from the placeholder"
    ):
        structure_lineage(result, record)
    frozen = structure_lineage(result, record, verify=False)
    assert (frozen.evidence, frozen.verified, frozen.mode) == ("frozen_receipt", (), "placeholder")
    assert frozen.raw_native_sha256 == lineage.raw_native_sha256


def test_a_placeholder_receipt_is_read_without_hashing_when_verification_is_off(
    tmp_path, producers
):
    result = producers.boltzgen(replaced=True)
    receipt = select_artifact(result, role="placeholder", verify=False).artifact
    native = select_artifact(result, role="native_structure", verify=False).artifact
    trace = read_placeholder_receipt(receipt, native=native)
    assert trace.verified == ("native",)
    edit(Path(native.path))
    with pytest.raises(ValueError, match="Content changed for native_structure"):
        read_placeholder_receipt(receipt, native=native)
    frozen = read_placeholder_receipt(receipt, native=native, verify=False)
    assert frozen.verified == () and frozen.native_sha256 == native.sha256


def test_a_pxdesign_and_a_bindcraft2_lineage_report_their_evidence_too(tmp_path, producers):
    shutil.rmtree(tmp_path / "lm", ignore_errors=True)
    for make, role in (
        (producers.pxdesign, "backbone"),
        (producers.bindcraft2, "ranked_structure_1"),
    ):
        result = make()
        record, pdb = handed(tmp_path / result.tool, result, role=role, chains_to_design=["A"])
        assert structure_lineage(result, record, pdb=pdb).evidence == "current_file_verified"
        assert structure_lineage(result, record).evidence == "partial_file_verified"
        assert structure_lineage(result, record, verify=False).evidence == "frozen_receipt"

import hashlib
import sys
from pathlib import Path

import pytest

from protrelay.pipeline import sequence_view
from protrelay.runtime import run_resident
from protrelay.tools.sequence import ligandmpnn
from protrelay.tools.sequence.ligandmpnn import _resident_ligandmpnn as resident


def test_supplied_backbone_and_two_native_draws(tmp_path):
    pdb = tmp_path / "monomer.pdb"
    pdb.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\n"
        "ATOM      2  CA  PRO A   2       2.000   0.000   0.000  1.00 20.00           C\nEND\n"
    )
    spec = {
        "backbone": str(pdb),
        "source_dir": str(tmp_path),
        "checkpoint": str(tmp_path / "checkpoint"),
        "chains_to_design": ["A"],
        "fixed_residues": ["A1"],
        "seed": 12,
        "batch_size": 2,
    }
    invocation = ligandmpnn.prepare(spec, tmp_path / "run")
    assert "--fixed_residues" in invocation.argv and "A1" in invocation.argv
    assert invocation.argv[invocation.argv.index("--omit_AA") + 1] == ""
    assert ligandmpnn.collect(invocation, "M").state == "missing"
    fasta = Path(invocation.expected["sequences"])
    fasta.parent.mkdir(parents=True)
    fasta.write_text(">monomer, seed=12\nAP\n>monomer, id=1, seed=12\nAY\n")
    assert ligandmpnn.collect(invocation, "M").state == "failed"
    fasta.write_text(fasta.read_text() + ">monomer, id=2, seed=12\nAC\n")
    complete = fasta.read_text()
    fasta.write_text(complete.replace("id=2", "id=99"))
    invalid = ligandmpnn.collect(invocation, "M")
    assert invalid.state == "failed" and "draw ids differ from 1..2" in invalid.metadata["reason"]
    fasta.write_text(complete)
    result = ligandmpnn.collect(invocation, "M")
    assert result.state == "complete", result.metadata
    assert "draws" not in result.metadata
    assert [draw.sequences["A"] for draw in sequence_view(result).draws] == ["AY", "AC"]
    assert ligandmpnn.designed_sequences(result) == sequence_view(result)
    with pytest.raises(ValueError):
        ligandmpnn.prepare({**spec, "redesigned_residues": ["A1"]}, tmp_path)


def test_conditioning_changes_native_model_group(tmp_path, pdb_spec):
    backbone = Path(pdb_spec["backbone"])
    spec = {
        "backbone": str(backbone),
        "seed": 11,
        "chains_to_design": ["A"],
        "source_dir": str(tmp_path),
        "checkpoint": str(tmp_path / "checkpoint"),
    }

    def key(context):
        return ligandmpnn.prepare({**spec, "use_side_chain_context": context}, tmp_path).settings[
            "resident"
        ]["compatibility"]

    assert key(True) != key(False)


def test_prepare_records_the_requested_settings_and_the_model(tmp_path, pdb_spec):
    defaults = ligandmpnn.prepare(pdb_spec, tmp_path / "defaults").settings
    assert defaults["requested"] == {
        "seed": 12,
        "use_kernels": "auto",
        "use_side_chain_context": True,
        "omit_AA": "",
    }
    assert defaults["model"] == {"name": "ligand_mpnn"}
    stated = {
        "model_type": "soluble_mpnn",
        "use_kernels": False,
        "use_side_chain_context": False,
        "omit_AA": "CW",
    }
    settings = ligandmpnn.prepare({**pdb_spec, **stated}, tmp_path / "stated").settings
    assert settings["requested"] == {
        "seed": 12,
        "use_kernels": False,
        "use_side_chain_context": False,
        "omit_AA": "CW",
    }
    assert settings["model"] == {"name": "soluble_mpnn"}


@pytest.fixture
def pdb_spec(tmp_path):
    pdb = tmp_path / "monomer.pdb"
    pdb.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\nEND\n"
    )
    return {
        "backbone": str(pdb),
        "source_dir": str(tmp_path),
        "checkpoint": str(tmp_path / "checkpoint"),
        "chains_to_design": ["A"],
        "seed": 12,
    }


def test_a_direct_checkpoint_launches_against_its_bound_record(tmp_path, pdb_spec):
    checkpoint = Path(pdb_spec["checkpoint"])
    checkpoint.write_bytes(b"weights")
    record = {"path": str(checkpoint), "sha256": hashlib.sha256(b"weights").hexdigest(), "size": 7}
    binding = {"kind": "executable", "entrypoint": sys.executable, "assets": {"checkpoint": record}}
    inv = ligandmpnn.prepare({**pdb_spec, "use_kernels": False}, tmp_path / "run")
    request = inv.settings["resident"]["request"]
    assert "assets" not in request["runtime"]
    # The launcher verifies the record and starts the resident; no native model loads here.
    [run] = run_resident(binding, [inv], timeout=20)
    assert run.provenance["asset_digests"] == {"checkpoint": record["sha256"]}
    # The resident sees the launcher's merge and loads only the file of the bound record.
    other = tmp_path / "other.pt"
    other.write_bytes(b"weights")
    merged = {**request["runtime"], "assets": binding["assets"], "checkpoint": str(other)}
    with pytest.raises(ValueError, match="is not the bound record"):
        resident.Adapter({**request, "runtime": merged}, selection=object())


@pytest.mark.parametrize("chains", [[], "A", ["AA"], ["-"], ["A", 1], [None]])
def test_a_pdb_backbone_needs_single_character_chain_identifiers(tmp_path, pdb_spec, chains):
    with pytest.raises(ValueError, match="explicit PDB chain identifiers"):
        ligandmpnn.prepare({**pdb_spec, "chains_to_design": chains}, tmp_path / "run")


@pytest.mark.parametrize("key", ["fixed_residues", "redesigned_residues"])
@pytest.mark.parametrize("selector", ["A1x1", "1", "AA1", "A", "A1-", "A 1", 5])
def test_a_pdb_backbone_needs_chain_number_and_insertion_code_selectors(
    tmp_path, pdb_spec, key, selector
):
    with pytest.raises(ValueError, match="Residue selectors require PDB chain"):
        ligandmpnn.prepare({**pdb_spec, key: [selector]}, tmp_path / "run")


@pytest.mark.parametrize("selector", ["A1", "A-3", "B12C"])
def test_a_pdb_backbone_takes_native_selectors_unchanged(tmp_path, pdb_spec, selector):
    invocation = ligandmpnn.prepare({**pdb_spec, "fixed_residues": [selector]}, tmp_path / "run")
    assert invocation.argv[invocation.argv.index("--fixed_residues") + 1] == selector
    assert "structure_conversion" not in invocation.settings


def test_dir_and_star_import_list_the_declared_names_including_the_lazy_one():
    assert set(ligandmpnn.__all__) == {
        "ADAPTER_API",
        "HandoffRecord",
        "collect",
        "designed_sequences",
        "prepare",
        "read_conversion",
    }
    assert set(ligandmpnn.__all__) <= set(dir(ligandmpnn))
    assert dir(ligandmpnn) == sorted(dir(ligandmpnn))
    namespace: dict = {}
    exec("from protrelay.tools.sequence.ligandmpnn import *", namespace)  # noqa: S102
    assert {k for k in namespace if k != "__builtins__"} == set(ligandmpnn.__all__)
    assert namespace["ADAPTER_API"] is ligandmpnn.ADAPTER_API
    with pytest.raises(AttributeError, match="no attribute 'NOT_THERE'"):
        ligandmpnn.NOT_THERE  # noqa: B018

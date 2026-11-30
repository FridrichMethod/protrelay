from pathlib import Path

import pytest

from protrelay.tools.sequence import ligandmpnn


def test_supplied_backbone_and_two_native_draws(tmp_path):
    pdb = tmp_path / "monomer.pdb"
    pdb.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\nEND\n"
    )
    spec = dict(
        backbone=str(pdb),
        source_dir=str(tmp_path),
        checkpoint=str(tmp_path / "checkpoint"),
        chains_to_design=["A"],
        fixed_residues=["A1"],
        seed=12,
        batch_size=2,
    )
    invocation = ligandmpnn.prepare(spec, tmp_path / "run")
    assert "--fixed_residues" in invocation.argv and "A1" in invocation.argv
    assert invocation.argv[invocation.argv.index("--omit_AA") + 1] == ""
    assert ligandmpnn.collect(invocation, "M").state == "missing"
    fasta = Path(invocation.expected["sequences"])
    fasta.parent.mkdir(parents=True)
    fasta.write_text(">monomer, seed=12\nAP\n>monomer, id=1, seed=12\nAY\n")
    assert ligandmpnn.collect(invocation, "M").state == "failed"
    fasta.write_text(fasta.read_text() + ">monomer, id=2, seed=12\nAC\n")
    result = ligandmpnn.collect(invocation, "M")
    assert result.state == "complete"
    assert result.metadata["draws"] == ["AY", "AC"]
    with pytest.raises(ValueError):
        ligandmpnn.prepare({**spec, "redesigned_residues": ["A1"]}, tmp_path)


def test_conditioning_changes_native_model_group(tmp_path):
    backbone = tmp_path / "x.pdb"
    backbone.write_text("END\n")
    spec = dict(
        backbone=str(backbone),
        seed=11,
        chains_to_design=["H"],
        source_dir=str(tmp_path),
        checkpoint=str(tmp_path / "checkpoint"),
    )

    def key(context):
        return ligandmpnn.prepare(
            {**spec, "use_side_chain_context": context}, tmp_path
        ).settings["resident"]["compatibility"]

    assert key(True) != key(False)

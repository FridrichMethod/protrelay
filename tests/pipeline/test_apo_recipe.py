"""Offline cross-family fixture from supplied backbone via native sequence and fold files."""

import json
from pathlib import Path

from protrelay.contracts import Artifact, Component, Molecule
from protrelay.pipeline import prediction_id, sequence_view, stage_inputs
from protrelay.tools.fold import opendde
from protrelay.tools.sequence import ligandmpnn


def test_supplied_backbone_to_apo_fold_with_native_fixture_files(tmp_path):
    source = tmp_path / "supplied.pdb"
    source.write_text(
        "ATOM      1  CA  ALA A   1       1.000   0.000   0.000  1.00 90.00           C\n"
        "ATOM      2  CA  CYS A   2       2.000   0.000   0.000  1.00 90.00           C\nEND\n"
    )
    inputs = stage_inputs([Artifact.from_path("backbone", source)], ["backbone"])
    sequence = ligandmpnn.prepare(
        {
            "backbone": str(inputs["backbone"]),
            "chains_to_design": ["A"],
            "seed": 12,
            "runtime": {
                "source_dir": str(tmp_path / "standin"),
                "assets": {"checkpoint": {"path": str(tmp_path / "weights")}},
            },
        },
        tmp_path / "sequence",
    )
    generated = Path(sequence.expected["sequences"])
    generated.parent.mkdir(parents=True, exist_ok=True)
    generated.write_text(">supplied, seed=12\nAC\n>supplied, id=1, seed=12\nAQ\n")
    draws = ligandmpnn.collect(sequence, "draw-1")
    assert draws.state == "complete"
    assert stage_inputs(draws.artifacts, ["sequences"])["sequences"] == generated
    component = Component("A", "protein", sequence_view(draws).draw(0, 1).sequences["A"], "enzyme")
    apo = Molecule((component,))
    bound = Molecule((component, Component("B", "ligand", "MG", "cofactor")))
    settings = {"dtype": "fp32", "samples_per_seed": 1}
    identities = []
    for name, molecule in [("apo", apo), ("bound", bound)]:
        native = opendde.prepare(
            {"name": name, "molecule": molecule.to_dict(), "seed": 0, "settings": settings},
            tmp_path / name,
        )
        identities.append(
            prediction_id(molecule, {"model": "opendde-fixture", "seed": 0, **settings})
        )
        if name == "apo":
            cif = Path(native.expected["structure"])
            cif.parent.mkdir(parents=True, exist_ok=True)
            cif.write_text(
                "data_apo\nloop_\n_atom_site.auth_asym_id\n_atom_site.label_asym_id\n"
                "_atom_site.auth_seq_id\n_atom_site.label_comp_id\n_atom_site.label_atom_id\n"
                "_atom_site.B_iso_or_equiv\n_atom_site.type_symbol\n"
                "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
                "A A 1 ALA CA 90 C 0.0 0.0 0.0\nA A 2 GLN CA 90 C 3.8 0.0 0.0\n"
            )
            full = Path(native.expected["full_confidence"])
            full.parent.mkdir(parents=True, exist_ok=True)
            full.write_text(json.dumps({"atom_plddt": [0.9, 0.9]}))
            summary = Path(native.expected["confidence"])
            summary.parent.mkdir(parents=True, exist_ok=True)
            summary.write_text("{}")
            result = opendde.collect(native, "fold-1")
            assert result.state == "complete", result.metadata
            assert stage_inputs(result.artifacts, ["structure"])["structure"] == cif
    assert len(set(identities)) == 2

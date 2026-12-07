"""Direct preparation accepts local input paths without a deployment binding."""

import pytest

from protrelay import tools
from protrelay.execution.alignment import align
from protrelay.execution.worker import _prepare

PDB = "ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00 80.00           C\nEND\n"


def spec_for(tmp_path):
    pdb = tmp_path / "in" / "a.pdb"
    pdb.parent.mkdir()
    pdb.write_text(PDB)
    return {
        "backbone": str(pdb),
        "seed": 3,
        "chains_to_design": ["A"],
        "source_dir": str(tmp_path / "src"),
        "checkpoint": str(tmp_path / "ckpt"),
    }


def test_direct_prepare_without_a_binding_or_protocol_needs_no_alignment(tmp_path):
    spec = spec_for(tmp_path)
    inv = tools.adapter("ligandmpnn").prepare(spec, tmp_path / "work")
    assert inv.settings["requested"]["seed"] == 3
    assert align("ligandmpnn", spec, {}, None, inv) == []


def test_direct_prepare_accepts_a_directory_and_a_local_path(tmp_path):
    cif = tmp_path / "t.cif"
    cif.write_text("data_x\n")
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    spec = {
        "seed": 7,
        "model_snapshot": str(snapshot),
        "members": [{"member_id": "m", "annotated_cif": str(cif)}],
    }
    inv = tools.adapter("rfd4").prepare(spec, tmp_path / "work")
    assert inv.settings["replay"]["seed"] == 7


MOLECULE = {"components": [{"instance_id": "A", "kind": "protein", "value": "A", "role": "e"}]}


def test_a_partial_binding_is_not_an_installation_and_the_launcher_stays_the_authority(tmp_path):
    # No kind and no entrypoint: Binding.parse cannot build an installation from it, and the
    # early asset check must leave the refusal to the launcher.
    binding = {"assets": {"a": "/x"}, "native": {"assets": {"a": "/x"}}}
    spec = {"molecule": MOLECULE, "seed": 5, "settings": {"dtype": "fp32"}}
    inv = _prepare(
        tools.adapter("protenix"), spec, {}, binding, tmp_path / "work", {"dtype": "fp32"}
    )
    assert inv.settings["requested"]["seed"] == 5
    from protrelay.runtime import run_resident

    with pytest.raises((TypeError, ValueError)):
        run_resident(binding, [inv], timeout=5)

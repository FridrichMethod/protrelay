"""Members share one resident exactly when the values their model load depends on agree.

Fixture evidence only: each row prepares two members with the real adapter on CPU and
compares the group key the launcher computes from them; no native process starts.
"""

import json

import gemmi
import pytest

from protrelay import revisions
from protrelay.contracts import file_digest
from protrelay.runtime.launch import _key
from protrelay.tools.design import bindcraft2, boltzgen, pxdesign
from protrelay.tools.ensemble import bioemu2
from protrelay.tools.fold import boltz, esmfold2, opendde, protenix
from protrelay.tools.sequence import ligandmpnn
from protrelay.tools.stability import absolute_stability as stability

MOLECULE = {"components": [{"instance_id": "A", "kind": "protein", "value": "A", "role": "e"}]}


def fold(tmp, *, msa=False, templates=False, constraint=False, **settings):
    spec = {"molecule": MOLECULE, "seed": 3, "settings": settings}
    if msa:
        a3m = tmp / "a.a3m"
        a3m.write_text(">query\nA\n>homolog\nG\n")
        spec["msa"] = {"A": {"unpaired": str(a3m)}}
    if templates:
        template = tmp / "template.json"
        template.write_text(
            json.dumps([{"mmcif": "data_t", "queryIndices": [0], "templateIndices": [0]}])
        )
        spec["templates"] = {"A": str(template)}
    if constraint:
        spec["constraint"] = {"contact": []}
    return spec


def boltzgen_spec(tmp, *, checkpoint="checkpoint", **sampling):
    runtime = {k: str(tmp / k) for k in ("folding_checkpoint", "moldir", "cache")}
    return {
        "seed": 7,
        "member_id": "m",
        "runtime": {**runtime, "checkpoint": str(tmp / checkpoint)},
        "native": {"entities": [{"protein": {"id": "X", "sequence": "1"}}]},
        **sampling,
    }


def pxdesign_spec(tmp, **settings):
    return {
        "seed": 21,
        "member_id": "p",
        "binder_length": 1,
        "native": [{"name": "test", "sequences": []}],
        "runtime": {"data_dir": str(tmp / "data"), "checkpoints": str(tmp / "weights")},
        **settings,
    }


def bindcraft2_spec(tmp, *, endpoint="generation", design_models=(0,)):
    target = tmp / "target.cif"
    model, chain, residue = gemmi.Model(1), gemmi.Chain("X"), gemmi.Residue()
    residue.name, residue.seqid = "ALA", gemmi.SeqId(1, " ")
    for i, name in enumerate(("N", "CA", "C", "O")):
        atom = gemmi.Atom()
        atom.name, atom.element, atom.pos = name, gemmi.Element(name[0]), gemmi.Position(i, 0, 0)
        residue.add_atom(atom)
    chain.add_residue(residue)
    model.add_chain(chain)
    coordinates = gemmi.Structure()
    coordinates.add_model(model)
    coordinates.make_mmcif_document().write_file(str(target))
    return {
        "seed": 13,
        "member_id": "m",
        "endpoint": endpoint,
        "native": {
            "max_trajectories": 1,
            "targets": [{"target_path": str(target)}],
            "design_models": list(design_models),
        },
        "runtime": {
            "source_dir": "/src",
            "source_sha": "revision",
            "af_params_dir": "/af",
            "mpnn_checkpoint": "/weights/mpnn.npz",
            "asset_inventory": {"af": {"path": "/af/a.npz", "sha256": "a" * 64, "size": 5}},
        },
    }


def ligandmpnn_spec(tmp, **settings):
    backbone = tmp / "monomer.pdb"
    backbone.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\nEND\n"
    )
    return {
        "backbone": str(backbone),
        "source_dir": str(tmp),
        "checkpoint": str(tmp / "checkpoint"),
        "chains_to_design": ["A"],
        "seed": 12,
        **settings,
    }


def bioemu2_spec(tmp, **profile):
    revision = revisions.lock("bioemu2").revisions[0]
    reference = tmp / "reference.cif"
    reference.write_text("data_model\n")
    chemistry = tmp / "mapping.json"
    chemistry.write_text(
        json.dumps(
            {"source_sha256": file_digest(reference), "atom_order": [["A", 1, "ALA", "CA", "C"]]}
        )
    )
    a3m = tmp / "a.a3m"
    a3m.write_text(">query\nA\n")
    assets = {
        role: {"sha256": revision.artifact(name)["sha256"], "size": 1}
        for role, name in (("checkpoint", "checkpoint.ckpt"), ("config", "config.yaml"))
    }
    return {
        "components": MOLECULE["components"],
        "msa": {"A": str(a3m)},
        "reference_structure": str(reference),
        "chemistry_contract": str(chemistry),
        "runtime": {k: str(tmp / k) for k in ("source_dir", "checkpoint_path", "ccd_cache")},
        "model_identity": {"source_sha": revision.sha, "assets": assets},
        "profile": {
            "seeds": [7],
            "mode": "equilibrium",
            "samples_per_seed": 4,
            "lag_time_ns": 10.0,
            "trajectory_steps": 2,
            "num_steps": 5,
            "batch_size": 2,
            **profile,
        },
    }


def stability_spec(tmp, **settings):
    structure = tmp / "protein.pdb"
    structure.write_text("END\n")
    return {
        "structure": str(structure),
        "variant": "esm3dg",
        "weights": str(tmp),
        "cache": str(tmp),
        "chain": "C",
        **settings,
    }


def members(tmp_path, adapter, spec, change):
    """Prepare one member from the base specification and one with ``change`` applied."""
    first = adapter.prepare(spec(tmp_path), tmp_path / "member-1")
    return first, adapter.prepare(spec(tmp_path, **change), tmp_path / "member-2")


@pytest.mark.parametrize(
    ("adapter", "spec", "change"),
    [
        (boltz, fold, {"dtype": "fp32"}),
        (boltz, fold, {"num_cycles": 4}),
        (boltz, fold, {"num_steps": 20}),
        (boltz, fold, {"use_potentials": False}),
        (esmfold2, fold, {"dtype": "fp32"}),
        (esmfold2, fold, {"num_cycles": 4}),
        (esmfold2, fold, {"num_steps": 20}),
        (protenix, fold, {"dtype": "fp32"}),
        (protenix, fold, {"num_cycles": 4}),
        (protenix, fold, {"num_steps": 20}),
        (protenix, fold, {"msa": True}),
        (protenix, fold, {"templates": True}),
        (opendde, fold, {"dtype": "fp32"}),
        (opendde, fold, {"num_cycles": 4}),
        (opendde, fold, {"num_steps": 20}),
        (opendde, fold, {"msa": True}),
        (boltzgen, boltzgen_spec, {"checkpoint": "adherence"}),
        (boltzgen, boltzgen_spec, {"sampling_steps": 12}),
        (pxdesign, pxdesign_spec, {"dtype": "fp32"}),
        (bindcraft2, bindcraft2_spec, {"endpoint": "ranked"}),
        (bindcraft2, bindcraft2_spec, {"design_models": (1,)}),
        (ligandmpnn, ligandmpnn_spec, {"model_type": "soluble_mpnn"}),
        (ligandmpnn, ligandmpnn_spec, {"use_side_chain_context": False}),
        (bioemu2, bioemu2_spec, {"precision": "32-true"}),
        (stability, stability_spec, {"ensemble": "plain"}),
    ],
)
def test_a_load_time_value_starts_another_resident(tmp_path, adapter, spec, change):
    first, second = members(tmp_path, adapter, spec, change)
    assert _key(first) != _key(second)


@pytest.mark.parametrize(
    ("adapter", "spec", "change"),
    [
        (boltz, fold, {"samples_per_seed": 4}),
        (boltz, fold, {"max_parallel_samples": 2}),
        (esmfold2, fold, {"samples_per_seed": 4}),
        (protenix, fold, {"samples_per_seed": 4}),
        (opendde, fold, {"samples_per_seed": 4}),
        (opendde, fold, {"constraint": True}),
        (pxdesign, pxdesign_spec, {"num_steps": 8}),
        (ligandmpnn, ligandmpnn_spec, {"omit_AA": "CW"}),
        (stability, stability_spec, {"chain": "D"}),
        (bioemu2, bioemu2_spec, {"mode": "propagation"}),
        (bioemu2, bioemu2_spec, {"num_steps": 8}),
    ],
)
def test_a_per_task_value_shares_the_resident(tmp_path, adapter, spec, change):
    first, second = members(tmp_path, adapter, spec, change)
    # The value reaches the prepared member, and the two members still share one group.
    stated = [
        json.dumps(member.settings, sort_keys=True).replace(str(tmp_path / name), "")
        for member, name in ((first, "member-1"), (second, "member-2"))
    ]
    assert stated[0] != stated[1]
    assert _key(first) == _key(second)

import pytest

from protrelay.tools.ensemble.bioemu2 import native_system, validate_profile


def test_native_entities_keep_multiplicity():
    components = [
        {"instance_id": c, "kind": k, "value": v, "role": role}
        for c, k, v, role in [
            ("A", "protein", "AAG", "left"),
            ("B", "protein", "AAG", "right"),
            ("L", "ligand", "ATP", "bound_left"),
            ("M", "ligand", "ATP", "bound_right"),
        ]
    ]
    assert [e["asym_ids"] for e in native_system(components)["entities"]] == [
        ["A"],
        ["B"],
        ["L"],
        ["M"],
    ]


def test_overlapping_rng_groups():
    profile = {
        "mode": "equilibrium",
        "num_steps": 10,
        "seeds": [1, 2],
        "batch_size": 2,
        "samples_per_seed": 4,
    }
    with pytest.raises(ValueError, match="overlap"):
        validate_profile(profile)
    assert validate_profile({**profile, "seeds": [1, 3]})["samples_per_seed"] == 4


def test_ensemble_preparation_and_complete_raw_collection(tmp_path):
    import json
    from pathlib import Path

    import numpy as np

    from protrelay import revisions
    from protrelay.contracts import file_digest
    from protrelay.tools.ensemble import bioemu2

    revision = revisions.lock("bioemu2").revisions[0]
    source_sha = revision.sha
    source = tmp_path / "reference.cif"
    source.write_text("data_model\n")
    atoms = [["A", 1, "ALA", "CA", "C"]]
    chemistry = tmp_path / "mapping.json"
    chemistry.write_text(
        json.dumps({"source_sha256": file_digest(source), "atom_order": atoms})
    )
    msa = tmp_path / "a.a3m"
    msa.write_text(">query\nA\n")
    spec = {
        "components": [
            {"instance_id": "A", "kind": "protein", "value": "A", "role": "probe"}
        ],
        "msa": {"A": str(msa)},
        "reference_structure": str(source),
        "chemistry_contract": str(chemistry),
        "runtime": {
            k: str(tmp_path / k) for k in ("source_dir", "checkpoint_path", "ccd_cache")
        },
        "model_identity": {
            "source_sha": source_sha,
            "assets": {
                role: {"sha256": revision.artifact(name)["sha256"], "size": 1}
                for role, name in (("checkpoint", "checkpoint.ckpt"), ("config", "config.yaml"))
            },
        },
        "profile": {
            "seeds": [123],
            "mode": "propagation",
            "lag_time_ns": 10.0,
            "trajectory_steps": 2,
            "num_steps": 5,
            "batch_size": 1,
        },
    }
    inv = bioemu2.prepare(spec, tmp_path / "run")
    # The envelope states every declared setting prepare applied and the model identity;
    # propagation applies no samples_per_seed and this identity names no model.
    assert inv.settings["requested"] == {
        "dtype": "bf16-mixed",
        "seed": 123,
        "seeds": [123],
        "mode": "propagation",
        "num_steps": 5,
        "batch_size": 1,
    }
    assert inv.settings["model"] == {"source_sha": source_sha}
    equilibrium = bioemu2.prepare(
        {
            **spec,
            "model_identity": {**spec["model_identity"], "name": "bioemu2-preview"},
            "profile": {
                "precision": "32-true",
                "seeds": [7, 11],
                "mode": "equilibrium",
                "samples_per_seed": 4,
                "num_steps": 5,
                "batch_size": 2,
            },
        },
        tmp_path / "equilibrium",
    )
    assert equilibrium.settings["requested"] == {
        "dtype": "32-true",
        "seed": 7,
        "seeds": [7, 11],
        "mode": "equilibrium",
        "num_steps": 5,
        "batch_size": 2,
        "samples_per_seed": 4,
    }
    assert equilibrium.settings["model"] == {"name": "bioemu2-preview", "source_sha": source_sha}
    assert bioemu2.collect(inv, "m").state == "missing"
    directory = Path(inv.expected["123/coordinates.npz"]).parent
    directory.mkdir(parents=True)
    (directory / "atoms.json").write_text(json.dumps({"atom_order": atoms}))
    (directory / "physicality.json").write_text(
        json.dumps([{"frame": i, "status": "passed", "reason": None} for i in range(3)])
    )
    for name in ["samples.xtc", "topology.cif"]:
        (directory / name).write_text("fixture")
    profile = json.loads(Path(inv.settings["request"]).read_text())["profile"]
    Path(inv.expected["receipt"]).write_text(
        json.dumps(
            {
                "request_sha256": inv.settings["request_sha256"],
                "source_sha": source_sha,
                "resolved_profile": profile,
                "runs": [{"seed": 123, "raw_frames": 3}],
            }
        )
    )

    def frames(times):
        np.savez(
            directory / "coordinates.npz",
            coordinates_nm=np.zeros((3, 1, 3)),
            time_ps=times,
            reference_nm=np.zeros((1, 3)),
        )

    frames([0, 10000, 20000])
    assert bioemu2.collect(inv, "m").state == "complete"
    # Readback takes the atom count from the atoms.json beside the frames.
    chemistry.unlink()
    assert bioemu2.collect(inv, "m").state == "complete"
    (directory / "atoms.json").write_text(json.dumps({"atom_order": atoms * 2}))
    result = bioemu2.collect(inv, "m")
    assert result.state == "failed"
    assert result.metadata["reason"] == "Invalid BioEmu2 reference coordinates"
    (directory / "atoms.json").write_text(json.dumps({"atom_order": atoms}))
    frames([0, 1, 2])
    assert bioemu2.collect(inv, "m").state == "failed"

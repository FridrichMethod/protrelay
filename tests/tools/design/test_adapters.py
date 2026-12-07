"""Exercise native request and output protocols with synthetic coordinates."""

import csv
import json
from pathlib import Path

import gemmi
import pytest

from protrelay.contracts import file_digest
from protrelay.tools.design import bindcraft2, boltzgen, pxdesign, rfd4


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return path


def structure(path, name="ALA", chain_id="X", *, annotations=False):
    model = gemmi.Model(1)
    chain = gemmi.Chain(chain_id)
    residue = gemmi.Residue()
    residue.name = name
    residue.seqid = gemmi.SeqId(1, " ")
    for i, label in enumerate(("N", "CA", "C", "O")):
        atom = gemmi.Atom()
        atom.name = label
        atom.element = gemmi.Element(label[0])
        atom.pos = gemmi.Position(i, i * 0.5, 0)
        residue.add_atom(atom)
    chain.add_residue(residue)
    model.add_chain(chain)
    coordinates = gemmi.Structure()
    coordinates.name = "synthetic"
    coordinates.add_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = coordinates.make_mmcif_document()
    block = doc.sole_block()
    if annotations:
        category = block.get_mmcif_category("_atom_site.")
        category["annotation_src-component_1_atom"] = [False] * len(category["id"])
        block.set_mmcif_category("_atom_site.", category)
    doc.write_file(str(path))
    return path


def test_ordered_native_restart_and_reordered_collection(tmp_path):
    source = structure(tmp_path / "template.cif")
    spec = {
        "seed": 34,
        "model_snapshot": str(tmp_path),
        "batch_size": 2,
        "members": [
            {"member_id": "second", "requested_seed": 34, "annotated_cif": source},
            {"member_id": "first", "requested_seed": 97, "annotated_cif": source},
        ],
    }
    prepared = rfd4.prepare(spec, tmp_path / "a")
    duplicate = rfd4.prepare(spec, tmp_path / "b")
    assert duplicate.settings["replay_id"] == prepared.settings["replay_id"]
    changed_width = rfd4.prepare({**spec, "batch_size": 1}, tmp_path / "c")
    assert changed_width.settings["replay_id"] != prepared.settings["replay_id"]
    with pytest.raises(ValueError, match="seed"):
        rfd4.prepare({**spec, "members": spec["members"][::-1]}, tmp_path / "d")
    names = [m["example"] for m in prepared.settings["members"]]
    work = Path(prepared.cwd)
    write(work / "hydra/.hydra/config.yaml", {"seed": 34, "batch_size": 2})
    observation = {
        "checkpoint_loads": 1,
        "events": [],
        "native_batches": [
            {
                "example_ids": names,
                "batch_index": 0,
                "tokens_per_member": [12, 9],
                "padded_tokens": 12,
                "precision": "bf16",
            }
        ],
    }
    write(work / "batches.json", observation)
    for name in names:
        stem = name + "_job0"
        structure(work / "native" / stem / (stem + "_generated.cif"), annotations=True)
    result = rfd4.collect(prepared, "first")
    assert (
        result.state,
        result.metadata["position"],
        result.metadata["requested_seed"],
        result.metadata["sequence"],
    ) == ("complete", 1, 97, "A")
    assert rfd4.collect(prepared, "second").metadata["position"] == 0
    assert rfd4.collect(prepared, "first") == result
    observation["native_batches"][0]["example_ids"] = names[::-1]
    write(work / "batches.json", observation)
    assert rfd4.collect(prepared, "first").state == "failed"
    assert rfd4.collect(duplicate, "first").state == "missing"


def test_boltzgen_design_only_and_missing_evidence(tmp_path):
    rt = {
        k: str(tmp_path / k)
        for k in ["checkpoint", "folding_checkpoint", "moldir", "cache"]
    }
    spec = {
        "seed": 7,
        "member_id": "m",
        "runtime": rt,
        "native": {"entities": [{"protein": {"id": "X", "sequence": "1"}}]},
    }
    prepared = boltzgen.prepare(spec, tmp_path / "w")
    assert prepared.argv[prepared.argv.index("--steps") + 1] == "design"
    assert "--skip_inverse_folding" in prepared.argv
    structure(Path(prepared.expected["native"]) / "intermediate_designs/m.cif")
    assert boltzgen.collect(prepared, "m").state == "missing"
    proof = {
        "schema_version": 2,
        "status": "complete",
        "protocol": "boltzgen-design-only-v1",
        "configured_steps": ["design"],
        "completed_steps": ["design"],
        "inverse_folding_enabled": False,
        "asset_resolution_scope": "native-configuration",
        "downloads_allowed": False,
        "design_checkpoint": rt["checkpoint"],
        "resolved_assets": [rt["checkpoint"], rt["folding_checkpoint"], rt["moldir"]],
    }
    write(Path(prepared.expected["protocol"]), proof)
    assert boltzgen.collect(prepared, "m").state == "complete"
    write(Path(prepared.expected["protocol"]), {**proof, "completed_steps": []})
    assert boltzgen.collect(prepared, "m").state == "failed"


def test_boltzgen_prepare_records_typed_settings_and_groups_by_its_sampling(tmp_path):
    from protrelay import revisions

    rt = {k: str(tmp_path / k) for k in ("checkpoint", "folding_checkpoint", "moldir", "cache")}
    spec = {
        "seed": 7,
        "member_id": "m",
        "runtime": rt,
        "native": {"entities": [{"protein": {"id": "X", "sequence": "1"}}]},
    }
    default = boltzgen.prepare(spec, tmp_path / "default")
    assert default.settings["requested"] == {"dtype": "bf16", "use_kernels": "auto", "seed": 7}
    assert default.settings["model"] == {"source_sha": None}
    sha = revisions.lock("boltzgen").revisions[0].sha
    sampling = {"step_scale": 1.5, "noise_scale": 2.0, "sampling_steps": 12, "recycling_steps": 2}
    stated = boltzgen.prepare(
        {**spec, **sampling, "sampling_steps": 12.0, "runtime": {**rt, "source_sha": sha}},
        tmp_path / "stated",
    )
    requested = stated.settings["requested"]
    assert requested == {"dtype": "bf16", "use_kernels": "auto", "seed": 7, **sampling}
    assert type(requested["sampling_steps"]) is int
    assert stated.settings["model"] == {"source_sha": sha}
    # The sampling settings reach the native process only on its command line, so members
    # that differ in them get different resident groups.
    compatibility = stated.settings["resident"]["compatibility"]
    assert {k: compatibility[k] for k in sampling} == sampling
    assert default.settings["resident"]["compatibility"] == {
        **compatibility,
        **dict.fromkeys(sampling),
    }


def test_pxdesign_native_placeholder(tmp_path):
    spec = {
        "seed": 21,
        "member_id": "p",
        "binder_length": 1,
        "native": [{"name": "test", "sequences": []}],
        "runtime": {"data_dir": "/data", "checkpoints": "/weights"},
    }
    invocation = pxdesign.prepare(spec, tmp_path / "w")
    assert invocation.settings["requested"] == {
        "dtype": "bf16",
        "num_steps": 400,
        "use_kernels": "auto",
        "seed": 21,
    }
    assert invocation.settings["model"] == {"name": "pxdesign_v0.1.0"}
    chosen = {"dtype": "fp32", "num_steps": 8, "use_kernels": False}
    explicit = pxdesign.prepare({**spec, **chosen}, tmp_path / "explicit")
    assert explicit.settings["requested"] == {**chosen, "seed": 21}
    native = structure(Path(invocation.expected["native"]) / "sample.cif", "xpb")
    original = native.read_bytes()
    result = pxdesign.collect(invocation, "p")
    assert result.state == "complete", result.metadata
    (backbone,) = [a for a in result.artifacts if a.role == "backbone"]
    assert gemmi.read_structure(str(backbone.verify()))[0]["X"][0].name == "GLY"
    assert (
        native.read_bytes() == original and result.metadata["sequence_is_placeholder"]
    )
    assert pxdesign.collect(invocation, "p") == result


def test_bc2_native_rejection_has_an_observed_trajectory(tmp_path):
    target = structure(tmp_path / "context.cif")
    spec = {
        "seed": 13,
        "member_id": "m",
        "native": {"max_trajectories": 1, "targets": [{"target_path": str(target)}]},
        "runtime": {
            "source_dir": "/src",
            "source_sha": "revision",
            "af_params_dir": "/af",
            "mpnn_checkpoint": "/weights/mpnn.npz",
            "assets": {"af": {"path": "/af/example.npz", "sha256": "a" * 64, "size": 5}},
        },
    }
    invocation = bindcraft2.prepare(spec, tmp_path / "attempt")
    assert invocation.settings["requested"] == {
        "seed": 13,
        "endpoint": "generation",
        "use_kernels": "auto",
    }
    assert invocation.settings["model"] == {"source_sha": "revision"}
    ranked = bindcraft2.prepare(
        {**spec, "endpoint": "ranked", "use_kernels": False}, tmp_path / "ranked"
    )
    assert ranked.settings["requested"] == {"seed": 13, "endpoint": "ranked", "use_kernels": False}
    assert bindcraft2.collect(invocation, "m").state == "missing"
    native = Path(invocation.expected["native"])
    table = native / "1_Trajectories/!_Trajectories.csv"
    table.parent.mkdir(parents=True)
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, ["design", "hash", "terminated"])
        writer.writeheader()
        writer.writerow(
            {"design": "try1", "hash": "abc", "terminated": "design_filter"}
        )
    write(native / ".campaign_state.json", {"trajectories": 1, "accepted": 0})
    write(native / "campaign_metadata.json", {"revision": "revision"})
    proof = {
        "native_exit_code": 0,
        "seed": 13,
        "source_sha": "revision",
        "trajectory_calls": [{"terminated": "design_filter"}],
    }
    write(Path(invocation.expected["receipt"]), proof)
    rejected = bindcraft2.collect(invocation, "m")
    assert (
        rejected.state == "rejected"
        and rejected.metadata["termination"] == "design_filter"
    )
    write(Path(invocation.expected["receipt"]), {**proof, "native_exit_code": 2})
    assert bindcraft2.collect(invocation, "m").state == "failed"


def test_rfd4_relocated_contract_has_the_same_replay_unit(tmp_path):
    from protrelay.contracts import file_digest

    native = structure(tmp_path / "original.cif")
    copied = tmp_path / "at-another-site.cif"
    copied.write_bytes(native.read_bytes())
    digest = file_digest(native)

    def spec(path, dtype):
        contract = {
            "source_inventory": {"source": {"path": str(path), "sha256": digest}},
            "params": {
                "motif_mapping": {"reference": {"path": str(path), "sha256": digest}}
            },
        }
        example = {
            "input_as_annotated_cif": True,
            "input": str(path),
            "conditions": {"C_SEQ": []},
            "contig": "BINDER:1-1",
        }
        return {
            "member_id": "p",
            "source_spec": {"ex": example},
            "contract": contract,
            "seed": 3,
            "dtype": dtype,
            "model_snapshot": str(tmp_path),
        }

    original = rfd4.prepare(spec(native, "bf16"), tmp_path / "a")
    relocated = rfd4.prepare(spec(copied, "bf16"), tmp_path / "b")
    other_dtype = rfd4.prepare(spec(copied, "fp32"), tmp_path / "c")
    assert original.settings["replay_id"] == relocated.settings["replay_id"]
    assert original.settings["replay_id"] != other_dtype.settings["replay_id"]


@pytest.mark.parametrize(("field", "value"), [("occupancy", "nan"), ("B_iso_or_equiv", "inf")])
def test_native_writer_checkpoint_survives_an_unfinished_sibling(tmp_path, field, value):
    from protrelay.tools.design.rfd4._rfd4_shard_observer import complete_example

    native = structure(tmp_path / "in.cif")
    inv = rfd4.prepare(
        {
            "seed": 2,
            "batch_size": 2,
            "model_snapshot": str(tmp_path),
            "members": [
                {"member_id": key, "annotated_cif": native} for key in ("a", "b")
            ],
        },
        tmp_path / "run",
    )
    out = Path(inv.cwd)
    names = [m["example"] for m in inv.settings["members"]]
    receipt = {
        "schema_version": 2,
        "checkpoint_loads": 1,
        "completed": {},
        "events": [],
        "native_batches": [
            {
                "batch_index": 0,
                "example_ids": names,
                "tokens_per_member": [1, 1],
                "padded_tokens": 1,
                "precision": "bf16",
            }
        ],
    }
    paths = []
    for name in names:
        stem = name + "_job0"
        paths.append(
            structure(
                out / "native" / stem / (stem + "_generated.cif"), annotations=True
            )
        )
    config = json.loads((out / "generate.json").read_bytes())
    # The native writer uses a literal nan for an atom with no input B factor.
    doc = gemmi.cif.read(str(paths[0]))
    doc.sole_block().find_values("_atom_site.B_iso_or_equiv")[0] = "nan"
    doc.write_file(str(paths[0]))
    native_bytes = paths[0].read_bytes()
    write(out / "hydra/.hydra/config.yaml", {"batch_size": 2, "seed": 2})
    complete_example(
        config, receipt, out / "batches.json", None, names[0] + "_job0", paths[0]
    )
    assert paths[0].read_bytes() == native_bytes
    assert not paths[0].with_suffix(".cif.vendor").exists()
    assert rfd4.collect(inv, "a").state == "complete"
    assert rfd4.collect(inv, "b").state == "missing"
    paths[0].write_bytes(paths[0].read_bytes() + b"\n")
    assert rfd4.collect(inv, "a").state == "failed"
    # A completed writer can still have emitted an invalid atom field.
    doc = gemmi.cif.read(str(paths[1]))
    doc.sole_block().find_values("_atom_site." + field)[0] = value
    doc.write_file(str(paths[1]))
    complete_example(config, receipt, out / "batches.json", None, names[1] + "_job0", paths[1])
    invalid = rfd4.collect(inv, "b")
    assert invalid.state == "failed" and field in invalid.metadata["reason"]


@pytest.mark.parametrize("changed", ["checkpoint", "folding_checkpoint", "moldir"])
def test_boltzgen_registered_native_assets(tmp_path, changed):
    assets = {}
    for role in ("checkpoint", "folding_checkpoint", "moldir"):
        blob = tmp_path / ("blob-" + role)
        blob.write_bytes(role.encode())
        assets[role] = {"path": str(blob), "sha256": file_digest(blob), "size": len(role)}
    design_alias = tmp_path / "design.ckpt"
    design_alias.symlink_to(assets["checkpoint"]["path"])
    folding_copy = tmp_path / "folding.ckpt"
    folding_copy.write_bytes(Path(assets["folding_checkpoint"]["path"]).read_bytes())
    molecules = tmp_path / "mols.zip"
    molecules.symlink_to(assets["moldir"]["path"])
    rt = {
        "assets": assets,
        "checkpoint": str(design_alias),
        "folding_checkpoint": str(folding_copy),
        "moldir": str(molecules),
        "cache": str(tmp_path / "independent-cache"),
    }
    controls = {
        "mode": "soft",
        "geometry": "G0",
        "fixed_atoms": [],
        "target_chains": ["X"],
        "motif_residues": [],
    }
    spec = {
        "seed": 1,
        "member_id": "d",
        "runtime": rt,
        "controls": controls,
        "native": {"entities": [{"protein": {"id": "X", "sequence": "3"}}]},
    }
    inv = boltzgen.prepare(spec, tmp_path / "ok")
    assert inv.argv[inv.argv.index("--moldir") + 1] == str(molecules)
    used = json.loads((Path(inv.cwd) / "controls.json").read_text())
    assert used["adapter_sha256"]["_boltzgen_hard.py"] == file_digest(
        Path(boltzgen.__file__).with_name("_boltzgen_hard.py")
    )
    wrong = tmp_path / "different"
    wrong.write_bytes(b"?" * len(changed))
    rt[changed] = str(wrong)
    with pytest.raises(ValueError, match=changed):
        boltzgen.prepare(spec, tmp_path / "wrong")


@pytest.mark.parametrize(
    "changed",
    [
        "checkpoint",
        "evaluator/mini_tmpl",
        "ccd/clusters-by-entity-40.txt",
        "ccd/components.v20240608.cif.rdkit_mol.pkl",
    ],
)
def test_pxdesign_uses_registered_files_inside_available_caches(tmp_path, changed):
    from protrelay.tools.design.pxdesign._paths import native_assets

    data, models, bound = (tmp_path / n for n in ("ccd", "weights", "objects"))
    for d in (data, models, bound):
        d.mkdir()
    paths = native_assets(models, data)
    declared = {}
    for role, filename in paths.items():
        blob = bound / role.replace("/", "_")
        blob.write_bytes(role.encode())
        if role == "checkpoint":
            filename.symlink_to(blob)
        else:
            filename.write_bytes(blob.read_bytes())
        declared[role] = {"path": str(blob), "sha256": file_digest(blob), "size": len(role)}
    spec = {
        "seed": 1,
        "member_id": "p",
        "binder_length": 3,
        "native": [{"name": "demo"}],
        "runtime": {
            "data_dir": str(data),
            "checkpoints": str(models),
            "assets": declared,
        },
    }
    assert pxdesign.prepare(spec, tmp_path / "ok").tool == "pxdesign"
    path = paths[changed]
    if path.is_symlink():
        path.unlink()
    path.write_bytes(b"x" * len(changed))
    with pytest.raises(ValueError, match="differs"):
        pxdesign.prepare(spec, tmp_path / "mismatch")


def test_rfd4_cannot_override_bound_model_directory(tmp_path):
    spec = {
        "seed": 1, "member_id": "m", "annotated_cif": "/unused",
        "runtime": {"bundle_dir": str(tmp_path / "bound")},
        "model_snapshot": str(tmp_path / "other"),
    }
    with pytest.raises(ValueError, match="model_snapshot differs from runtime.bundle_dir"):
        rfd4.prepare(spec, tmp_path / "run")


def test_rfd4_captures_a_supplied_kernel_decision_in_the_attempt_and_replay(tmp_path):
    from protrelay.contracts import file_digest

    selection = tmp_path / "external.json"
    decision = {
        "device": {"uuid": "device"}, "requested_dtype": "bf16", "selected_dtype": "fp32",
        "reference_smoke_ok": True, "selected_kernel_backend": "reference",
    }
    write(selection, decision)
    spec = {
        "member_id": "m", "seed": 7, "dtype": "bf16",
        "annotated_cif": str(structure(tmp_path / "input.cif")),
        "model_snapshot": str(tmp_path / "bound"), "kernel_selection": str(selection),
    }
    invocation = rfd4.prepare(spec, tmp_path / "first")
    copied = Path(json.loads(Path(invocation.argv[1]).read_text())["kernel_selection"])
    assert copied.parent == Path(invocation.cwd)
    assert copied.read_bytes() == selection.read_bytes()
    assert invocation.settings["replay"]["kernel_selection_sha256"] == file_digest(selection)
    write(selection, {**decision, "device": {"uuid": "another-device"}})
    another = rfd4.prepare(spec, tmp_path / "second")
    assert another.settings["replay_id"] != invocation.settings["replay_id"]
    write(selection, {**decision, "requested_dtype": "fp32"})
    with pytest.raises(ValueError, match="requested dtype"):
        rfd4.prepare(spec, tmp_path / "conflict")


def test_rfd4_replay_identifies_requested_kernel_policy(tmp_path):
    spec = {
        "member_id": "m", "seed": 8, "dtype": "bf16",
        "annotated_cif": str(structure(tmp_path / "input.cif")),
        "model_snapshot": str(tmp_path),
    }
    native = rfd4.prepare({**spec, "use_kernels": False}, tmp_path / "first")
    automatic = rfd4.prepare({**spec, "use_kernels": "auto"}, tmp_path / "second")
    default = rfd4.prepare(spec, tmp_path / "third")
    assert native.settings["replay_id"] != automatic.settings["replay_id"]
    assert default.settings["replay_id"] == automatic.settings["replay_id"]


def test_rfd4_prepare_records_the_requested_settings_and_model(tmp_path):
    spec = {
        "member_id": "m",
        "seed": 8,
        "annotated_cif": str(structure(tmp_path / "input.cif")),
        "model_snapshot": str(tmp_path),
    }
    default = rfd4.prepare(spec, tmp_path / "default")
    assert default.settings["requested"] == {
        "dtype": "bf16",
        "seed": 8,
        "batch_size": 1,
        "recycle_strategy": "medium/front_loaded",
        "use_kernels": "auto",
    }
    assert default.settings["model"] == {"name": None, "source_sha": None}
    chosen = {"dtype": "fp32", "batch_size": 2, "recycle_strategy": "a/b", "use_kernels": False}
    model = {"model_identity": "rfd4-model", "runtime": {"source_sha": "a" * 40}}
    explicit = rfd4.prepare({**spec, **chosen, **model}, tmp_path / "explicit")
    assert explicit.settings["requested"] == {**chosen, "seed": 8}
    assert explicit.settings["model"] == {"name": "rfd4-model", "source_sha": "a" * 40}


@pytest.mark.parametrize("changed", ("checkpoint", "config"))
def test_rfd4_selected_bundle_uses_the_registered_model_files(tmp_path, changed):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    assets = {}
    for role, name in (("checkpoint", "model.safetensors"), ("config", "config.json")):
        content = f"fixture-{role}".encode()
        (bundle / name).write_bytes(content)
        reference = tmp_path / role
        reference.write_bytes(content)
        assets[role] = {
            "path": str(reference),
            "sha256": file_digest(reference),
            "size": len(content),
        }
    spec = {
        "member_id": "m", "seed": 5,
        "annotated_cif": str(structure(tmp_path / "input.cif")),
        "runtime": {"bundle_dir": str(bundle), "assets": assets},
    }
    accepted = rfd4.prepare(spec, tmp_path / "accepted")
    request = json.loads(Path(accepted.argv[1]).read_text())
    assert f"hf_ckpt_path={json.dumps(str(bundle))}" in request["native_argv"]
    Path(assets[changed]["path"]).write_bytes(b"X" * assets[changed]["size"])
    with pytest.raises(ValueError, match=f"Native {changed} differs from the bound asset"):
        rfd4.prepare(spec, tmp_path / "refused")
    assert not (tmp_path / "refused").exists()


@pytest.mark.parametrize(
    ("module", "selection", "field"),
    [
        (bindcraft2, {"use_kernels": True}, "use_kernels"),
        (boltzgen, {"dtype": "fp32", "use_kernels": False}, "dtype"),
        (rfd4, {"use_kernels": True}, "use_kernels"),
        (pxdesign, {"settings": {"num_steps": 8}}, "num_steps"),
    ],
)
def test_design_prepare_rejects_unused_or_misplaced_scientific_settings(
    tmp_path, module, selection, field
):
    with pytest.raises(ValueError, match=field):
        module.prepare(selection, tmp_path / "unused")
    assert not (tmp_path / "unused").exists()

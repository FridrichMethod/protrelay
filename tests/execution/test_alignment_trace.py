"""Every declared setting reaches the requested settings of the prepared invocation.

Fixture evidence only: prepare runs on CPU and no native process starts.
"""

import json
from dataclasses import replace

import pytest

from protrelay import revisions, tools
from protrelay.contracts.roles import Capability
from protrelay.execution import alignment


def packages():
    return sorted({module.rsplit(".", 1)[1] for module in set(tools.TOOLS.values())})


# -- trace: every declared setting reaches the requested settings of the prepared invocation --

BIOEMU2_SOURCE_SHA = "8d4a2b7238716a94543ceaf411dfe32f99c1ae7c"
BIOEMU2_ASSETS = {
    "checkpoint": "3b4ba9236b7b458f47b40b694847b6bb4110c744becd6d2c53de7b1d04c07a81",
    "config": "90326e3b77e524420f5aad68a777355ecbbbe07bc006ddf88f7ee921b0f772e3",
}
PDB = "ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00 80.00           C\nEND\n"
MOLECULE = {"components": [{"instance_id": "A", "kind": "protein", "value": "A", "role": "e"}]}


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return str(path)


def fold(settings, **extra):
    return {"molecule": MOLECULE, "seed": 5, "settings": settings, **extra}


def traces(root):
    """label -> (specification, protocol states) with every declared setting off its default."""
    import hashlib

    pdb = write(root / "in" / "a.pdb", PDB)
    reference = write(root / "in" / "ref.cif", "data_model\n")
    chemistry = write(
        root / "in" / "map.json",
        json.dumps(
            {
                "source_sha256": hashlib.sha256(b"data_model\n").hexdigest(),
                "atom_order": [["A", 1, "ALA", "CA", "C"]],
            }
        ),
    )
    msa = write(root / "in" / "a.a3m", ">query\nA\n")
    common = {"num_cycles": 4, "num_steps": 20, "samples_per_seed": 2, "use_kernels": "auto"}
    sha = {name: revisions.lock(name).sole().sha for name in ("opendde", "boltzgen")}
    design_runtime = {"data_dir": "/data", "checkpoints": "/weights"}
    paths = {
        role: write(root / "assets" / role, role)
        for role in ("checkpoint", "folding_checkpoint", "moldir")
    }
    assets = {
        role: {"path": path, "sha256": hashlib.sha256(role.encode()).hexdigest(), "size": len(role)}
        for role, path in paths.items()
    }
    return {
        "protenix": (
            fold({"dtype": "fp32", **common}, model="protenix_base_default_v1.0.0"),
            {
                "dtype": "fp32",
                "seed": 5,
                "model": "protenix_base_default_v1.0.0",
                "settings": {**common, "use_msa": False},
            },
        ),
        "opendde": (
            fold(
                {"dtype": "fp32", **common},
                runtime={"model_name": "opendde_v1", "source_sha": sha["opendde"]},
            ),
            {
                "dtype": "fp32",
                "seed": 5,
                "model": "opendde_v1",
                "source_revision": sha["opendde"],
                "settings": {**common, "guided": False},
            },
        ),
        "boltz": (
            fold({"dtype": "fp32", **common, "use_potentials": False, "max_parallel_samples": 1}),
            {
                "dtype": "fp32",
                "seed": 5,
                "model": "boltz2_conf",
                "settings": {**common, "use_potentials": False, "max_parallel_samples": 1},
            },
        ),
        "esmfold2-fast": (
            fold(
                {
                    "dtype": "fp32",
                    "num_cycles": 4,
                    "num_steps": 20,
                    "samples_per_seed": 2,
                    "use_kernels": "auto",
                }
            ),
            {
                "dtype": "fp32",
                "seed": 5,
                "model": "biohub/ESMFold2.1-Fast",
                "settings": {
                    "num_cycles": 4,
                    "num_steps": 20,
                    "samples_per_seed": 2,
                    "use_kernels": "auto",
                },
            },
        ),
        "rfd4": (
            {
                "seed": 34,
                "model_snapshot": str(root / "model"),
                "batch_size": 2,
                "recycle_strategy": "short/uniform",
                "dtype": "fp32",
                "use_kernels": "auto",
                "runtime": {"model_name": "RFD4-Proteina-a06e2509", "source_sha": "a" * 40},
                "members": [{"member_id": "m", "requested_seed": 34, "annotated_cif": reference}],
            },
            {
                "dtype": "fp32",
                "seed": 34,
                "model": "RFD4-Proteina-a06e2509",
                "source_revision": "a" * 40,
                "settings": {
                    "batch_size": 2,
                    "recycle_strategy": "short/uniform",
                    "use_kernels": "auto",
                },
            },
        ),
        "bindcraft2": (
            {
                "seed": 13,
                "member_id": "m",
                "endpoint": "ranked",
                "use_kernels": "auto",
                "native": {"max_trajectories": 1, "targets": [{"target_path": pdb}]},
                "runtime": {
                    "source_dir": "/src",
                    "source_sha": "b" * 40,
                    "af_params_dir": "/af",
                    "mpnn_checkpoint": "/w/mpnn.npz",
                    "assets": {"af": {"path": "/af/x.npz", "sha256": "a" * 64, "size": 5}},
                },
            },
            {
                "dtype": "bf16",
                "seed": 13,
                "source_revision": "b" * 40,
                "settings": {"endpoint": "ranked", "use_kernels": "auto"},
            },
        ),
        "pxdesign": (
            {
                "seed": 21,
                "member_id": "p",
                "binder_length": 1,
                "dtype": "fp32",
                "num_steps": 10,
                "use_kernels": "auto",
                "native": [{"name": "t", "sequences": []}],
                "runtime": design_runtime,
            },
            {
                "dtype": "fp32",
                "seed": 21,
                "model": "pxdesign_v0.1.0",
                "settings": {"num_steps": 10, "use_kernels": "auto"},
            },
        ),
        "boltzgen": (
            {
                "seed": 1,
                "member_id": "d",
                "binder_length": 2,
                "dtype": "fp32",
                "use_kernels": "auto",
                "step_scale": 1.5,
                "noise_scale": 2.0,
                "sampling_steps": 20,
                "recycling_steps": 2,
                "native": {"entities": [{"protein": {"id": "A", "sequence": "3"}}]},
                "runtime": {
                    "assets": assets,
                    **paths,
                    "cache": str(root / "cache"),
                    "source_sha": sha["boltzgen"],
                },
            },
            {
                "dtype": "fp32",
                "seed": 1,
                "source_revision": sha["boltzgen"],
                "settings": {
                    "use_kernels": "auto",
                    "step_scale": 1.5,
                    "noise_scale": 2.0,
                    "sampling_steps": 20,
                    "recycling_steps": 2,
                },
            },
        ),
        "ligandmpnn": (
            {
                "backbone": pdb,
                "seed": 12,
                "chains_to_design": ["A"],
                "model_type": "protein_mpnn",
                "use_kernels": False,
                "use_side_chain_context": False,
                "omit_AA": "C",
                "source_dir": str(root / "src"),
                "checkpoint": str(root / "ckpt"),
            },
            {
                "dtype": "fp32",
                "seed": 12,
                "model": "protein_mpnn",
                "settings": {"use_kernels": False, "use_side_chain_context": False, "omit_AA": "C"},
            },
        ),
        "esm3dg": (
            {
                "structure": pdb,
                "variant": "esm3dg",
                "ensemble": "plain",
                "seed": 3,
                "weights": str(root / "w"),
                "cache": str(root / "c"),
                "chain": "A",
            },
            {"dtype": "fp32", "seed": 3, "model": "ESM3dG", "settings": {"ensemble": "plain"}},
        ),
        "colabfold": (
            {"mode": "query-only", "chains": [{"id": "A", "sequence": "AGT"}]},
            {"dtype": "cpu", "mode": "query-only"},
        ),
        "bioemu2": (
            {
                "components": [{"instance_id": "A", "kind": "protein", "value": "A", "role": "p"}],
                "msa": {"A": msa},
                "reference_structure": reference,
                "chemistry_contract": chemistry,
                "runtime": {
                    k: str(root / "rt" / k) for k in ("source_dir", "checkpoint_path", "ccd_cache")
                },
                "model_identity": {
                    "source_sha": BIOEMU2_SOURCE_SHA,
                    "name": "bioemu2-preview",
                    "assets": {k: {"sha256": v, "size": 1} for k, v in BIOEMU2_ASSETS.items()},
                },
                "profile": {
                    "precision": "32-true",
                    "seeds": [123],
                    "mode": "propagation",
                    "lag_time_ns": 10.0,
                    "trajectory_steps": 2,
                    "num_steps": 5,
                    "batch_size": 1,
                },
            },
            {
                "dtype": "fp32",
                "seed": 123,
                "model": "bioemu2-preview",
                "source_revision": BIOEMU2_SOURCE_SHA,
                "settings": {
                    "num_steps": 5,
                    "batch_size": 1,
                    "mode": "propagation",
                    "seeds": [123],
                },
            },
        ),
    }


def errors(diagnostics):
    return [d for d in diagnostics if d.severity == "error"]


# Adapters that apply no precision: a protocol dtype is reported, never applied.
NO_DTYPE = {"bindcraft2", "colabfold", "esm3dg", "ligandmpnn"}


TRACED = sorted(
    [
        "protenix",
        "opendde",
        "boltz",
        "esmfold2-fast",
        "rfd4",
        "bindcraft2",
        "pxdesign",
        "boltzgen",
        "ligandmpnn",
        "esm3dg",
        "colabfold",
        "bioemu2",
    ]
)


def test_trace_covers_every_adapter_package(tmp_path):
    covered = {tools.TOOLS[label].rsplit(".", 1)[1] for label in traces(tmp_path)}
    assert covered == set(packages())


@pytest.mark.parametrize("label", TRACED)
def test_prepare_records_every_declared_setting_in_the_requested_settings(label, tmp_path):
    spec, protocol = traces(tmp_path)[label]
    inv = tools.adapter(label).prepare(spec, tmp_path / "work")
    declaration = tools.declaration(label)
    assert errors(alignment.align(label, spec, protocol, {}, inv)) == []
    # The protocol above states a value off every default, so each stated setting and each
    # model the specification selects or the adapter names is checked for a recorded value.
    stated = alignment.requested_settings(protocol, declaration)[0]
    requested, model = inv.settings["requested"], inv.settings.get("model", {})
    assert requested.keys() <= {s.name for s in declaration.settings}, label
    for setting in declaration.settings:
        if setting.name in stated:
            assert setting.name in requested, (label, setting.name)
    for field in declaration.model:
        if field.spec or field.kind == "name":
            key = "name" if field.kind == "name" else "source_sha"
            assert model.get(key) is not None, (label, field.kind)


@pytest.mark.parametrize("label", TRACED)
def test_prediction_without_prepare_agrees_with_prepare(label, tmp_path):
    spec, protocol = traces(tmp_path)[label]
    assert errors(alignment.align(label, spec, protocol, {})) == []


@pytest.mark.parametrize("label", TRACED)
def test_a_protocol_dtype_is_unsupported_exactly_where_the_adapter_applies_none(label, tmp_path):
    spec, protocol = traces(tmp_path)[label]
    inv = tools.adapter(label).prepare(spec, tmp_path / "work")
    found = {
        d.subject
        for d in alignment.align(label, spec, protocol, {}, inv)
        if d.code == "setting_unsupported"
    }
    assert found == ({"dtype"} if label in NO_DTYPE else set())


# -- negative: each diagnostic fires on a real prepared request --------------------------------


def found(diagnostics, code):
    return [d for d in diagnostics if d.code == code]


def prepared_protenix(tmp_path, **settings):
    spec = fold({"dtype": "fp32", **settings}, model="protenix_base_default_v1.0.0")
    return spec, tools.adapter("protenix").prepare(spec, tmp_path / "work")


def test_a_selected_setting_that_prepare_did_not_carry_is_a_rewrite(tmp_path):
    spec, inv = prepared_protenix(tmp_path, num_steps=20)
    protocol = {"dtype": "fp32", "seed": 5}
    assert found(alignment.align("protenix", spec, protocol, {}, inv), "setting_rewritten") == []
    chosen = {**spec, "settings": {**spec["settings"], "num_steps": 30}}
    (rewrite,) = found(alignment.align("protenix", chosen, protocol, {}, inv), "setting_rewritten")
    assert (rewrite.severity, rewrite.subject) == ("error", "num_steps")
    assert "30" in rewrite.message and "20" in rewrite.message
    # The protocol does not state the setting, so the rewrite is the only finding about it.
    assert [d.code for d in alignment.align("protenix", chosen, protocol, {}, inv)] == [
        "setting_rewritten"
    ]
    with pytest.raises(ValueError, match="num_steps"):
        alignment.check_aligned("protenix", chosen, protocol, {}, inv)


def test_a_selected_model_that_prepare_did_not_carry_is_a_rewrite(tmp_path):
    spec, inv = prepared_protenix(tmp_path)
    protocol = {"dtype": "fp32", "seed": 5}
    assert found(alignment.align("protenix", spec, protocol, {}, inv), "model_rewritten") == []
    chosen = {**spec, "model": "protenix-v2"}
    (rewrite,) = found(alignment.align("protenix", chosen, protocol, {}, inv), "model_rewritten")
    assert (rewrite.severity, rewrite.subject) == ("error", "model name")
    assert "protenix-v2" in rewrite.message and "protenix_base_default_v1.0.0" in rewrite.message
    assert [d.code for d in alignment.align("protenix", chosen, protocol, {}, inv)] == [
        "model_rewritten"
    ]


@pytest.mark.parametrize(
    ("label", "setting", "bad", "good"),
    [
        ("protenix", "use_kernels", "never", "auto"),
        ("protenix", "dtype", "fp16", "fp32"),
        ("bindcraft2", "endpoint", "everything", "ranked"),
    ],
)
def test_a_value_outside_the_accepted_set_is_unsupported(label, setting, bad, good, tmp_path):
    spec, protocol = traces(tmp_path)[label]

    def protocol_with(value):
        stated = {**protocol, "settings": {**protocol.get("settings", {}), setting: value}}
        stated.pop(setting, None)
        return stated

    ok = alignment.align(label, spec, protocol_with(good), {})
    assert found(ok, "value_unsupported") == []
    (refusal,) = found(alignment.align(label, spec, protocol_with(bad), {}), "value_unsupported")
    assert (refusal.severity, refusal.subject) == ("error", setting)
    assert repr(bad) in refusal.message
    # The prepared request is compared the same way.
    if label == "protenix":
        inv = tools.adapter(label).prepare(spec, tmp_path / "work")
        assert (
            found(alignment.align(label, spec, protocol_with(good), {}, inv), "value_unsupported")
            == []
        )
        assert found(alignment.align(label, spec, protocol_with(bad), {}, inv), "value_unsupported")


def test_a_protocol_that_states_a_setting_twice_differently_conflicts_with_itself(tmp_path):
    spec, protocol = traces(tmp_path)["protenix"]
    assert found(alignment.align("protenix", spec, protocol, {}), "protocol_conflict") == []
    for name, nested, top in (("dtype", "bf16", "fp32"), ("num_steps", 30, 20)):
        stated = {**protocol, name: top, "settings": {**protocol["settings"], name: nested}}
        conflicts = found(alignment.align("protenix", spec, stated, {}), "protocol_conflict")
        assert {(d.severity, d.subject) for d in conflicts} == {("error", name)}
        assert all(repr(top) in d.message and repr(nested) in d.message for d in conflicts)
        _, problems = alignment.requested_settings(stated, tools.declaration("protenix"))
        assert {p.code for p in problems} == {"protocol_conflict"}
    # Two spellings of one precision are not a conflict.
    same = {
        **protocol,
        "dtype": "fp32",
        "settings": {**protocol["settings"], "dtype": "torch.float32"},
    }
    assert found(alignment.align("protenix", spec, same, {}), "protocol_conflict") == []


@pytest.mark.parametrize("order", [1, -1])
def test_the_most_specific_capability_rule_applies_whatever_the_order(order):
    declaration = tools.declaration("boltzgen")
    general = Capability("dtype", "fp32", "unsupported", "general")
    specific = Capability(
        "dtype", "fp32", "supported", "specific", given=(("use_kernels", "auto"),)
    )
    rules = (general, specific)[::order]
    synthetic = replace(declaration, capabilities=rules)
    assert alignment.capability(synthetic, "dtype", "fp32", {"use_kernels": "auto"}) == (
        "supported",
        "specific",
    )
    # A request the specific rule does not cover falls back to the general one.
    assert alignment.capability(synthetic, "dtype", "fp32", {"use_kernels": False}) == (
        "unsupported",
        "general",
    )

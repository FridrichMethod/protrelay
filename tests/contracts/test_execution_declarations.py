"""Declared models, settings and observations of every adapter, and how prepare honors them.

Fixture evidence only: prepare runs on CPU and no native process starts.
"""

import pytest

from protrelay import tools
from protrelay.contracts.roles import ABSENT, UNSET, Declaration, ObservedField, SettingField

# (kind, spec, default, fixed, equivalents) of every model field,
# (name, spec, default, values, normalize) of every setting and
# (setting, source, path) of every observation, per adapter package. A declaration that
# gains, loses or changes an entry must change this table with it.
EXPECTED = {
    "rfd4": {
        "model": (
            ("name", ("model_identity", "runtime.model_name"), None, None, ()),
            ("revision", ("runtime.source_sha",), None, None, ()),
        ),
        "settings": (
            ("dtype", ("dtype",), "bf16", ("bf16", "fp32"), "dtype"),
            ("seed", ("seed",), UNSET, (), ""),
            ("batch_size", ("batch_size",), 1, (), ""),
            ("recycle_strategy", ("recycle_strategy",), "medium/front_loaded", (), ""),
            ("use_kernels", ("use_kernels",), "auto", (None, False, "auto"), ""),
        ),
        "observed": (("dtype", "metadata", "precision"),),
    },
    "bindcraft2": {
        "model": (("revision", ("runtime.source_sha",), None, None, ()),),
        "settings": (
            ("seed", ("seed",), UNSET, (), ""),
            ("endpoint", ("endpoint",), "generation", ("generation", "ranked"), ""),
            ("use_kernels", ("use_kernels",), "auto", (None, False, "auto"), ""),
        ),
        "observed": (),
    },
    "boltzgen": {
        "model": (("revision", ("runtime.source_sha",), None, None, ()),),
        "settings": (
            ("dtype", ("dtype",), "bf16", ("bf16", "fp32"), "dtype"),
            ("use_kernels", ("use_kernels",), "auto", (False, True, "auto"), ""),
            ("seed", ("seed",), UNSET, (), ""),
            ("step_scale", ("step_scale",), ABSENT, (), ""),
            ("noise_scale", ("noise_scale",), ABSENT, (), ""),
            ("sampling_steps", ("sampling_steps",), ABSENT, (), ""),
            ("recycling_steps", ("recycling_steps",), ABSENT, (), ""),
        ),
        "observed": (),
    },
    "pxdesign": {
        "model": (("name", (), None, "pxdesign_v0.1.0", ()),),
        "settings": (
            ("dtype", ("dtype",), "bf16", ("bf16", "fp32"), "dtype"),
            ("num_steps", ("num_steps",), 400, (), ""),
            ("use_kernels", ("use_kernels",), "auto", (False, True, "auto"), ""),
            ("seed", ("seed",), UNSET, (), ""),
        ),
        "observed": (),
    },
    "ligandmpnn": {
        "model": (
            (
                "name",
                ("model_type",),
                "ligand_mpnn",
                None,
                (("ligand_mpnn", "ligandmpnn_v_32_020_25"),),
            ),
        ),
        "settings": (
            ("seed", ("seed",), UNSET, (), ""),
            ("use_kernels", ("use_kernels",), "auto", (False, True, "auto"), ""),
            ("use_side_chain_context", ("use_side_chain_context",), True, (False, True), ""),
            ("omit_AA", ("omit_AA",), "", (), ""),
        ),
        "observed": (),
    },
    "colabfold": {
        "model": (),
        "settings": (("mode", ("mode",), UNSET, ("paired", "unpaired", "query-only"), ""),),
        "observed": (),
    },
    "esmfold2": {
        "model": (
            (
                "name",
                (),
                None,
                "{label}",
                (("esmfold2-fast", "biohub/ESMFold2.1-Fast"), ("esmfold2-full", "biohub/ESMFold2.1")),
            ),
        ),
        "settings": (
            ("samples_per_seed", ("settings.samples_per_seed",), 1, (), ""),
            ("dtype", ("settings.dtype",), "bf16", ("bf16", "fp32"), "dtype"),
            ("num_cycles", ("settings.num_cycles",), 3, (), ""),
            ("num_steps", ("settings.num_steps",), 50, (), ""),
            ("use_kernels", ("settings.use_kernels",), "auto", (False, True, "auto"), ""),
            ("seed", ("seed",), 0, (), ""),
        ),
        "observed": (),
    },
    "boltz": {
        "model": (("name", (), None, "boltz2_conf", ()),),
        "settings": (
            ("samples_per_seed", ("settings.samples_per_seed",), 1, (), ""),
            ("dtype", ("settings.dtype",), "bf16", ("bf16", "fp32"), "dtype"),
            ("use_kernels", ("settings.use_kernels",), "auto", (False, True, "auto"), ""),
            ("num_cycles", ("settings.num_cycles",), 3, (), ""),
            ("num_steps", ("settings.num_steps",), 200, (), ""),
            ("use_potentials", ("settings.use_potentials",), True, (), ""),
            ("max_parallel_samples", ("settings.max_parallel_samples",), None, (), ""),
            ("seed", ("seed",), 0, (), ""),
        ),
        "observed": (("samples_per_seed", "resident", "metrics.diffusion_samples"),),
    },
    "protenix": {
        "model": (("name", ("model",), "protenix-v2", None, ()),),
        "settings": (
            ("dtype", ("settings.dtype",), "bf16", ("bf16", "fp32"), "dtype"),
            ("num_cycles", ("settings.num_cycles",), 10, (), ""),
            ("num_steps", ("settings.num_steps",), 200, (), ""),
            ("samples_per_seed", ("settings.samples_per_seed",), 1, (), ""),
            ("use_template", ("settings.use_template",), UNSET, (), ""),
            ("use_msa", ("settings.use_msa",), UNSET, (), ""),
            ("use_kernels", ("settings.use_kernels",), "auto", (False, True, "auto"), ""),
            ("seed", ("seed",), 0, (), ""),
        ),
        "observed": (
            ("dtype", "resident", "metrics.effective_dtype"),
            ("samples_per_seed", "resident", "metrics.num_samples"),
        ),
    },
    "opendde": {
        "model": (
            ("name", ("runtime.model_name",), None, None, ()),
            ("revision", ("runtime.source_sha",), None, None, ()),
        ),
        "settings": (
            ("dtype", ("settings.dtype",), "bf16", ("bf16", "fp32"), "dtype"),
            ("num_cycles", ("settings.num_cycles",), 10, (), ""),
            ("num_steps", ("settings.num_steps",), 200, (), ""),
            ("samples_per_seed", ("settings.samples_per_seed",), 1, (), ""),
            ("guided", ("settings.guided",), UNSET, (), ""),
            ("use_msa", ("settings.use_msa",), UNSET, (), ""),
            ("use_kernels", ("settings.use_kernels",), "auto", (False, True, "auto"), ""),
            ("seed", ("seed",), 0, (), ""),
        ),
        "observed": (
            ("dtype", "resident", "metrics.dtype"),
            ("samples_per_seed", "resident", "metrics.samples_per_seed"),
            ("num_cycles", "resident", "metrics.num_cycles"),
            ("num_steps", "resident", "metrics.num_steps"),
            ("guided", "resident", "metrics.guidance"),
        ),
    },
    "bioemu2": {
        "model": (
            ("name", ("model_identity.name",), None, None, ()),
            ("revision", ("model_identity.source_sha",), None, None, ()),
        ),
        "settings": (
            ("dtype", ("profile.precision",), "bf16-mixed", ("32-true", "bf16-mixed"), "dtype"),
            ("seed", (), UNSET, (), ""),
            ("seeds", ("profile.seeds",), UNSET, (), ""),
            ("mode", ("profile.mode",), UNSET, ("equilibrium", "propagation"), ""),
            ("num_steps", ("profile.num_steps",), UNSET, (), ""),
            ("batch_size", ("profile.batch_size",), UNSET, (), ""),
            ("samples_per_seed", ("profile.samples_per_seed",), UNSET, (), ""),
        ),
        "observed": (("dtype", "metadata", "resolved_profile.precision"),),
    },
    "absolute_stability": {
        "model": (
            (
                "name",
                ("variant",),
                None,
                None,
                (("esm3", "esm3dg", "ESM3dG"), ("saprot", "saprotdg", "SaProtdG")),
            ),
        ),
        "settings": (
            ("seed", ("seed",), 0, (), ""),
            ("ensemble", ("ensemble",), "augmented", ("augmented", "plain"), ""),
        ),
        "observed": (("ensemble", "metadata", "variant"),),
    },
}


def packages():
    return sorted({module.rsplit(".", 1)[1] for module in set(tools.TOOLS.values())})


def label_of(package):
    return next(k for k, v in tools.TOOLS.items() if v.endswith("." + package))


def test_golden_table_covers_every_adapter_package():
    assert set(EXPECTED) == set(packages())


@pytest.mark.parametrize("package", packages())
def test_each_declaration_matches_its_golden_model_settings_and_observations(package):
    declaration = tools.declaration(label_of(package))
    assert isinstance(declaration, Declaration)
    model = tuple((f.kind, f.spec, f.default, f.fixed, f.equivalents) for f in declaration.model)
    settings = tuple(
        (s.name, s.spec, s.default, s.values, s.normalize) for s in declaration.settings
    )
    observed = tuple((o.setting, o.source, o.path) for o in declaration.observed)
    assert model == EXPECTED[package]["model"]
    assert settings == EXPECTED[package]["settings"]
    assert observed == EXPECTED[package]["observed"]


def test_a_declaration_observes_each_setting_once():
    reports = (
        ObservedField("dtype", "resident", "metrics.dtype"),
        ObservedField("dtype", "metadata", "precision"),
    )
    with pytest.raises(ValueError, match="Duplicate observed setting"):
        Declaration("x", settings=(SettingField("dtype"),), observed=reports)
    assert Declaration("x", settings=(SettingField("dtype"),), observed=reports[:1]).observed


def test_boltzgen_capability_table():
    declaration = tools.declaration("boltzgen")
    rows = [(r.value, dict(r.given).get("use_kernels"), r.result) for r in declaration.capabilities]
    assert sorted(rows, key=str) == sorted(
        [
            ("fp32", "auto", "supported"),
            ("bf16", "auto", "unverifiable"),
            ("fp32", False, "unsupported"),
            ("fp32", True, "unsupported"),
            ("bf16", False, "unverifiable"),
            ("bf16", True, "unverifiable"),
        ],
        key=str,
    )
    assert all(r.reason for r in declaration.capabilities)

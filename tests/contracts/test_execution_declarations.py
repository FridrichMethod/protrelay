"""Declared models, settings and observations of every adapter, and how prepare honors them.

Fixture evidence only: prepare runs on CPU and no native process starts.
"""

import pytest

from protrelay import tools
from protrelay.contracts.roles import ABSENT, UNSET, Declaration

# (kind, applied, spec, default, fixed, equivalents) of every model field,
# (name, spec, default, values, applied, normalize) of every setting and
# (setting, source, path) of every observation, per adapter package. A declaration that
# gains, loses or changes an entry must change this table with it.
EXPECTED = {
    "rfd4": {
        "model": (
            ("name", ("replay.model",), ("model_identity", "runtime.model_name"), None, None, ()),
            ("revision", ("replay.source_revision",), ("runtime.source_sha",), None, None, ()),
        ),
        "settings": (
            (
                "dtype",
                ("dtype",),
                "bf16",
                ("bf16", "fp32"),
                ("replay.requested_dtype", "argv[1]:dtype"),
                "dtype",
            ),
            ("seed", ("seed",), UNSET, (), ("replay.seed",), ""),
            ("batch_size", ("batch_size",), 1, (), ("replay.batch_size",), ""),
            (
                "recycle_strategy",
                ("recycle_strategy",),
                "medium/front_loaded",
                (),
                ("replay.recycle_strategy",),
                "",
            ),
            (
                "use_kernels",
                ("use_kernels",),
                "auto",
                (None, False, "auto"),
                ("argv[1]:use_kernels",),
                "",
            ),
        ),
        "observed": (("dtype", "metadata", "precision"),),
    },
    "bindcraft2": {
        "model": (
            (
                "revision",
                ("source_sha", "resident.request.runtime.source_sha"),
                ("runtime.source_sha",),
                None,
                None,
                (),
            ),
        ),
        "settings": (
            ("seed", ("seed",), UNSET, (), ("seed", "resident.request.seed"), ""),
            (
                "endpoint",
                ("endpoint",),
                "generation",
                ("generation", "ranked"),
                ("endpoint", "resident.compatibility.endpoint"),
                "",
            ),
            (
                "use_kernels",
                ("use_kernels",),
                "auto",
                (None, False, "auto"),
                ("resident.compatibility.use_kernels",),
                "",
            ),
        ),
        "observed": (),
    },
    "boltzgen": {
        "model": (
            (
                "revision",
                ("resident.request.runtime.source_sha",),
                ("runtime.source_sha",),
                None,
                None,
                (),
            ),
        ),
        "settings": (
            (
                "dtype",
                ("dtype",),
                "bf16",
                ("bf16", "fp32"),
                ("resident.request.settings.dtype", "resident.compatibility.dtype"),
                "dtype",
            ),
            (
                "use_kernels",
                ("use_kernels",),
                "auto",
                (False, True, "auto"),
                ("resident.request.use_kernels", "resident.compatibility.use_kernels"),
                "",
            ),
            ("seed", ("seed",), UNSET, (), ("seed", "resident.request.seed"), ""),
            (
                "step_scale",
                ("step_scale",),
                ABSENT,
                (),
                ("resident.request.native_argv|--step_scale",),
                "",
            ),
            (
                "noise_scale",
                ("noise_scale",),
                ABSENT,
                (),
                ("resident.request.native_argv|--noise_scale",),
                "",
            ),
            (
                "sampling_steps",
                ("sampling_steps",),
                ABSENT,
                (),
                ("resident.request.native_argv|sampling_steps=",),
                "",
            ),
            (
                "recycling_steps",
                ("recycling_steps",),
                ABSENT,
                (),
                ("resident.request.native_argv|recycling_steps=",),
                "",
            ),
        ),
        "observed": (),
    },
    "pxdesign": {
        "model": (("name", ("resident.request.model.name",), (), None, "pxdesign_v0.1.0", ()),),
        "settings": (
            (
                "dtype",
                ("dtype",),
                "bf16",
                ("bf16", "fp32"),
                ("resident.request.settings.dtype", "resident.compatibility.dtype"),
                "dtype",
            ),
            ("num_steps", ("num_steps",), 400, (), ("resident.request.settings.num_steps",), ""),
            (
                "use_kernels",
                ("use_kernels",),
                "auto",
                (False, True, "auto"),
                ("resident.request.use_kernels", "resident.compatibility.use_kernels"),
                "",
            ),
            ("seed", ("seed",), UNSET, (), ("seed", "resident.request.seed"), ""),
        ),
        "observed": (),
    },
    "ligandmpnn": {
        "model": (
            (
                "name",
                ("resident.request.model_type", "resident.compatibility.model"),
                ("model_type",),
                "ligand_mpnn",
                None,
                (("ligand_mpnn", "ligandmpnn_v_32_020_25"),),
            ),
        ),
        "settings": (
            ("seed", ("seed",), UNSET, (), ("seed", "resident.request.seed"), ""),
            (
                "use_kernels",
                ("use_kernels",),
                "auto",
                (False, True, "auto"),
                ("resident.request.use_kernels", "resident.compatibility.use_kernels"),
                "",
            ),
            (
                "use_side_chain_context",
                ("use_side_chain_context",),
                True,
                (False, True),
                (
                    "resident.request.use_side_chain_context",
                    "resident.compatibility.side_chain_context",
                ),
                "",
            ),
            ("omit_AA", ("omit_AA",), "", (), ("resident.request.omit_AA",), ""),
        ),
        "observed": (),
    },
    "colabfold": {
        "model": (),
        "settings": (
            ("mode", ("mode",), UNSET, ("paired", "unpaired", "query-only"), ("mode",), ""),
        ),
        "observed": (),
    },
    "esmfold2": {
        "model": (
            (
                "name",
                ("resident.request.model.name",),
                (),
                None,
                "{label}",
                (("esmfold2-fast", "biohub/ESMFold2-Fast"), ("esmfold2-full", "biohub/ESMFold2")),
            ),
        ),
        "settings": (
            (
                "samples_per_seed",
                ("settings.samples_per_seed",),
                1,
                (),
                ("settings.samples_per_seed", "resident.request.settings.samples_per_seed"),
                "",
            ),
            (
                "dtype",
                ("settings.dtype",),
                "bf16",
                ("bf16", "fp32"),
                ("settings.dtype", "resident.request.settings.dtype"),
                "dtype",
            ),
            (
                "num_loops",
                ("settings.num_loops",),
                3,
                (),
                ("settings.num_loops", "resident.request.settings.num_loops"),
                "",
            ),
            (
                "num_sampling_steps",
                ("settings.num_sampling_steps",),
                50,
                (),
                ("settings.num_sampling_steps", "resident.request.settings.num_sampling_steps"),
                "",
            ),
            (
                "use_kernels",
                ("settings.use_kernels",),
                "auto",
                (False, True, "auto"),
                ("settings.use_kernels", "resident.request.settings.use_kernels"),
                "",
            ),
            ("seed", ("seed",), 0, (), ("seed", "resident.request.seed"), ""),
        ),
        "observed": (("seed", "resident", "seed"),),
    },
    "boltz": {
        "model": (("name", ("resident.request.model.name",), (), None, "boltz2_conf", ()),),
        "settings": (
            (
                "samples_per_seed",
                ("settings.samples_per_seed",),
                1,
                (),
                ("settings.samples_per_seed", "resident.request.settings.samples_per_seed"),
                "",
            ),
            (
                "dtype",
                ("settings.dtype",),
                "bf16",
                ("bf16", "fp32"),
                ("settings.dtype", "resident.request.settings.dtype"),
                "dtype",
            ),
            (
                "use_kernels",
                ("settings.use_kernels",),
                "auto",
                (False, True, "auto"),
                ("settings.use_kernels", "resident.request.settings.use_kernels"),
                "",
            ),
            (
                "num_cycles",
                ("settings.num_cycles",),
                3,
                (),
                ("settings.num_cycles", "resident.request.settings.num_cycles"),
                "",
            ),
            (
                "num_steps",
                ("settings.num_steps",),
                200,
                (),
                ("settings.num_steps", "resident.request.settings.num_steps"),
                "",
            ),
            (
                "use_potentials",
                ("settings.use_potentials",),
                True,
                (),
                ("settings.use_potentials", "resident.request.settings.use_potentials"),
                "",
            ),
            (
                "max_parallel_samples",
                ("settings.max_parallel_samples",),
                None,
                (),
                ("settings.max_parallel_samples", "resident.request.settings.max_parallel_samples"),
                "",
            ),
            ("seed", ("seed",), 0, (), ("seed", "resident.request.seed"), ""),
        ),
        "observed": (
            ("seed", "resident", "seed"),
            ("samples_per_seed", "resident", "metrics.diffusion_samples"),
        ),
    },
    "protenix": {
        "model": (("name", ("resident.request.model.name",), ("model",), "protenix-v2", None, ()),),
        "settings": (
            (
                "dtype",
                ("settings.dtype",),
                "bf16",
                ("bf16", "fp32"),
                ("settings.dtype", "resident.request.settings.dtype"),
                "dtype",
            ),
            (
                "num_cycles",
                ("settings.num_cycles",),
                10,
                (),
                ("settings.num_cycles", "resident.request.settings.num_cycles"),
                "",
            ),
            (
                "num_steps",
                ("settings.num_steps",),
                200,
                (),
                ("settings.num_steps", "resident.request.settings.num_steps"),
                "",
            ),
            (
                "samples_per_seed",
                ("settings.samples_per_seed",),
                1,
                (),
                ("settings.samples_per_seed", "resident.request.settings.samples_per_seed"),
                "",
            ),
            (
                "use_template",
                ("settings.use_template",),
                UNSET,
                (),
                ("settings.use_template", "resident.request.settings.use_template"),
                "",
            ),
            (
                "use_msa",
                ("settings.use_msa",),
                UNSET,
                (),
                ("settings.use_msa", "resident.request.settings.use_msa"),
                "",
            ),
            (
                "use_kernels",
                ("settings.use_kernels",),
                "auto",
                (False, True, "auto"),
                ("settings.use_kernels", "resident.request.settings.use_kernels"),
                "",
            ),
            ("seed", ("seed",), 0, (), ("seed", "resident.request.seed"), ""),
        ),
        "observed": (
            ("dtype", "resident", "metrics.effective_dtype"),
            ("samples_per_seed", "resident", "metrics.num_samples"),
        ),
    },
    "opendde": {
        "model": (
            ("name", ("resident.request.model.name",), ("runtime.model_name",), None, None, ()),
            (
                "revision",
                ("resident.request.model.source_sha",),
                ("runtime.source_sha",),
                None,
                None,
                (),
            ),
        ),
        "settings": (
            (
                "dtype",
                ("settings.dtype",),
                "bf16",
                ("bf16", "fp32"),
                ("settings.dtype", "resident.request.settings.dtype"),
                "dtype",
            ),
            (
                "num_cycles",
                ("settings.num_cycles",),
                10,
                (),
                ("settings.num_cycles", "resident.request.settings.num_cycles"),
                "",
            ),
            (
                "num_steps",
                ("settings.num_steps",),
                200,
                (),
                ("settings.num_steps", "resident.request.settings.num_steps"),
                "",
            ),
            (
                "samples_per_seed",
                ("settings.samples_per_seed",),
                1,
                (),
                ("settings.samples_per_seed", "resident.request.settings.samples_per_seed"),
                "",
            ),
            (
                "guided",
                ("settings.guided",),
                UNSET,
                (),
                ("settings.guided", "resident.request.settings.guided"),
                "",
            ),
            (
                "use_msa",
                ("settings.use_msa",),
                UNSET,
                (),
                ("settings.use_msa", "resident.request.settings.use_msa"),
                "",
            ),
            (
                "use_kernels",
                ("settings.use_kernels",),
                "auto",
                (False, True, "auto"),
                ("settings.use_kernels", "resident.request.settings.use_kernels"),
                "",
            ),
            ("seed", ("seed",), 0, (), ("seed", "resident.request.seed"), ""),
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
            (
                "name",
                ("resident.compatibility.model.name",),
                ("model_identity.name",),
                None,
                None,
                (),
            ),
            (
                "revision",
                ("resident.compatibility.model.source_sha",),
                ("model_identity.source_sha",),
                None,
                None,
                (),
            ),
        ),
        "settings": (
            (
                "dtype",
                ("profile.precision",),
                "bf16-mixed",
                ("32-true", "bf16-mixed"),
                ("profile.precision", "resident.compatibility.precision"),
                "dtype",
            ),
            ("seed", (), UNSET, (), ("resident.request.seed",), ""),
            ("seeds", ("profile.seeds",), UNSET, (), ("profile.seeds",), ""),
            (
                "mode",
                ("profile.mode",),
                UNSET,
                ("equilibrium", "propagation"),
                ("profile.mode",),
                "",
            ),
            ("num_steps", ("profile.num_steps",), UNSET, (), ("profile.num_steps",), ""),
            ("batch_size", ("profile.batch_size",), UNSET, (), ("profile.batch_size",), ""),
            (
                "samples_per_seed",
                ("profile.samples_per_seed",),
                UNSET,
                (),
                ("profile.samples_per_seed",),
                "",
            ),
        ),
        "observed": (("dtype", "metadata", "resolved_profile.precision"),),
    },
    "absolute_stability": {
        "model": (
            (
                "name",
                ("model", "resident.request.model"),
                ("variant",),
                None,
                None,
                (("esm3", "esm3dg", "ESM3dG"), ("saprot", "saprotdg", "SaProtdG")),
            ),
        ),
        "settings": (
            ("seed", ("seed",), 0, (), ("resident.request.seed",), ""),
            (
                "ensemble",
                ("ensemble",),
                "augmented",
                ("augmented", "plain"),
                ("ensemble", "resident.request.ensemble"),
                "",
            ),
        ),
        "observed": (("seed", "resident", "seed"), ("ensemble", "metadata", "variant")),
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
    model = tuple(
        (f.kind, f.applied, f.spec, f.default, f.fixed, f.equivalents) for f in declaration.model
    )
    settings = tuple(
        (s.name, s.spec, s.default, s.values, s.applied, s.normalize) for s in declaration.settings
    )
    observed = tuple((o.setting, o.source, o.path) for o in declaration.observed)
    assert model == EXPECTED[package]["model"]
    assert settings == EXPECTED[package]["settings"]
    assert observed == EXPECTED[package]["observed"]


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

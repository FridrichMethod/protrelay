"""Declared inputs, model, settings, observations and emitted roles of the BioEmu2 adapter."""

from protrelay.contracts.roles import (
    Declaration,
    FileSlot,
    ModelField,
    ObservedField,
    OutputRole,
    SettingField,
)
from protrelay.tools._precision import TRAINER_PRECISIONS


def _profile(name, **extra):
    path = f"profile.{name}"
    return SettingField(name, spec=(path,), applied=(path,), **extra)


# "msa" maps each protein instance ID to its alignment.
DECLARATION = Declaration(
    "bioemu2",
    inputs=(
        FileSlot("msa.*", "alignment", (".a3m",), "many"),
        FileSlot("chemistry_contract", "document", (".json",), parse="json"),
        FileSlot("reference_structure", "structure"),
    ),
    # The model identity is the specification mapping or, without one, the asset identity
    # file the runtime names; both end up in the resident compatibility record.
    model=(
        ModelField(applied=("resident.compatibility.model.name",), spec=("model_identity.name",)),
        ModelField(
            "revision",
            applied=("resident.compatibility.model.source_sha",),
            spec=("model_identity.source_sha",),
        ),
    ),
    settings=(
        SettingField(
            "dtype",
            spec=("profile.precision",),
            default="bf16-mixed",
            values=TRAINER_PRECISIONS,
            applied=("profile.precision", "resident.compatibility.precision"),
            normalize="dtype",
        ),
        SettingField("seed", applied=("resident.request.seed",)),
        _profile("seeds"),
        _profile("mode", values=("equilibrium", "propagation")),
        _profile("num_steps"),
        _profile("batch_size"),
        _profile("samples_per_seed"),
    ),
    # The native receipt echoes the resolved profile, which the collector compares with the
    # prepared profile.
    observed=(ObservedField("dtype", "metadata", "resolved_profile.precision"),),
    outputs=(
        OutputRole("receipt", "document", "receipt", formats=(".json",)),
        # One set of files per seed of the profile; the role is "<seed>/<file name>".
        OutputRole(
            "{seed}/coordinates.npz",
            "trajectory",
            "raw_native",
            cardinality="many",
            dimensions=("seed",),
            formats=(".npz",),
        ),
        OutputRole(
            "{seed}/samples.xtc",
            "trajectory",
            "raw_native",
            cardinality="many",
            dimensions=("seed",),
            formats=(".xtc",),
        ),
        OutputRole(
            "{seed}/topology.cif",
            "structure",
            "raw_native",
            cardinality="many",
            dimensions=("seed",),
            formats=(".cif",),
        ),
        OutputRole(
            "{seed}/atoms.json",
            "document",
            "derived",
            cardinality="many",
            dimensions=("seed",),
            formats=(".json",),
        ),
        OutputRole(
            "{seed}/physicality.json",
            "document",
            "derived",
            cardinality="many",
            dimensions=("seed",),
            formats=(".json",),
        ),
    ),
)

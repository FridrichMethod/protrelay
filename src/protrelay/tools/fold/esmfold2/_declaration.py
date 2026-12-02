"""Declared inputs, model, settings and observations of the ESMFold2 adapter."""

from protrelay.contracts.roles import Declaration, FileSlot, ModelField

from .. import _declared as common

# "msa" maps each protein instance ID to paired and unpaired A3M sources (Full only).
DECLARATION = Declaration(
    "esmfold2",
    inputs=(
        FileSlot("msa.*.paired", "alignment", (".a3m",), "many", optional=True),
        FileSlot("msa.*.unpaired", "alignment", (".a3m",), "many", optional=True),
    ),
    # The execution label selects the variant; the registry names the two checkpoints.
    model=(
        ModelField(
            applied=("resident.request.model.name",),
            fixed="{label}",
            equivalents=(
                ("esmfold2-fast", "biohub/ESMFold2-Fast"),
                ("esmfold2-full", "biohub/ESMFold2"),
            ),
        ),
    ),
    settings=(
        common.setting("samples_per_seed", 1),
        common.dtype(),
        common.setting("num_loops", 3),
        common.setting("num_sampling_steps", 50),
        common.kernels(),
        common.seed(),
    ),
)

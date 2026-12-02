"""Declared inputs, model, settings and observations of the OpenDDE adapter."""

from protrelay.contracts.roles import UNSET, Declaration, FileSlot, ModelField, ObservedField

from .. import _declared as common

# OpenDDE shares the Protenix entity encoding; it accepts local MSAs but no templates.
DECLARATION = Declaration(
    "opendde",
    inputs=(
        FileSlot("msa.*.paired", "alignment", (".a3m",), "many", optional=True),
        FileSlot("msa.*.unpaired", "alignment", (".a3m",), "many", optional=True),
    ),
    # The model comes from the runtime map, or from the only model of the selected revision.
    model=(
        ModelField(applied=("resident.request.model.name",), spec=("runtime.model_name",)),
        ModelField(
            "revision",
            applied=("resident.request.runtime.source_sha",),
            spec=("runtime.source_sha",),
        ),
    ),
    settings=(
        common.dtype(),
        common.setting("num_cycles", 10),
        common.setting("num_steps", 200),
        common.setting("samples_per_seed", 1),
        common.setting("guided", UNSET),
        common.setting("use_msa", UNSET),
        common.kernels(),
        common.seed(),
    ),
    observed=(
        ObservedField("dtype", "resident", "metrics.dtype"),
        ObservedField("samples_per_seed", "resident", "metrics.samples_per_seed"),
        ObservedField("num_cycles", "resident", "metrics.num_cycles"),
        ObservedField("num_steps", "resident", "metrics.num_steps"),
        ObservedField("guided", "resident", "metrics.guidance"),
    ),
)

"""Declared inputs, model, settings, observations and emitted roles of the OpenDDE adapter."""

from protrelay.contracts.roles import (
    UNSET,
    Declaration,
    FileSlot,
    Misplaced,
    ModelField,
    ObservedField,
    OutputRole,
    per_draw,
)

from .. import _declared as common

# Collection names a draw's artifacts "draw_<ordinal>_<role>" when the request has several
# draws per seed and "<role>" when it has one.
OUTPUTS = per_draw(
    OutputRole("structure", "structure", "folded", formats=(".cif",)),
    OutputRole("full_confidence", "confidence", "raw_native", formats=(".json",)),
    OutputRole("confidence", "confidence", "raw_native", formats=(".json",)),
)

# OpenDDE shares the Protenix entity encoding; it accepts local MSAs but no templates.
DECLARATION = Declaration(
    "opendde",
    inputs=(
        FileSlot("msa.*.paired", "alignment", (".a3m",), optional=True),
        FileSlot("msa.*.unpaired", "alignment", (".a3m",), optional=True),
    ),
    # The model comes from the runtime map, or from the first model of the selected revision.
    model=(
        ModelField(applied=("resident.request.model.name",), spec=("runtime.model_name",)),
        ModelField(
            "revision",
            applied=("resident.request.model.source_sha",),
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
    outputs=OUTPUTS,
    misplaced=(
        Misplaced("constraints", "constraint"),
        Misplaced("model", "runtime.model_name"),
        Misplaced("model_name", "runtime.model_name"),
        Misplaced("source_sha", "runtime.source_sha"),
    ),
)

"""Declared inputs, model, settings, observations and emitted roles of the Protenix adapter."""

from protrelay.contracts.roles import (
    Declaration,
    FileSlot,
    Misplaced,
    ModelField,
    ObservedField,
    OutputRole,
    UNSET,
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

# "msa" maps each protein instance ID to paired and unpaired A3M sources; "templates" maps
# it to one native template file.
DECLARATION = Declaration(
    "protenix",
    inputs=(
        FileSlot("msa.*.paired", "alignment", (".a3m",), "many", optional=True),
        FileSlot("msa.*.unpaired", "alignment", (".a3m",), "many", optional=True),
        FileSlot("templates.*", "template", (".json", ".a3m", ".hhr"), "many", optional=True),
    ),
    # The adapter accepts the checkpoint names of its resident; the registry lists two of them.
    model=(
        ModelField(
            applied=("resident.request.model.name",), spec=("model",), default="protenix-v2"
        ),
    ),
    settings=(
        common.dtype(),
        common.setting("num_cycles", 10),
        common.setting("num_steps", 200),
        common.setting("samples_per_seed", 1),
        common.setting("use_template", UNSET),
        common.setting("use_msa", UNSET),
        common.kernels(),
        common.seed(),
    ),
    observed=(
        ObservedField("dtype", "resident", "metrics.effective_dtype"),
        ObservedField("samples_per_seed", "resident", "metrics.num_samples"),
    ),
    outputs=OUTPUTS,
    misplaced=(
        Misplaced("boltz_templates", "templates", "Protenix reads one template file per instance"),
        Misplaced("constraints", "constraint"),
    ),
)

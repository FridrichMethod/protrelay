"""Declared inputs, model, settings, observations and emitted roles of the ESMFold2 adapter."""

from dataclasses import replace

from protrelay.contracts.roles import Declaration, FileSlot, Misplaced, ModelField, ObservedField, OutputRole, per_draw

from .. import _declared as common

# Collection names a draw's artifacts "draw_<ordinal>_<role>" when the request has several
# draws per seed and "<role>" when it has one. The two invalid-output roles replace the
# confidence files of a draw whose native confidence is invalid.
OUTPUTS = per_draw(
    OutputRole("structure", "structure", "folded", formats=(".cif",)),
    OutputRole("confidence", "confidence", "raw_native", formats=(".json",)),
    OutputRole("confidence_arrays", "confidence", "raw_native", formats=(".npz",)),
    OutputRole("native_invalid", "document", "receipt", optional=True, formats=(".json",)),
    OutputRole(
        "native_invalid_confidence", "confidence", "raw_native", optional=True, formats=(".npz",)
    ),
)

# "msa" maps each protein instance ID to paired and unpaired A3M sources (Full only).
DECLARATION = Declaration(
    "esmfold2",
    inputs=(
        FileSlot("msa.*.paired", "alignment", (".a3m",), optional=True),
        FileSlot("msa.*.unpaired", "alignment", (".a3m",), optional=True),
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
    observed=(ObservedField("seed", "resident", "seed"),),
    misplaced=(Misplaced("model", "variant"), Misplaced("msa_policy", requires_input="msa")),
    outputs=OUTPUTS,
)

# Fast runs the sequence-only checkpoint. The Full variant owns the A3M file slots.
BY_LABEL = {
    "esmfold2-fast": replace(
        DECLARATION,
        inputs=(),
        misplaced=(
            *DECLARATION.misplaced,
            Misplaced("msa", reason="MSAs require ESMFold2 Full"),
        ),
    ),
}

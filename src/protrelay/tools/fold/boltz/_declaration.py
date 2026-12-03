"""Declared inputs, model, settings, observations and emitted roles of the Boltz adapter."""

from protrelay.contracts.roles import (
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
# draws per seed and "<role>" when it has one. The ordinal numbers the collected draws; the
# native rank is metadata ("draws[].native_rank").
OUTPUTS = per_draw(
    OutputRole("structure", "structure", "folded", formats=(".cif",)),
    OutputRole("confidence", "confidence", "raw_native", formats=(".json",)),
    OutputRole("plddt", "confidence", "raw_native", formats=(".npz",)),
    OutputRole("pae", "confidence", "raw_native", formats=(".npz",)),
)

# "msa" maps each protein instance ID to either one native alignment or paired and
# unpaired A3M sources. "native" is the inline Boltz request; the templates it lists beyond
# "boltz_templates" are read from the files they name.
DECLARATION = Declaration(
    "boltz",
    inputs=(
        FileSlot("msa.*.native", "alignment", (".a3m", ".csv"), optional=True),
        FileSlot("msa.*.paired", "alignment", (".a3m",), optional=True),
        FileSlot("msa.*.unpaired", "alignment", (".a3m",), optional=True),
        FileSlot("boltz_templates[].cif", "template", (".cif",), optional=True),
        FileSlot("boltz_templates[].pdb", "template", (".pdb",), optional=True),
        FileSlot("native.templates[].cif", "template", (".cif",), optional=True),
        FileSlot("native.templates[].pdb", "template", (".pdb",), optional=True),
    ),
    model=(ModelField(applied=("resident.request.model.name",), fixed="boltz2_conf"),),
    settings=(
        common.setting("samples_per_seed", 1),
        common.dtype(),
        common.kernels(),
        common.setting("num_cycles", 3),
        common.setting("num_steps", 200),
        common.setting("use_potentials", True),
        common.setting("max_parallel_samples", None),
        common.seed(),
    ),
    observed=(
        ObservedField("seed", "resident", "seed"),
        ObservedField("samples_per_seed", "resident", "metrics.diffusion_samples"),
    ),
    outputs=OUTPUTS,
    misplaced=(
        Misplaced("model", reason="Boltz selects boltz2_conf"),
        Misplaced("templates", "boltz_templates", "Boltz also reads native.templates"),
        Misplaced("constraint", "constraints"),
    ),
)

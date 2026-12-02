"""Declared inputs, model, settings and observations of the Boltz adapter."""

from protrelay.contracts.roles import Declaration, FileSlot, ModelField

from .. import _declared as common

# "msa" maps each protein instance ID to either one native alignment or paired and
# unpaired A3M sources.
DECLARATION = Declaration(
    "boltz",
    inputs=(
        FileSlot("msa.*.native", "alignment", (".a3m", ".csv"), "many", optional=True),
        FileSlot("msa.*.paired", "alignment", (".a3m",), "many", optional=True),
        FileSlot("msa.*.unpaired", "alignment", (".a3m",), "many", optional=True),
        FileSlot("boltz_templates[].cif", "template", (".cif",), "many", optional=True),
        FileSlot("boltz_templates[].pdb", "template", (".pdb",), "many", optional=True),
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
)

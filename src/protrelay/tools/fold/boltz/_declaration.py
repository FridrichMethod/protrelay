"""Scientific file inputs of the Boltz adapter."""

from protrelay.contracts.roles import Declaration, FileSlot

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
)

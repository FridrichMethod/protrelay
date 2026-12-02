"""Scientific file inputs of the Protenix adapter."""

from protrelay.contracts.roles import Declaration, FileSlot

# "msa" maps each protein instance ID to paired and unpaired A3M sources; "templates" maps
# it to one native template file.
DECLARATION = Declaration(
    "protenix",
    inputs=(
        FileSlot("msa.*.paired", "alignment", (".a3m",), "many", optional=True),
        FileSlot("msa.*.unpaired", "alignment", (".a3m",), "many", optional=True),
        FileSlot("templates.*", "template", (".json", ".a3m", ".hhr"), "many", optional=True),
    ),
)

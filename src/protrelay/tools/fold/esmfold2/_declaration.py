"""Scientific file inputs of the ESMFold2 adapter."""

from protrelay.contracts.roles import Declaration, FileSlot

# "msa" maps each protein instance ID to paired and unpaired A3M sources (Full only).
DECLARATION = Declaration(
    "esmfold2",
    inputs=(
        FileSlot("msa.*.paired", "alignment", (".a3m",), "many", optional=True),
        FileSlot("msa.*.unpaired", "alignment", (".a3m",), "many", optional=True),
    ),
)

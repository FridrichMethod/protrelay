"""Scientific file inputs of the OpenDDE adapter."""

from protrelay.contracts.roles import Declaration, FileSlot

# OpenDDE shares the Protenix entity encoding; it accepts local MSAs but no templates.
DECLARATION = Declaration(
    "opendde",
    inputs=(
        FileSlot("msa.*.paired", "alignment", (".a3m",), "many", optional=True),
        FileSlot("msa.*.unpaired", "alignment", (".a3m",), "many", optional=True),
    ),
)

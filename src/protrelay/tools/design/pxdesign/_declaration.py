"""Scientific file inputs of the PXDesign adapter."""

from protrelay.contracts.roles import Declaration, FileSlot

DECLARATION = Declaration(
    "pxdesign",
    inputs=(FileSlot("native", "document", (".json",), inline=True),),
)

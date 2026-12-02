"""Scientific file inputs of the BoltzGen adapter."""

from protrelay.contracts.roles import Declaration, FileSlot

DECLARATION = Declaration(
    "boltzgen",
    inputs=(FileSlot("native", "document", (".yaml", ".yml", ".json"), inline=True),),
)

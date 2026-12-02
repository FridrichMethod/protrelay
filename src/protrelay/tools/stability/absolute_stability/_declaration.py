"""Scientific file inputs of the ESM3dG and SaProtdG stability adapter."""

from protrelay.contracts.roles import Declaration, FileSlot

DECLARATION = Declaration(
    "absolute_stability", inputs=(FileSlot("structure", "structure", (".pdb", ".cif")),)
)

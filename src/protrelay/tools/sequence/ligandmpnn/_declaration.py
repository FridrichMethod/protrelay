"""Scientific file inputs of the LigandMPNN adapter."""

from protrelay.contracts.roles import Declaration, FileSlot

DECLARATION = Declaration("ligandmpnn", inputs=(FileSlot("backbone", "structure", (".pdb",)),))

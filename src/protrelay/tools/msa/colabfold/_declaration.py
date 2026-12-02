"""Scientific file inputs of the ColabFold adapter."""

from protrelay.contracts.roles import Declaration, FileSlot

# Supplied alignments are read for the paired and unpaired modes without a remote search.
DECLARATION = Declaration(
    "colabfold",
    inputs=(FileSlot("chains[].a3m", "alignment", (".a3m",), "many", optional=True),),
)

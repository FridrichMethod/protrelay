"""Scientific file inputs of the BioEmu2 adapter."""

from protrelay.contracts.roles import Declaration, FileSlot

# "msa" maps each protein instance ID to its alignment.
DECLARATION = Declaration(
    "bioemu2",
    inputs=(
        FileSlot("msa.*", "alignment", (".a3m",), "many"),
        FileSlot("chemistry_contract", "document", (".json",)),
        FileSlot("reference_structure", "structure"),
    ),
)

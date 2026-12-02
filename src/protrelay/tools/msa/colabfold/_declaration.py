"""Declared inputs and settings of the ColabFold adapter."""

from protrelay.contracts.roles import Declaration, FileSlot, OutputRole, SettingField

# Supplied alignments are read for the paired and unpaired modes without a remote search.
# The adapter runs on CPU and has no model or precision.
DECLARATION = Declaration(
    "colabfold",
    inputs=(FileSlot("chains[].a3m", "alignment", (".a3m",), "many", optional=True),),
    settings=(
        SettingField(
            "mode",
            spec=("mode",),
            values=("paired", "unpaired", "query-only"),
            applied=("mode",),
        ),
    ),
    outputs=(
        OutputRole(
            "a3m_{chain}",
            "alignment",
            "raw_native",
            cardinality="many",
            dimensions=("chain",),
            formats=(".a3m",),
        ),
        OutputRole("provenance", "document", "receipt", formats=(".json",)),
    ),
)

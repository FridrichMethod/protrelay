"""Scientific file inputs of the BindCraft2 adapter."""

from protrelay.contracts.roles import Declaration, FileSlot

# Targets are named inside the native settings object, which is a file or an inline document.
DECLARATION = Declaration(
    "bindcraft2",
    inputs=(
        FileSlot("native", "document", (".json",), inline=True),
        FileSlot(
            "native.targets[].target_path",
            "structure",
            (".pdb", ".cif"),
            "many",
            optional=True,
        ),
    ),
)

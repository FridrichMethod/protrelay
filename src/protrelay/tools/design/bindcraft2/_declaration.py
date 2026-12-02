"""Declared inputs, model, settings and observations of the BindCraft2 adapter."""

from protrelay.contracts.roles import (
    Capability,
    Declaration,
    FileSlot,
    ModelField,
    SettingField,
)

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
    # The executed source revision; the native document names the models it runs.
    model=(
        ModelField(
            "revision",
            applied=("source_sha", "resident.request.runtime.source_sha"),
            spec=("runtime.source_sha",),
        ),
    ),
    # The run has no precision setting: JAX picks it, and a receipt reports it only when
    # the compute driver is selected with use_kernels="auto".
    settings=(
        SettingField("seed", spec=("seed",), applied=("seed", "resident.request.seed")),
        SettingField(
            "endpoint",
            spec=("endpoint",),
            default="generation",
            values=("generation", "ranked"),
            applied=("endpoint", "resident.compatibility.endpoint"),
        ),
        SettingField(
            "use_kernels",
            spec=("use_kernels",),
            default=None,
            values=(None, False, "auto"),
            applied=("resident.compatibility.use_kernels",),
        ),
    ),
    capabilities=(
        Capability(
            "use_kernels",
            True,
            "unsupported",
            "Only use_kernels='auto' selects the compute driver; True changes nothing",
        ),
    ),
)

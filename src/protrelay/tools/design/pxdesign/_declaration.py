"""Declared inputs, model, settings and observations of the PXDesign adapter."""

from protrelay.contracts.roles import Declaration, FileSlot, ModelField, SettingField

DECLARATION = Declaration(
    "pxdesign",
    inputs=(FileSlot("native", "document", (".json",), inline=True),),
    model=(ModelField(applied=("resident.request.model.name",), fixed="pxdesign_v0.1.0"),),
    settings=(
        SettingField(
            "dtype",
            spec=("dtype",),
            default="bf16",
            values=("bf16", "fp32"),
            applied=("resident.request.settings.dtype", "resident.compatibility.dtype"),
            normalize="dtype",
        ),
        SettingField(
            "num_steps",
            spec=("num_steps",),
            default=400,
            applied=("resident.request.settings.num_steps",),
        ),
        SettingField(
            "use_kernels",
            spec=("use_kernels",),
            default=False,
            values=(False, True, "auto"),
            applied=("resident.request.use_kernels", "resident.compatibility.use_kernels"),
        ),
        SettingField("seed", spec=("seed",), applied=("seed", "resident.request.seed")),
    ),
)

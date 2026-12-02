"""Declared inputs, model and settings of the ESM3dG and SaProtdG stability adapter."""

from protrelay.contracts.roles import Declaration, FileSlot, ModelField, OutputRole, SettingField

DECLARATION = Declaration(
    "absolute_stability",
    inputs=(FileSlot("structure", "structure", (".pdb", ".cif")),),
    # The execution label selects the backend; the lock registers its two models.
    model=(
        ModelField(
            applied=("model",),
            spec=("variant",),
            equivalents=(
                ("esm3", "esm3dg", "ESM3dG"),
                ("saprot", "saprotdg", "SaProtdG"),
            ),
        ),
    ),
    settings=(
        SettingField("seed", spec=("seed",), default=0, applied=("resident.request.seed",)),
        SettingField(
            "ensemble",
            spec=("ensemble",),
            default="augmented",
            values=("augmented", "plain"),
            applied=("ensemble", "resident.request.ensemble"),
        ),
    ),
    outputs=(OutputRole("score", "score", "raw_native", formats=(".json",)),),
)

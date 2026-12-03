"""Declared inputs, model and settings of the ESM3dG and SaProtdG stability adapter."""

from protrelay.contracts.roles import Declaration, FileSlot, Misplaced, ModelField, ObservedField, OutputRole, SettingField

MODELS = {"esm3dg": ("esm3", "ESM3dG"), "saprotdg": ("saprot", "SaProtdG")}

DECLARATION = Declaration(
    "absolute_stability",
    inputs=(FileSlot("structure", "structure", (".pdb", ".cif")),),
    # The execution label selects the backend; the lock registers its two models.
    model=(
        ModelField(
            applied=("model", "resident.request.model"),
            spec=("variant",),
            equivalents=tuple((name, label, upstream) for label, (name, upstream) in MODELS.items()),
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
    observed=(ObservedField("seed", "resident", "seed"), ObservedField("ensemble", "metadata", "variant")),
    misplaced=(Misplaced("model", "variant"),),
    outputs=(OutputRole("score", "score", "raw_native", formats=(".json",)),),
)

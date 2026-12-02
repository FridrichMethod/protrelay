"""Declared inputs, model, settings and observations of the LigandMPNN adapter."""

from protrelay.contracts.roles import Declaration, FileSlot, ModelField, SettingField

# The checkpoint family is the model; the lock registers the ligand_mpnn release. The adapter
# applies no precision, so a protocol dtype is reported as unsupported.
DECLARATION = Declaration(
    "ligandmpnn",
    inputs=(FileSlot("backbone", "structure", (".pdb",)),),
    model=(
        ModelField(
            applied=("resident.request.model_type", "resident.compatibility.model"),
            spec=("model_type",),
            default="ligand_mpnn",
            equivalents=(("ligand_mpnn", "ligandmpnn_v_32_020_25"),),
        ),
    ),
    settings=(
        SettingField("seed", spec=("seed",), applied=("seed", "resident.request.seed")),
        SettingField(
            "use_kernels",
            spec=("use_kernels",),
            default="auto",
            values=(False, True, "auto"),
            applied=("resident.request.use_kernels", "resident.compatibility.use_kernels"),
        ),
        SettingField(
            "use_side_chain_context",
            spec=("use_side_chain_context",),
            default=True,
            values=(False, True),
            applied=(
                "resident.request.use_side_chain_context",
                "resident.compatibility.side_chain_context",
            ),
        ),
        SettingField(
            "omit_AA", spec=("omit_AA",), default="", applied=("resident.request.omit_AA",)
        ),
    ),
)

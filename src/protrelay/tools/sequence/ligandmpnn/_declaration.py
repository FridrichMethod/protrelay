"""Declared inputs, model, settings, observations and emitted roles of the LigandMPNN adapter."""

from protrelay.contracts.roles import Declaration, FileSlot, ModelField, OutputRole, SettingField

# The checkpoint family is the model; the lock registers the ligand_mpnn release. The adapter
# applies no precision, so a protocol dtype is reported as unsupported.
DECLARATION = Declaration(
    "ligandmpnn",
    # A PDB backbone is read as it is; an mmCIF backbone is converted into the member workdir.
    inputs=(FileSlot("backbone", "structure", (".pdb", ".cif", ".mmcif")),),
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
    outputs=(
        # One native FASTA file per draw group: "sequences" for a single group and
        # "sequences_{group}" (zero-based) for a draw plan with several groups.
        OutputRole("sequences", "sequence", "raw_native", formats=(".fa",)),
        OutputRole(
            "sequences_{group}",
            "sequence",
            "raw_native",
            cardinality="many",
            dimensions=("group",),
            formats=(".fa",),
        ),
        # The record of an mmCIF backbone conversion; a PDB backbone has none.
        OutputRole(
            "structure_conversion", "document", "derived", optional=True, formats=(".json",)
        ),
    ),
)

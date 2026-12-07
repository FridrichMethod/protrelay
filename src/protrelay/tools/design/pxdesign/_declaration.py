"""Declared inputs, model, settings, observations and emitted roles of the PXDesign adapter."""

from protrelay.contracts.roles import (
    Declaration,
    FileSlot,
    GuardFacts,
    Misplaced,
    ModelField,
    OutputRole,
    RoleAlias,
    SettingField,
)
from protrelay.tools._precision import DTYPES

DECLARATION = Declaration(
    "pxdesign",
    # The native specification is a list of tasks; a task names its target structure at
    # condition.structure_file.
    inputs=(
        FileSlot(
            "native",
            "document",
            (".json",),
            inline=True,
            parse="json",
            finite=True,
            shape="container",
        ),
        FileSlot(
            "native[].condition.structure_file",
            "structure",
            (".cif", ".pdb", ".gz"),
            optional=True,
        ),
    ),
    model=(ModelField(fixed="pxdesign_v0.1.0"),),
    settings=(
        SettingField(
            "dtype",
            spec=("dtype",),
            default="bf16",
            values=DTYPES,
            normalize="dtype",
        ),
        SettingField("num_steps", spec=("num_steps",), default=400),
        SettingField(
            "use_kernels",
            spec=("use_kernels",),
            default="auto",
            values=(False, True, "auto"),
        ),
        SettingField("seed", spec=("seed",)),
    ),
    outputs=(
        OutputRole("native_structure", "structure", "raw_native", formats=(".cif",)),
        # Always the placeholder structure: every native residue is replaced.
        OutputRole(
            "backbone",
            "structure",
            "placeholder",
            formats=(".cif",),
            aliases=(RoleAlias("placeholder_structure", "placeholder.json/1"),),
        ),
        # The receipt of the placeholder preparation, not a structure.
        OutputRole("placeholder", "document", "receipt", formats=(".json",)),
    ),
    # Motif conditioning that no PXDesign input takes.
    misplaced=tuple(
        Misplaced(field, reason="PXDesign supports hotspot conditioning")
        for field in ("motif_mapping", "motif_atoms")
    ),
    guards=GuardFacts(assets=True, download="hook"),
    placeholder_format="pxdesign-xpb-backbone",
)

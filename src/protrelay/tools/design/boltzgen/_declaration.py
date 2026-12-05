"""Declared inputs, model, settings, observations and emitted roles of the BoltzGen adapter."""

from protrelay.contracts.roles import (
    ABSENT,
    Capability,
    Declaration,
    FileSlot,
    Include,
    ModelField,
    OutputRole,
    RoleAlias,
    SettingField,
)
from protrelay.tools._precision import DTYPES

_KERNELS = (False, True, "auto")


def _flag(name, flag):
    return SettingField(
        name, spec=(name,), default=ABSENT, applied=(f"resident.request.native_argv|{flag}",)
    )


# The placeholder receipt (placeholder.json, schema 1) names the prepared structure and the
# native metadata by its own vocabulary; the adapter emits them under other roles.
_RECEIPT = "placeholder.json/1"

DECLARATION = Declaration(
    "boltzgen",
    # The design specification names its structures at entities[].file.path, one file or a
    # list of files, resolved against the staged copy of the document. A named file may itself
    # be a specification: parse_file (schema.py) reads it with the duplicate-key check and takes its
    # ``path`` as the structure, once and no further, so that file is a read slot too. It does so
    # for a file whose suffix is .yaml or .yml and for every element of a list whatever its suffix
    # (it opens ``random.choice(path)`` of a list as YAML without a suffix test).
    inputs=(
        FileSlot("native", "document", (".yaml", ".yml", ".json"), inline=True, parse="boltzgen_yaml"),
        FileSlot(
            "native.entities[].file.path",
            "structure",
            (".cif", ".mmcif", ".pdb", ".yaml", ".yml"),
            optional=True,
            lists=True,
            include=Include((".yaml", ".yml"), "path", elements=True),
        ),
    ),
    model=(
        ModelField(
            "revision",
            applied=("resident.request.runtime.source_sha",),
            spec=("runtime.source_sha",),
        ),
    ),
    settings=(
        SettingField(
            "dtype",
            spec=("dtype",),
            default="bf16",
            values=DTYPES,
            applied=("resident.request.settings.dtype", "resident.compatibility.dtype"),
            normalize="dtype",
        ),
        SettingField(
            "use_kernels",
            spec=("use_kernels",),
            default="auto",
            values=_KERNELS,
            applied=("resident.request.use_kernels", "resident.compatibility.use_kernels"),
        ),
        SettingField("seed", spec=("seed",), applied=("seed", "resident.request.seed")),
        _flag("step_scale", "--step_scale"),
        _flag("noise_scale", "--noise_scale"),
        _flag("sampling_steps", "sampling_steps="),
        _flag("recycling_steps", "recycling_steps="),
    ),
    # The command line never carries a precision. Only a resolved kernel selection of
    # fp32 adds trainer.precision=32-true, and no receipt that the worker reads returns the
    # precision that ran.
    capabilities=(
        Capability(
            "dtype",
            "fp32",
            "supported",
            "The driver adds trainer.precision=32-true when the kernel selection is fp32",
            given=(("use_kernels", "auto"),),
        ),
        Capability(
            "dtype",
            "bf16",
            "unverifiable",
            "A device whose selection is fp32 refuses the request; the precision that ran is "
            "not returned; bf16 is the native default, which the adapter neither sets nor reads",
            given=(("use_kernels", "auto"),),
        ),
        Capability(
            "dtype",
            "fp32",
            "unsupported",
            "Without use_kernels='auto' the command line carries no precision override",
            given=(("use_kernels", False),),
        ),
        Capability(
            "dtype",
            "fp32",
            "unsupported",
            "Without use_kernels='auto' the command line carries no precision override",
            given=(("use_kernels", True),),
        ),
        Capability(
            "dtype",
            "bf16",
            "unverifiable",
            "The native default precision applies; the adapter neither sets nor reads it",
            given=(("use_kernels", False),),
        ),
        Capability(
            "dtype",
            "bf16",
            "unverifiable",
            "The native default precision applies; the adapter neither sets nor reads it",
            given=(("use_kernels", True),),
        ),
    ),
    outputs=(
        OutputRole("protocol", "document", "receipt", formats=(".json",)),
        OutputRole("native_structure", "structure", "raw_native", formats=(".cif",)),
        # The receipt of the placeholder preparation, not a structure.
        OutputRole("placeholder", "document", "receipt", optional=True, formats=(".json",)),
        OutputRole(
            "native_metadata",
            "document",
            "raw_native",
            optional=True,
            formats=(".npz",),
            aliases=(RoleAlias("boltzgen_native_metadata", _RECEIPT),),
        ),
        # The sequence-ready backbone. Metadata "sequence_is_placeholder" tells whether it is
        # the placeholder structure (True) or the native file itself under a second role
        # with the same digest (False).
        OutputRole(
            "backbone",
            "structure",
            "placeholder",
            formats=(".cif",),
            aliases=(RoleAlias("placeholder_structure", _RECEIPT),),
        ),
        OutputRole("features", "document", "derived", optional=True, formats=(".json",)),
        OutputRole("projection", "document", "derived", optional=True, formats=(".json",)),
    ),
)

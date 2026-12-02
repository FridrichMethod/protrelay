"""Declared inputs, model, settings and observations of the BoltzGen adapter."""

from protrelay.contracts.roles import (
    ABSENT,
    Capability,
    Declaration,
    FileSlot,
    ModelField,
    SettingField,
)

_KERNELS = (False, True, "auto")


def _flag(name, flag):
    return SettingField(
        name, spec=(name,), default=ABSENT, applied=(f"resident.request.native_argv|{flag}",)
    )


DECLARATION = Declaration(
    "boltzgen",
    inputs=(FileSlot("native", "document", (".yaml", ".yml", ".json"), inline=True),),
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
            values=("bf16", "fp32"),
            applied=("resident.request.settings.dtype", "resident.compatibility.dtype"),
            normalize="dtype",
        ),
        SettingField(
            "use_kernels",
            spec=("use_kernels",),
            default=False,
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
            "The selection resolves fp32 on some devices and the precision that ran is not "
            "returned; bf16 is the native default, which the adapter neither sets nor reads",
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
)

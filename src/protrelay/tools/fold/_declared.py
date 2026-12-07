"""Settings every fold adapter declares through ``_request.options``."""

from protrelay.contracts.roles import UNSET, SettingField
from protrelay.tools._precision import DTYPES

KERNELS = (False, True, "auto")


def setting(name, default, *, values=(), normalize=""):
    """A ``spec["settings"]`` entry that ``_request.build`` records in the requested settings."""
    return SettingField(
        name,
        spec=(f"settings.{name}",),
        default=default,
        values=values,
        normalize=normalize,
    )


def dtype(default="bf16"):
    return setting("dtype", default, values=DTYPES, normalize="dtype")


def kernels():
    return setting("use_kernels", "auto", values=KERNELS)


def seed():
    """The native seed ``_request.name_and_seed`` reads from the top level of the spec."""
    return SettingField("seed", spec=("seed",), default=0)


__all__ = ["DTYPES", "KERNELS", "UNSET", "dtype", "kernels", "seed", "setting"]

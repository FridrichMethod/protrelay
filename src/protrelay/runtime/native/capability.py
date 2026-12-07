"""Kernel facts of the native side, one row per adapter package.

``KERNELS`` states whether the tool asks the shared kernel policy (``_kernel_policy``) which
optional fused operators to use, which family it probes and whether a device of compute
capability 7 forces ``fp32``.

The module is standard library only. ``tests/runtime/test_policy.py`` compares the rows with
the behavior of ``_kernel_policy`` and with the sources of the native modules.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from protrelay.tools import package_name


@dataclass(frozen=True)
class KernelFacts:
    """How a tool takes part in kernel selection.

    ``policy`` is ``"shared"`` when the tool calls the shared decision, ``"own"`` when it
    implements its own selection and ``"none"`` when it has no optional kernel path.
    ``optional`` names the fused family the shared policy probes for the tool, or ``None``
    when the shared policy only records that the optional path is not applicable.
    ``fp32_on_cc7`` is true when the policy selects ``fp32`` on compute capability 7 devices.
    """

    policy: Literal["shared", "own", "none"]
    optional: Literal["cuequivariance", "esm", "layernorm"] | None = None
    fp32_on_cc7: bool = False

    def __post_init__(self):
        if self.policy not in ("shared", "own", "none"):
            raise ValueError(f"Unknown kernel policy {self.policy!r}")
        if self.policy != "shared" and (self.optional or self.fp32_on_cc7):
            raise ValueError("Only a shared kernel policy has optional families")


_CUEQ = KernelFacts("shared", "cuequivariance", True)

KERNELS: dict[str, KernelFacts] = {
    "rfd4": KernelFacts("shared", None, True),
    "bindcraft2": KernelFacts("own"),
    "boltzgen": _CUEQ,
    "pxdesign": KernelFacts("shared", "layernorm", True),
    "ligandmpnn": KernelFacts("shared"),
    "colabfold": KernelFacts("none"),
    "esmfold2": KernelFacts("shared", "esm", True),
    "boltz": _CUEQ,
    "protenix": _CUEQ,
    "opendde": _CUEQ,
    "bioemu2": KernelFacts("none"),
    "absolute_stability": KernelFacts("none"),
}


def kernel_facts(label: str) -> KernelFacts:
    return KERNELS[package_name(label)]


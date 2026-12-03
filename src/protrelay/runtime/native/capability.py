"""Kernel and guard facts of the native side, one row per adapter package.

Two tables state what the tool itself does inside the vendor environment, so that a host can
tell which guarantees the tool provides and which only a binding can supply.

``KERNELS``  Whether the tool asks the shared kernel policy (``_kernel_policy``) which
             optional fused operators to use, which family it probes and whether a device of
             compute capability 7 forces ``fp32``.
``GUARDS``   Which source and download guards the native modules enforce themselves.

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


@dataclass(frozen=True)
class GuardFacts:
    """The guards a tool's native modules enforce themselves.

    ``clean`` is ``"tracked"`` when the native side refuses a checkout with tracked
    modifications. ``imports`` is true when it checks that the vendor package was imported
    from the bound checkout, and ``assets`` when it re-hashes the bound asset files.
    ``download`` is how it keeps the vendor from fetching files: ``"hook"`` replaces the
    vendor downloader, ``"env"`` sets the offline variables of the hub libraries,
    ``"precheck"`` requires every local file before the vendor import, ``"protocol"``
    records and checks a no-download receipt and ``"none"`` leaves it to the environment.
    ``network`` lists the intentional network modes of the tool (``"msa"`` for the search
    service client).
    """

    clean: Literal["tracked"] | None = None
    imports: bool = False
    assets: bool = False
    download: Literal["hook", "env", "precheck", "protocol", "none"] = "none"
    network: tuple[str, ...] = ()

    def __post_init__(self):
        if self.clean not in (None, "tracked"):
            raise ValueError(f"Unknown cleanliness guard {self.clean!r}")
        if self.download not in ("hook", "env", "precheck", "protocol", "none"):
            raise ValueError(f"Unknown download guard {self.download!r}")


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

GUARDS: dict[str, GuardFacts] = {
    "rfd4": GuardFacts(download="env"),
    "bindcraft2": GuardFacts("tracked", True, True, "hook"),
    "boltzgen": GuardFacts(download="protocol"),
    "pxdesign": GuardFacts(assets=True, download="hook"),
    "ligandmpnn": GuardFacts(),
    "colabfold": GuardFacts(network=("msa",)),
    "esmfold2": GuardFacts(),
    "boltz": GuardFacts(),
    "protenix": GuardFacts(download="precheck"),
    "opendde": GuardFacts("tracked", True, True, "hook"),
    "bioemu2": GuardFacts("tracked", True, True, "env"),
    "absolute_stability": GuardFacts(download="env"),
}


def kernel_facts(label: str) -> KernelFacts:
    return KERNELS[package_name(label)]


def guard_facts(label: str) -> GuardFacts:
    return GUARDS[package_name(label)]

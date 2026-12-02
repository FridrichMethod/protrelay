"""The four native interface facts every adapter package declares.

A tool reaches its vendor environment through up to four separate interfaces. Each is a
fact of its own, declared once per adapter package and checked by tests without any vendor
installation:

``COLD``      How a one-shot native process starts: the file ``prepare`` puts at ``argv[0]``.
``RESIDENT``  The resident batch protocol: the packaged module that defines
              ``Adapter(request).predict(request)``, its engine, and the member record the
              resident process writes for every request.
``LOAD``      Load-time compatibility: where the adapter states the ``ADAPTER_API`` levels it
              serves, and the native-side module that reads the sibling ``lock.json`` itself.
``REPLAY``    Ordered replay: the unit that fixes the member order of one native RNG stream.

A table holds ``None`` for an adapter that has no such interface, so a new adapter must state
that it does not have one. The module is standard library only. A vendor process never
imports it; hosts and tests do.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ENGINES = ("cpu", "jax", "torch")

# Keys of every member record that the resident process writes (``resident.write_result``).
# A failed member adds ``error``; a successful one adds ``metrics`` and the engine's device keys.
MEMBER_KEYS = frozenset(
    {
        "index",
        "pid",
        "ok",
        "seed",
        "executable",
        "python",
        "model_initialized",
        "elapsed_seconds",
    }
)
MEMBER_SUCCESS_KEYS = frozenset({"device", "metrics"})
MEMBER_FAILURE_KEYS = frozenset({"error"})


@dataclass(frozen=True)
class ColdArgv:
    """How a one-shot native process starts.

    ``entry`` is ``"packaged"`` when ``prepare`` returns a script that ships beside the
    adapter (``script`` names it), ``"vendor"`` when ``argv[0]`` is a script of the bound
    vendor checkout (``script`` is its basename) and ``"none"`` when ``argv`` is empty
    because the tool runs only resident.
    """

    entry: Literal["packaged", "vendor", "none"]
    script: str | None = None

    def __post_init__(self):
        if self.entry not in ("packaged", "vendor", "none"):
            raise ValueError(f"Unknown cold entry {self.entry!r}")
        if (self.entry == "none") != (self.script is None):
            raise ValueError("Only an empty argv has no script")


@dataclass(frozen=True)
class ResidentMember:
    """The resident batch interface of one adapter package.

    ``module`` is the packaged file that defines ``Adapter(request)`` with a
    ``predict(request)`` method returning a JSON mapping, ``engine`` the device library the
    resident process initializes and seeds. Every request carries a nonnegative integer
    ``seed``. The resident process answers each member with a record whose keys are
    ``MEMBER_KEYS`` plus ``MEMBER_SUCCESS_KEYS`` or ``MEMBER_FAILURE_KEYS``.
    """

    module: str
    engine: Literal["cpu", "jax", "torch"]

    def __post_init__(self):
        if self.engine not in ENGINES:
            raise ValueError(f"Unknown engine {self.engine!r}")
        if not self.module.endswith(".py"):
            raise ValueError("A resident module is a Python file")


@dataclass(frozen=True)
class LoadTime:
    """Load-time compatibility of one adapter package.

    ``adapter_api`` states whether the package exposes ``ADAPTER_API``, the frozenset of
    ``adapter_api`` levels it serves, that ``check_source_revision`` and the install step
    compare with the registered revisions. ``native_lock`` names the native-side module that
    reads the sibling ``lock.json`` with the standard library, or is ``None``. ``registry``
    is false for a tool without a vendor source.
    """

    adapter_api: bool
    native_lock: str | None = None
    registry: bool = True

    def __post_init__(self):
        if self.registry != self.adapter_api:
            raise ValueError("A registered tool states its adapter_api levels, others do not")
        if self.native_lock is not None and not self.registry:
            raise ValueError("A tool without a registry reads no lock")


@dataclass(frozen=True)
class OrderedReplay:
    """The unit that fixes the member order of one native RNG stream.

    ``prepare`` records the unit under ``settings[unit]``: ``seed``, ``batch_size`` and the
    ``members`` list in registered order, each with its ``member_id``, ``requested_seed``
    and input digest. ``settings[identity]`` is the identity of the whole unit, so a changed
    order, width, seed or member changes it. ``collect`` accepts a member only when the
    observed native order is a prefix of the registered order.
    """

    unit: str = "replay"
    identity: str = "replay_id"
    members: str = "ordered_members"


COLD: dict[str, ColdArgv] = {
    "rfd4": ColdArgv("packaged", "_generate.py"),
    "bindcraft2": ColdArgv("packaged", "_bindcraft2_driver.py"),
    "boltzgen": ColdArgv("packaged", "_boltzgen_driver.py"),
    "pxdesign": ColdArgv("packaged", "_launch.py"),
    "ligandmpnn": ColdArgv("vendor", "run.py"),
    "colabfold": ColdArgv("packaged", "driver.py"),
    "esmfold2": ColdArgv("none"),
    "boltz": ColdArgv("none"),
    "protenix": ColdArgv("none"),
    "opendde": ColdArgv("none"),
    "bioemu2": ColdArgv("packaged", "_bioemu2_driver.py"),
    "absolute_stability": ColdArgv("packaged", "_stability_driver.py"),
}

RESIDENT: dict[str, ResidentMember | None] = {
    "rfd4": None,
    "bindcraft2": ResidentMember("_resident_bindcraft2.py", "jax"),
    "boltzgen": ResidentMember("_resident_boltzgen.py", "torch"),
    "pxdesign": ResidentMember("_resident_pxdesign.py", "torch"),
    "ligandmpnn": ResidentMember("_resident_ligandmpnn.py", "torch"),
    "colabfold": None,
    "esmfold2": ResidentMember("resident.py", "torch"),
    "boltz": ResidentMember("resident.py", "torch"),
    "protenix": ResidentMember("resident.py", "torch"),
    "opendde": ResidentMember("resident.py", "torch"),
    "bioemu2": ResidentMember("_resident_bioemu2.py", "torch"),
    "absolute_stability": ResidentMember("_resident_stability.py", "torch"),
}

LOAD: dict[str, LoadTime] = {
    "rfd4": LoadTime(True),
    "bindcraft2": LoadTime(True),
    "boltzgen": LoadTime(True),
    "pxdesign": LoadTime(True),
    "ligandmpnn": LoadTime(True, native_lock="_resident_ligandmpnn.py"),
    "colabfold": LoadTime(False, registry=False),
    "esmfold2": LoadTime(True),
    "boltz": LoadTime(True),
    "protenix": LoadTime(True),
    "opendde": LoadTime(True, native_lock="_opendde_driver.py"),
    "bioemu2": LoadTime(True, native_lock="_bioemu2_driver.py"),
    "absolute_stability": LoadTime(True),
}

REPLAY: dict[str, OrderedReplay | None] = {
    "rfd4": OrderedReplay(),
    "bindcraft2": None,
    "boltzgen": None,
    "pxdesign": None,
    "ligandmpnn": None,
    "colabfold": None,
    "esmfold2": None,
    "boltz": None,
    "protenix": None,
    "opendde": None,
    "bioemu2": None,
    "absolute_stability": None,
}

PACKAGES = tuple(COLD)


def package_of(label: str) -> str:
    """The adapter package name of an execution label or of the package itself."""
    if label in COLD:
        return label
    from protrelay.tools import TOOLS

    if label not in TOOLS:
        raise ValueError(f"Unknown tool {label!r}")
    return TOOLS[label].rsplit(".", 1)[1]


def cold(label: str) -> ColdArgv:
    return COLD[package_of(label)]


def resident(label: str) -> ResidentMember | None:
    return RESIDENT[package_of(label)]


def load_time(label: str) -> LoadTime:
    return LOAD[package_of(label)]


def replay(label: str) -> OrderedReplay | None:
    return REPLAY[package_of(label)]

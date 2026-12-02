"""Tool capability facts and the source and offline policy a binding declares.

Two kinds of fact meet here.

A *tool* states what it can do: ``precision_facts`` and ``kernel_facts`` read the adapter's
declaration (settings, capability rules, observed fields) and the driver-side tables of
``protrelay.runtime.native.capability``.

A *binding* states what its installation guarantees, in ``source["capabilities"]``:

``clean``    ``"tracked"`` (no modified or staged tracked file) or ``"all"`` (additionally no
             untracked file that git does not ignore) at the checkout's HEAD.
``imports``  ``"checkout"``: the vendor package is imported from the bound checkout.
``assets``   ``"consumed"``: the native process reads exactly the bound asset files.
``offline``  true when the installation holds every file the run needs, so no network is used.
``caches``   names of the caches the installation provides, each an asset role or a
             ``native`` key of the binding.
``network``  intentional network modes the installation permits (``"msa"``).

Nothing here changes a legacy run. ``check_policy`` does nothing for the legacy profile; the
``"validated"`` profile (a shard with ``execution_mode`` ``validated``) verifies what the
host can verify and fails when a declared capability does not hold or contradicts the
tool's facts. A capability the binding does not declare is reported as ``not declared`` and
never fails.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from protrelay.contracts.roles import Capability, ObservedField

from .native.capability import GuardFacts, KernelFacts, guard_facts
from .native.capability import kernel_facts as _driver_kernel_facts

CLEAN = ("tracked", "all")
IMPORTS = ("checkout",)
ASSETS = ("consumed",)
NETWORK = ("msa",)
KEYS = frozenset({"clean", "imports", "assets", "offline", "caches", "network"})
VALIDATED = "validated"


@dataclass(frozen=True)
class PrecisionFacts:
    """What a tool claims about numeric precision.

    ``declared`` is false for a tool that applies no precision. ``values`` and ``default``
    are the accepted ``dtype`` spellings and the one ``prepare`` applies, ``observed`` the
    receipt fields that report the executed dtype (empty when no receipt does) and ``rules``
    the capability rules for ``dtype``.
    """

    tool: str
    declared: bool
    values: tuple[Any, ...] = ()
    default: Any = None
    observed: tuple[ObservedField, ...] = ()
    rules: tuple[Capability, ...] = ()
    _declaration: Any = field(default=None, repr=False, compare=False)

    def result(self, dtype: Any, **given: Any) -> tuple[str, str]:
        """``(result, reason)`` for a requested dtype and the other requested settings."""
        if not self.declared:
            return "unsupported", f"{self.tool} applies no precision"
        from protrelay.execution.alignment import capability

        return capability(self._declaration, "dtype", dtype, given)


@dataclass(frozen=True)
class KernelPolicyFacts:
    """What a tool claims about optional kernels.

    ``values`` and ``default`` describe the ``use_kernels`` setting (empty when undeclared),
    ``rules`` its capability rules and ``driver`` the driver-side facts.
    """

    tool: str
    values: tuple[Any, ...]
    default: Any
    rules: tuple[Capability, ...]
    driver: KernelFacts


def precision_facts(label: str) -> PrecisionFacts:
    from protrelay.tools import declaration

    decl = declaration(label)
    try:
        setting = decl.setting("dtype")
    except KeyError:
        return PrecisionFacts(label, False)
    return PrecisionFacts(
        label,
        True,
        setting.values,
        setting.default,
        tuple(o for o in decl.observed if o.setting == "dtype"),
        tuple(c for c in decl.capabilities if c.setting == "dtype"),
        decl,
    )


def kernel_policy_facts(label: str) -> KernelPolicyFacts:
    from protrelay.tools import declaration

    decl = declaration(label)
    try:
        setting = decl.setting("use_kernels")
        values, default = setting.values, setting.default
    except KeyError:
        values, default = (), None
    rules = tuple(c for c in decl.capabilities if c.setting == "use_kernels")
    return KernelPolicyFacts(label, values, default, rules, _driver_kernel_facts(label))


@dataclass(frozen=True)
class Capabilities:
    """The validated ``source["capabilities"]`` of a binding."""

    clean: str | None = None
    imports: str | None = None
    assets: str | None = None
    offline: bool = False
    caches: tuple[str, ...] = ()
    network: tuple[str, ...] = ()

    @property
    def declared(self) -> bool:
        return self != Capabilities()


def declared_capabilities(binding: dict) -> Capabilities:
    """Validate and return the capabilities a binding document declares (none by default)."""
    source = binding.get("source", {})
    raw = source.get("capabilities") if isinstance(source, dict) else None
    if raw is None:
        return Capabilities()
    if not isinstance(raw, dict):
        raise ValueError("source.capabilities must be an object")  # noqa: TRY004 - bad bindings are ValueErrors
    unknown = sorted(set(raw) - KEYS)
    if unknown:
        raise ValueError(f"Unknown source capabilities {unknown}")
    for key, allowed in (("clean", CLEAN), ("imports", IMPORTS), ("assets", ASSETS)):
        if key in raw and raw[key] not in allowed:
            raise ValueError(f"source.capabilities.{key} must be one of {list(allowed)}")
    if "offline" in raw and type(raw["offline"]) is not bool:
        raise ValueError("source.capabilities.offline must be boolean")
    for key, allowed in (("caches", None), ("network", NETWORK)):
        value = raw.get(key, [])
        if (
            not isinstance(value, list)
            or any(not isinstance(item, str) or not item for item in value)
            or len(set(value)) != len(value)
            or (allowed and not set(value) <= set(allowed))
        ):
            raise ValueError(
                f"source.capabilities.{key} must be a list of distinct "
                + (f"names from {list(allowed)}" if allowed else "cache names")
            )
    return Capabilities(
        raw.get("clean"),
        raw.get("imports"),
        raw.get("assets"),
        raw.get("offline", False),
        tuple(raw.get("caches", ())),
        tuple(raw.get("network", ())),
    )


@dataclass(frozen=True)
class SourceState:
    """The git state of a vendor checkout: HEAD, tracked changes and untracked files.

    ``hidden`` lists tracked paths that carry an assume-unchanged or skip-worktree flag. Git
    does not compare those files with HEAD, so a checkout that has any cannot be proven clean.
    """

    head: str
    modified: tuple[str, ...]
    untracked: tuple[str, ...]
    hidden: tuple[str, ...] = ()


def _git_environment() -> dict[str, str]:
    """The caller's environment without ``GIT_*`` variables, and without optional index locks."""
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env["GIT_OPTIONAL_LOCKS"] = "0"
    return env


def _filter_names(run) -> list[str]:
    """The names of the filter drivers git's configuration defines, whatever their commands."""
    done = run("config", "--name-only", "--get-regexp", r"^filter\.", check=False)
    names = []
    for key in done.stdout.decode("utf-8", "surrogateescape").splitlines():
        # filter.<name>.<variable>; the name may itself contain dots.
        name = key.removeprefix("filter.").rpartition(".")[0]
        if name and name not in names:
            names.append(name)
    return names


def source_state(checkout: str | Path) -> SourceState:
    """Read HEAD, the tracked changes (staged or not), the untracked, unignored files and the
    paths hidden from git's comparison.

    The checkout must be the root of a git repository with a commit; otherwise ``ValueError``
    names it. A directory inside another repository is refused, because git would discover and
    verify the enclosing repository.

    The checkout is only read. Git runs without optional locks, so the index is never refreshed
    or rewritten. Inherited ``GIT_*`` variables do not redirect the repository. Nothing the
    checkout or the user's git configuration names as a command runs: ``core.fsmonitor`` is
    disabled, and every configured filter driver (``filter.<name>.clean``, ``smudge``,
    ``process``, and ``required``, which would turn the missing command into an error) is
    overridden, because ``git status`` applies a clean filter to a file whose stat data are
    stale. Other settings are read as configured. The ``hidden`` paths come from NUL-separated
    output and are decoded with the file system encoding, so a name that is not valid UTF-8
    survives as surrogate escapes; the ``modified`` and ``untracked`` entries keep the
    spelling git prints, in which such a name is quoted.
    """
    root = str(checkout)

    def run(*args, config=(), check=True):
        command = ["git", "--no-optional-locks", "-c", "core.fsmonitor=false"]
        for item in config:
            command += ["-c", item]
        try:
            return subprocess.run(
                [*command, "-C", root, *args],
                capture_output=True,
                timeout=30,
                env=_git_environment(),
                check=check,
            )
        except subprocess.CalledProcessError as error:
            detail = error.stderr.decode("utf-8", "replace").strip()
            raise ValueError(f"Source checkout {root} cannot be read by git: {detail}") from error

    if not Path(root).is_dir():
        raise ValueError(f"Source checkout {root} is not a directory")
    top = os.fsdecode(run("rev-parse", "--show-toplevel").stdout).strip()
    if os.path.realpath(top) != os.path.realpath(root):
        raise ValueError(f"Source checkout {root} is not the root of its git repository ({top})")
    try:
        head = run("rev-parse", "--verify", "HEAD").stdout.decode().strip()
    except ValueError as error:
        raise ValueError(f"Source checkout {root} has no commit") from error.__cause__
    config = []
    for name in _filter_names(run):
        if "=" in name or "\n" in name:
            raise ValueError(
                f"Source checkout {root} defines filter driver {name!r}, which cannot be disabled"
            )
        config += [f"filter.{name}.{key}=" for key in ("clean", "smudge", "process")]
        config.append(f"filter.{name}.required=false")
    modified, untracked = [], []
    status = run("status", "--porcelain", "--untracked-files=all", config=config)
    for line in status.stdout.decode("utf-8", "surrogateescape").splitlines():
        (untracked if line.startswith("??") else modified).append(line[3:])
    hidden = []
    for entry in run("ls-files", "-v", "-z").stdout.split(b"\0"):
        tag, _, path = entry.partition(b" ")
        if path and (tag.islower() or tag == b"S"):  # assume-unchanged, or skip-worktree
            hidden.append(os.fsdecode(path))
    return SourceState(head, tuple(modified), tuple(untracked), tuple(hidden))


def check_policy(tool: str, binding: dict, profile: str | None = None) -> dict[str, str]:
    """Verify the capabilities a binding declares under an explicitly chosen profile.

    The legacy profile (``None``) checks nothing and returns an empty report. Under
    ``"validated"`` the result maps each capability to ``verified`` (the host proved it),
    ``declared`` (it holds by the binding's word and the tool's own guard), ``unverifiable``
    (declared, but neither host nor tool can prove it) or ``not declared``.
    A declared capability that fails, or that contradicts the tool's facts, raises
    ``ValueError``.
    """
    if profile is None:
        return {}
    if profile != VALIDATED:
        raise ValueError(f"Unknown execution profile {profile!r}")
    wanted = declared_capabilities(binding)
    guards: GuardFacts = guard_facts(tool)
    source = binding.get("source", {})
    report = {}
    if wanted.clean is None:
        report["clean"] = "not declared"
    else:
        checkout = source.get("checkout")
        if not checkout:
            raise ValueError("A clean-source capability needs source.checkout")
        state = source_state(checkout)
        if source.get("revision", state.head) != state.head:
            raise ValueError(f"Bound source revision changed: {checkout}")
        if state.modified:
            raise ValueError(f"Source checkout has tracked changes: {list(state.modified)[:5]}")
        if wanted.clean == "all" and state.untracked:
            raise ValueError(f"Source checkout has untracked files: {list(state.untracked)[:5]}")
        # Git does not compare a hidden file with HEAD, so cleanliness is the binding's word.
        report["clean"] = "unverifiable" if state.hidden else "verified"
    for name, value, guarded in (
        ("imports", wanted.imports, guards.imports),
        ("assets", wanted.assets, guards.assets),
    ):
        if value is None:
            report[name] = "not declared"
        else:
            # The host cannot see inside the native process; only a tool that checks says so.
            report[name] = "declared" if guarded else "unverifiable"
    if wanted.network and not set(wanted.network) <= set(guards.network):
        raise ValueError(
            f"{tool} has no network mode {sorted(set(wanted.network) - set(guards.network))}"
        )
    if wanted.offline and wanted.network:
        raise ValueError("A binding is offline or permits a network mode, not both")
    if wanted.offline:
        if guards.network and binding.get("native", {}).get("offline") is not True:
            raise ValueError(
                f"{tool} searches over the network; an offline binding sets native.offline"
            )
        known = set(binding.get("assets", {})) | set(binding.get("native", {}))
        missing = sorted(set(wanted.caches) - known)
        if missing:
            raise ValueError(f"Offline caches {missing} are neither assets nor native options")
        # The host cannot see a download. Only a tool that guards downloads, or whose
        # cache-only option was checked above, turns the binding's word into a guarantee.
        guarded = guards.download != "none" or bool(guards.network)
        report["offline"] = "declared" if guarded else "unverifiable"
    else:
        report["offline"] = "not declared"
    report["network"] = "declared" if wanted.network else "not declared"
    return report

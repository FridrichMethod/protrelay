"""Registry of the native source revisions each tool adapter supports.

Every tool with a vendor source ships a schema 2 ``lock.json`` next to its adapter. The file
lists the registered revisions; a revision is selected by the full 40-hex ``source.sha`` of the
vendor checkout, and ``id`` is only a label. This module reads those files with the standard
library alone and never imports an adapter package, so it is safe in the CPU distribution.
Native-side code that runs inside a vendor process cannot import ``protrelay`` and reads the
sibling ``lock.json`` itself.

Revision ids match ``[A-Za-z0-9._+-]+`` and are never a full-length hex digest. Registered
entries are append-only: a new revision is added next to the old ones.
"""

from __future__ import annotations

import copy
import json
import math
import posixpath
import re
from dataclasses import dataclass
from functools import cache
from importlib.resources import files
from pathlib import Path
from typing import Any

from .tools import TOOLS

SCHEMA_VERSION = 2
NO_REVISIONS = frozenset({"colabfold"})
TOOL_KEYS = frozenset(
    {"schema_version", "binding_kinds", "binding_entry", "entrypoint", "revisions"}
)
REVISION_KEYS = frozenset(
    {
        "id",
        "adapter_api",
        "code_license",
        "source",
        "python",
        "models",
        "artifacts",
        "guarded_files",
        "environments",
        "bundled_source_weights",
        "asset_policy",
        "transitive_sources",
        "metadata_overrides",
        "source_snapshot_exceptions",
    }
)
# Revision properties that carry upstream facts for readers and reviewers. No code decides
# anything from them; ``Revision`` exposes them read-only.
DOCUMENTATION_KEYS = frozenset(
    {
        "bundled_source_weights",
        "asset_policy",
        "transitive_sources",
        "metadata_overrides",
        "source_snapshot_exceptions",
    }
)
_ID = re.compile(r"[A-Za-z0-9._+-]+")
_FULL_HEX = re.compile(r"(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})")
_SHA = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_REVISION_TYPES = {
    "code_license": str,
    "python": str,
    "bundled_source_weights": list,
    "asset_policy": dict,
    "transitive_sources": list,
    "metadata_overrides": dict,
    "source_snapshot_exceptions": dict,
}


class UnregisteredRevision(ValueError):
    """A source revision (or revision id) is not registered for the tool."""


def _pairs(items: list[tuple[str, Any]]) -> dict:
    result: dict = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


def _constant(name: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {name}")


def _float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"Non-finite JSON number {text}")
    return value


def _relative(path: Any, what: str) -> str:
    """Require a normalized relative POSIX path that stays below its base."""
    if not isinstance(path, str) or not path:
        raise ValueError(f"{what} must be a non-empty string")
    if "\\" in path or "\x00" in path:
        raise ValueError(f"{what} {path!r} must use '/' separators")
    if path.startswith("/") or ".." in path.split("/"):
        raise ValueError(f"{what} {path!r} must be relative and stay below its base")
    if posixpath.normpath(path) != path:
        raise ValueError(f"{what} {path!r} must be normalized")
    return path


def _unique_ids(items: Any, what: str) -> None:
    if not isinstance(items, list):
        raise ValueError(f"{what} must be a list")  # noqa: TRY004 - every bad lock is a ValueError
    seen: set[str] = set()
    for item in items:
        identifier = item.get("id") if isinstance(item, dict) else None
        if not isinstance(identifier, str) or not identifier:
            raise ValueError(f"Every entry of {what} needs a string id")
        if identifier in seen:
            raise ValueError(f"Duplicate id {identifier!r} in {what}")
        seen.add(identifier)


def _validate_revision(entry: Any, index: int) -> None:
    if not isinstance(entry, dict):
        raise ValueError(f"revisions[{index}] must be an object")  # noqa: TRY004 - see _unique_ids
    unknown = sorted(set(entry) - REVISION_KEYS)
    if unknown:
        raise ValueError(f"revisions[{index}] has unsupported keys {unknown}")
    identifier = entry.get("id")
    where = f"revisions[{index}]"
    if (
        not isinstance(identifier, str)
        or _ID.fullmatch(identifier) is None
        or _FULL_HEX.fullmatch(identifier)
    ):
        raise ValueError(
            f"{where} id {identifier!r} must match [A-Za-z0-9._+-]+ and not be a hex digest"
        )
    api = entry.get("adapter_api")
    if type(api) is not int or api < 1:
        raise ValueError(f"{where} adapter_api must be an integer >= 1")
    source = entry.get("source")
    if not isinstance(source, dict) or not (
        isinstance(source.get("sha"), str) and _SHA.fullmatch(source["sha"])
    ):
        raise ValueError(f"{where} source.sha must be 40 lowercase hex digits")
    for key, kind in _REVISION_TYPES.items():
        if key in entry and not isinstance(entry[key], kind):
            raise ValueError(f"{where} {key} must be a {kind.__name__}")
    if "models" in entry:
        _unique_ids(entry["models"], f"{where} models")
    if "artifacts" in entry:
        _unique_ids(entry["artifacts"], f"{where} artifacts")
        for artifact in entry["artifacts"]:
            digest = artifact.get("sha256")
            if digest is not None and not (isinstance(digest, str) and _SHA256.fullmatch(digest)):
                raise ValueError(
                    f"{where} artifact {artifact['id']!r} sha256 must be 64 hex digits"
                )
    if "guarded_files" in entry:
        guarded = entry["guarded_files"]
        if not isinstance(guarded, dict) or set(guarded) != {"root", "files"}:
            raise ValueError(f"{where} guarded_files must have exactly root and files")
        _relative(guarded["root"], f"{where} guarded_files.root")
        listed = guarded["files"]
        if not isinstance(listed, dict) or not listed:
            raise ValueError(f"{where} guarded_files.files must be a non-empty object")
        for name, digest in listed.items():
            if _relative(name, f"{where} guarded file") == ".":
                raise ValueError(f"{where} guarded file {name!r} must name a file")
            if not (isinstance(digest, str) and _SHA256.fullmatch(digest)):
                raise ValueError(f"{where} guarded file {name!r} sha256 must be 64 hex digits")
    if "environments" in entry:
        environments = entry["environments"]
        if not isinstance(environments, dict):
            raise ValueError(f"{where} environments must be an object")
        for name, path in environments.items():
            if not isinstance(name, str) or _ID.fullmatch(name) is None:
                raise ValueError(f"{where} environment name {name!r} is not a valid label")
            _relative(path, f"{where} environment {name!r}")


def _validate(document: Any) -> None:
    if not isinstance(document, dict):
        raise ValueError("A lock must be a JSON object")  # noqa: TRY004 - see _unique_ids
    if (
        type(document.get("schema_version")) is not int
        or document["schema_version"] != SCHEMA_VERSION
    ):
        raise ValueError(f"A lock must declare schema_version {SCHEMA_VERSION}")
    unknown = sorted(set(document) - TOOL_KEYS)
    if unknown:
        legacy = sorted(set(unknown) & REVISION_KEYS)
        hint = f" (half-migrated: {legacy} belong inside a revision)" if legacy else ""
        raise ValueError(f"Lock has unsupported tool-level keys {unknown}{hint}")
    if "binding_kinds" in document and not (
        isinstance(document["binding_kinds"], list)
        and all(isinstance(kind, str) and kind for kind in document["binding_kinds"])
    ):
        raise ValueError("binding_kinds must be a list of strings")
    for key in ("binding_entry", "entrypoint"):
        if key in document and not (isinstance(document[key], str) and document[key]):
            raise ValueError(f"{key} must be a non-empty string")
    revisions = document.get("revisions")
    if not isinstance(revisions, list) or not revisions:
        raise ValueError("A lock needs a non-empty revisions list")
    for index, entry in enumerate(revisions):
        _validate_revision(entry, index)
    for label, values in (
        ("id", [entry["id"] for entry in revisions]),
        ("source.sha", [entry["source"]["sha"] for entry in revisions]),
    ):
        duplicate = sorted({value for value in values if values.count(value) > 1})
        if duplicate:
            raise ValueError(f"Duplicate revision {label} {duplicate}")


@dataclass(frozen=True, eq=False)
class Revision:
    """One registered source revision.

    The registry is cached per process, so ``source``, ``models``, ``artifact()``,
    ``guarded`` and ``environments`` return copies. ``raw`` is the parsed entry itself:
    read it, never modify it.
    """

    tool: str
    id: str
    adapter_api: int
    code_license: str | None
    raw: dict

    @property
    def sha(self) -> str:
        return self.raw["source"]["sha"]

    @property
    def source(self) -> dict:
        return copy.deepcopy(self.raw["source"])

    @property
    def models(self) -> tuple[dict, ...]:
        return tuple(copy.deepcopy(model) for model in self.raw.get("models", ()))

    @property
    def model_ids(self) -> tuple[str, ...]:
        return tuple(model["id"] for model in self.raw.get("models", ()))

    @property
    def source_url(self) -> str | None:
        return self.raw["source"].get("url")

    @property
    def source_branch(self) -> str | None:
        return self.raw["source"].get("branch")

    @property
    def provenance_url(self) -> str | None:
        return self.raw["source"].get("provenance_url")

    @property
    def python(self) -> str | None:
        """The interpreter version the revision targets."""
        return self.raw.get("python")

    @property
    def artifacts(self) -> tuple[dict, ...]:
        return tuple(copy.deepcopy(artifact) for artifact in self.raw.get("artifacts", ()))

    @property
    def artifact_ids(self) -> tuple[str, ...]:
        return tuple(artifact["id"] for artifact in self.raw.get("artifacts", ()))

    @property
    def bundled_source_weights(self) -> tuple[dict, ...]:
        """Weight files the source tree itself carries (documentation only)."""
        return copy.deepcopy(tuple(self.raw.get("bundled_source_weights", ())))

    @property
    def transitive_sources(self) -> tuple[Any, ...]:
        """Further vendor sources the revision depends on (documentation only)."""
        return copy.deepcopy(tuple(self.raw.get("transitive_sources", ())))

    @property
    def asset_policy(self) -> dict:
        """Upstream statements about assets and their binding (documentation only)."""
        return copy.deepcopy(self.raw.get("asset_policy", {}))

    @property
    def metadata_overrides(self) -> dict:
        return copy.deepcopy(self.raw.get("metadata_overrides", {}))

    @property
    def source_snapshot_exceptions(self) -> dict:
        return copy.deepcopy(self.raw.get("source_snapshot_exceptions", {}))

    @property
    def documentation(self) -> dict[str, Any]:
        """The documentation-only properties this revision states, by key."""
        return {k: copy.deepcopy(self.raw[k]) for k in sorted(DOCUMENTATION_KEYS & self.raw.keys())}

    @property
    def environments(self) -> dict[str, str]:
        return dict(self.raw.get("environments", {}))

    @property
    def guarded(self) -> tuple[str, dict[str, str]] | None:
        """The vendor-relative guard root and its {relative path: sha256} table, if any."""
        guarded = self.raw.get("guarded_files")
        return None if guarded is None else (guarded["root"], dict(guarded["files"]))

    def artifact(self, id: str) -> dict:
        """Return a copy of the declared artifact, or fail with the list of artifact ids."""
        for artifact in self.raw.get("artifacts", ()):
            if artifact["id"] == id:
                return copy.deepcopy(artifact)
        known = [artifact["id"] for artifact in self.raw.get("artifacts", ())]
        raise ValueError(
            f"{self.tool} revision {self.id} has no artifact {id!r}; artifacts: {known}"
        )

    def require_api(self, served: frozenset[int] | set[int]) -> Revision:
        """Return self when the adapter serves this revision's adapter_api level, else refuse."""
        if self.adapter_api not in served:
            raise ValueError(
                f"{self.tool} revision {self.id} ({self.sha}) needs adapter_api "
                f"{self.adapter_api}; this adapter serves {sorted(served)}"
            )
        return self


@dataclass(frozen=True, eq=False)
class Lock:
    """The validated schema 2 lock of one tool."""

    tool: str
    binding: dict
    revisions: tuple[Revision, ...]
    raw: dict

    @property
    def binding_kinds(self) -> tuple[str, ...]:
        """The binding kinds the tool states for its adapter (empty when it states none)."""
        return tuple(self.binding.get("binding_kinds", ()))

    @property
    def entry(self) -> str | None:
        """The interpreter entry name a binding uses, whichever key the lock spells it with.

        Locks name the concept ``entrypoint`` or ``binding_entry``; a lock that states both
        must state one value.
        """
        values = {self.binding[k] for k in ("entrypoint", "binding_entry") if k in self.binding}
        if len(values) > 1:
            raise ValueError(
                f"{self.tool} lock states two different binding entries {sorted(values)}"
            )
        return next(iter(values), None)

    def _registered(self) -> str:
        return ", ".join(f"{revision.id}={revision.sha}" for revision in self.revisions)

    def select(self, sha: str) -> Revision:
        """Return the revision whose source.sha is exactly this 40-hex string."""
        for revision in self.revisions:
            if isinstance(sha, str) and revision.sha == sha:
                return revision
        raise UnregisteredRevision(
            f"{self.tool} source revision {sha!r} is not registered; "
            f"registered: {self._registered()}"
        )

    def by_id(self, id: str) -> Revision:
        for revision in self.revisions:
            if revision.id == id:
                return revision
        raise UnregisteredRevision(
            f"{self.tool} revision id {id!r} is not registered; registered: {self._registered()}"
        )

    def sole(self) -> Revision:
        """Return the only revision; refuse to guess when several are registered."""
        if len(self.revisions) != 1:
            raise ValueError(
                f"{self.tool} has {len(self.revisions)} registered revisions; "
                f"declare runtime.source_sha; registered: {self._registered()}"
            )
        return self.revisions[0]

    def resolve(self, sha: str | None = None) -> Revision:
        """Select by an explicit source sha, else take the only registered revision."""
        return self.sole() if sha is None else self.select(sha)


def parse_lock(text: str, tool: str) -> Lock:
    """Validate schema 2 lock text and return it. Never returns a partially valid lock."""
    try:
        document = json.loads(
            text, object_pairs_hook=_pairs, parse_constant=_constant, parse_float=_float
        )
    except RecursionError as error:
        raise ValueError("lock nesting is too deep") from error
    _validate(document)
    revisions = tuple(
        Revision(
            tool=tool,
            id=entry["id"],
            adapter_api=entry["adapter_api"],
            code_license=entry.get("code_license"),
            raw=entry,
        )
        for entry in document["revisions"]
    )
    binding = {
        key: value for key, value in document.items() if key not in {"schema_version", "revisions"}
    }
    return Lock(tool=tool, binding=binding, revisions=revisions, raw=document)


def load_lock(path: Path | str, tool: str | None = None) -> Lock:
    """Read and validate one lock file (for tests and tools outside the TOOLS table)."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise ValueError(f"Cannot read lock {path}: {error}") from error
    try:
        return parse_lock(text, tool or path.parent.name)
    except ValueError as error:
        raise ValueError(f"Invalid lock {path}: {error}") from error


def lock_path(tool: str) -> Path:
    """Locate a tool's lock.json from its dotted module path without importing the adapter."""
    if tool not in TOOLS:
        raise ValueError(f"Unknown tool {tool!r}")
    _, *parts = TOOLS[tool].split(".")
    return Path(str(files("protrelay").joinpath(*parts, "lock.json")))


@cache
def _lock(tool: str) -> Lock:
    return load_lock(lock_path(tool), tool)


def lock(tool: str) -> Lock | None:
    """Return the validated lock of a TOOLS label; None only for tools without a vendor source."""
    if tool in NO_REVISIONS:
        return None
    return _lock(tool)

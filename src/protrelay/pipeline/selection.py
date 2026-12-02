"""Select one verified artifact of a result by its declared role, kind or mode.

An adapter declares each artifact role it emits (``protrelay.tools.declaration``). A selection
names the artifact in the terms of that declaration: an exact ``role``, a content ``kind``
(``structure``, ``confidence``, ...), a ``mode`` (``raw_native``, ``placeholder``,
``folded``, ...) and dimension values such as ``draw=1``. Selection has exact-one semantics:
no match, several matches, or a role that two artifacts list all raise ``ValueError``, and
the chosen file is digest verified. Roles that no declaration lists stay selectable by their
exact name, so external roles work unchanged.

A physical file may carry several roles (BoltzGen emits ``native_structure`` and ``backbone``
on one path and digest when no residue needs a placeholder). The roles stay separate
artifacts: each is selected under its own role, kind and mode.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from protrelay.contracts import Artifact, ToolResult
from protrelay.contracts.roles import DIRECTIONS, OutputRole

from .lineage import stage_inputs

#: The role every design adapter declares for the coordinates handed to sequence design.
BACKBONE_ROLE = "backbone"


def _declaration(tool: str | None):
    from protrelay import tools

    if tool is None or tool not in tools.TOOLS:
        return None
    return tools.declaration(tool)


@dataclass(frozen=True)
class Selected:
    """One selected artifact with what its adapter declares about it.

    ``output`` is the declared output (``None`` for a role no declaration lists),
    ``dimensions`` the values the role name carries (``{"draw": "1"}``), ``mode`` and
    ``kind`` the declared ones, and ``path`` the verified local file. ``placeholder_flag``
    is the result's ``sequence_is_placeholder`` metadata when the selection came from a
    ``ToolResult`` that has it, and ``native_sha256`` the digest of the one raw native
    structure of that result (``None`` when it has none or several).
    """

    artifact: Artifact
    output: OutputRole | None = None
    dimensions: dict[str, str] = field(default_factory=dict)
    path: Path | None = None
    placeholder_flag: bool | None = None
    native_sha256: str | None = None

    @property
    def role(self) -> str:
        return self.artifact.role

    @property
    def kind(self) -> str | None:
        return None if self.output is None else self.output.kind

    @property
    def mode(self) -> str | None:
        return None if self.output is None else self.output.mode

    @property
    def is_placeholder(self) -> bool:
        """True when the file is a sequence-ready placeholder rather than native coordinates.

        A role of mode ``placeholder`` holds a placeholder unless two things agree: the result
        says that no residue was replaced (``sequence_is_placeholder`` is false) and the file
        has the digest of the result's raw native structure, so it is that file under a second
        role. The flag alone, which a metadata edit can change, never makes a file native.
        """
        if self.mode != "placeholder":
            return False
        return not (self.placeholder_flag is False and self.native_sha256 == self.artifact.sha256)


def _native_digest(declaration, artifacts: Iterable[Artifact]) -> str | None:
    """The digest of the one artifact that the declaration lists as a raw native structure."""
    if declaration is None:
        return None
    digests = set()
    for artifact in artifacts:
        try:
            output, _ = declaration.output(artifact.role)
        except KeyError:
            continue
        if (output.kind, output.mode) == ("structure", "raw_native"):
            digests.add(artifact.sha256)
    return digests.pop() if len(digests) == 1 else None


def _describe(role, kind, mode, dimensions, alias_format):
    parts = [f"role {role!r}"] if role is not None else []
    if alias_format is not None:
        parts.append(f"alias format {alias_format!r}")
    parts += [f"kind {kind}"] if kind is not None else []
    parts += [f"mode {mode}"] if mode is not None else []
    parts += [f"{k}={v}" for k, v in sorted(dimensions.items())]
    return ", ".join(parts) or "any"


def select_artifacts(
    source: ToolResult | Iterable[Artifact],
    *,
    tool: str | None = None,
    role: str | None = None,
    kind: str | None = None,
    mode: str | None = None,
    alias_format: str | None = None,
    alias_direction: str = "to_emitted",
    **dimensions: object,
) -> list[Selected]:
    """Every artifact of ``source`` that matches, in order, without digest verification.

    ``tool`` is an execution label (it defaults to the tool of a ``ToolResult``); ``kind``,
    ``mode`` and dimensions need the tool's declaration. ``role`` is the exact artifact
    role. With ``alias_format`` it is a historical name read from a document of that format
    (and direction); it designates the declared output that lists the alias and matches every
    artifact of that output.
    """
    if alias_direction not in DIRECTIONS:
        raise ValueError(f"Unknown alias direction {alias_direction!r}")
    if isinstance(source, ToolResult):
        artifacts = source.artifacts
        tool = tool or source.tool
        flag = source.metadata.get("sequence_is_placeholder")
        flag = flag if isinstance(flag, bool) else None
    else:
        artifacts, flag = tuple(source), None
    declaration = _declaration(tool)
    native = _native_digest(declaration, artifacts)
    wanted = {k: str(v) for k, v in dimensions.items()}
    if (kind or mode or wanted or alias_format) and declaration is None:
        raise ValueError(f"Selecting by declared purpose needs a known tool, not {tool!r}")
    if alias_format is not None and role is None:
        raise ValueError("An alias selection names the historical role")
    designated = None
    if alias_format is not None:
        try:
            designated = declaration.resolve_alias(
                role, format=alias_format, direction=alias_direction
            )
        except KeyError:
            raise ValueError(
                f"{role!r} is not an alias of any {declaration.adapter} role "
                f"in {alias_format!r} ({alias_direction})"
            ) from None
    found = []
    for artifact in artifacts:
        output, values = None, {}
        if declaration is not None:
            try:
                output, values = declaration.output(artifact.role)
            except KeyError:
                pass
        if designated is not None:
            if output is not designated:
                continue
        elif role is not None and artifact.role != role:
            continue
        if (kind is not None and (output is None or output.kind != kind)) or (
            mode is not None and (output is None or output.mode != mode)
        ):
            continue
        if any(values.get(k) != v for k, v in wanted.items()):
            continue
        found.append(Selected(artifact, output, values, None, flag, native))
    return found


def select_artifact(
    source: ToolResult | Iterable[Artifact],
    *,
    tool: str | None = None,
    role: str | None = None,
    kind: str | None = None,
    mode: str | None = None,
    alias_format: str | None = None,
    alias_direction: str = "to_emitted",
    verify: bool = True,
    **dimensions: object,
) -> Selected:
    """Exactly one verified artifact of ``source`` selected by role, kind, mode or dimension.

    See ``select_artifacts`` for the selectors. A missing match, several matches and a role
    that two artifacts of ``source`` list raise ``ValueError``. The selected file is
    verified with ``stage_inputs`` unless ``verify`` is false; ``Selected.path`` is then
    ``None``.
    """
    if not isinstance(source, ToolResult):
        source = tuple(source)
    matches = select_artifacts(
        source,
        tool=tool,
        role=role,
        kind=kind,
        mode=mode,
        alias_format=alias_format,
        alias_direction=alias_direction,
        **dimensions,
    )
    if len(matches) != 1:
        what = _describe(role, kind, mode, dimensions, alias_format)
        raise ValueError(f"Expected one artifact selected by {what}, found {len(matches)}")
    (chosen,) = matches
    if not verify:
        return chosen
    artifacts = source.artifacts if isinstance(source, ToolResult) else source
    path = stage_inputs(artifacts, [chosen.artifact.role])[chosen.artifact.role]
    return Selected(
        chosen.artifact,
        chosen.output,
        chosen.dimensions,
        path,
        chosen.placeholder_flag,
        chosen.native_sha256,
    )


def declared_roles(tool: str, *, kind: str | None = None, mode: str | None = None) -> list[str]:
    """Role names and templates the tool declares for a content kind and mode.

    The entries are valid ``roles`` of a return checkpoint: a template such as
    ``draw_{draw}_structure`` names that output of every draw.
    """
    declaration = _declaration(tool)
    if declaration is None:
        raise ValueError(f"Unknown tool {tool!r}")
    return [o.role for o in declaration.select(kind=kind, mode=mode)]

"""Native structure prediction adapters."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING

from protrelay.contracts import Molecule, ToolResult, identity
from protrelay.tools import adapter

from . import _request

if TYPE_CHECKING:
    from ._confidence import ConfidenceReading, NativeConfidence, describe_confidence

__all__ = ["ConfidenceReading", "NativeConfidence", "describe_confidence", "read_confidence"]

_CONFIDENCE_NAMES = frozenset({"ConfidenceReading", "NativeConfidence", "describe_confidence"})


def __getattr__(name):
    # The confidence types need numpy and gemmi; importing an adapter or a declaration
    # must not load them.
    if name in _CONFIDENCE_NAMES:
        from . import _confidence

        return getattr(_confidence, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted({*globals(), *_CONFIDENCE_NAMES})


def _declared_instances(instances: Molecule | Mapping[str, str]) -> dict[str, str]:
    if isinstance(instances, Molecule):
        return {c.instance_id: c.role for c in instances.components}
    if not isinstance(instances, Mapping) or not instances:
        raise ValueError("Supply the molecular instance map as a Molecule or {instance_id: role}")
    if not all(isinstance(k, str) and isinstance(v, str) and k and v for k, v in instances.items()):
        raise ValueError("Instance map keys and roles must be nonempty strings")
    return dict(instances)


def read_confidence(
    result: ToolResult,
    ordinal: int,
    *,
    instances: Molecule | Mapping[str, str],
    variant: str | None = None,
    model: str | None = None,
    revision: str | None = None,
) -> ConfidenceReading:
    """Read and describe the native confidence of one collected fold draw.

    `ordinal` is the draw ordinal of `result.metadata["draws"]`, which keys the
    artifact roles; Boltz's native confidence rank is reported, never used to
    select files. `instances` is the trusted molecular instance map and must agree
    with the molecule the result was prepared for. `variant`, when given, must be
    the adapter label of the result (for example "esmfold2-full"). `model` and
    `revision` are recorded as supplied; the result itself does not carry them.

    Validation order: result and draw state, SHA-256 of every file of the draw, then
    the native decoder with its token, chain and axis maps, then role labels against
    the instance map. Any failure raises ValueError and nothing is partially read.
    Tokens are labeled with the role of their instance when roles are unique and
    with the instance ID when a role repeats (`addressing`).
    """
    from ._confidence import describe_confidence

    adapter_module = adapter(result.tool)
    if variant is not None and variant != result.tool:
        raise ValueError(
            f"Adapter variant {variant!r} differs from the result tool {result.tool!r}"
        )
    if not hasattr(adapter_module, "read_draw"):
        raise ValueError(f"{result.tool} does not produce draw confidence")
    declared = _declared_instances(instances)
    molecule = Molecule.from_dict(result.metadata.get("molecule") or {"components": []})
    if declared != {c.instance_id: c.role for c in molecule.components}:
        raise ValueError("Instance map differs from the molecule of the result")
    row, files, digests = _request.draw_group(result, ordinal)
    missing = [role for role in adapter_module.CONFIDENCE_ROLES if role not in files]
    if missing:
        raise ValueError(f"Draw {ordinal} lacks native files for {missing}")
    keys = _request.reader_roles(molecule)
    native = adapter_module.read_draw(files, keys, result.metadata["molecule"]["components"])
    _request.validate_instances(native.tokens, molecule)
    if row.get("schema", native.schema) != native.schema or row.get(
        "has_pae", native.pae is not None
    ) != (native.pae is not None):
        raise ValueError(f"Draw {ordinal} record differs from its native files")
    key_of = {instance: key for key, instance in keys.items()}
    native = replace(native, tokens=[{**t, "role": key_of[t["chain"]]} for t in native.tokens])
    reading = describe_confidence(
        native,
        producer=result.tool.partition("-")[0],
        variant=result.tool,
        model=model,
        revision=revision,
    )
    unique = len(set(declared.values())) == len(declared)
    return replace(
        reading,
        draw=ordinal,
        native_rank=row.get("native_rank"),
        result_state=result.state,
        group_digest=identity(digests),
        addressing="role" if unique else "instance",
        instances=declared,
    )

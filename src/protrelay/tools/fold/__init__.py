"""Native structure prediction adapters."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING

from protrelay.contracts import Molecule, ToolResult, identity
from protrelay.tools import adapter, declaration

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


def _text(value) -> str | None:
    return value if isinstance(value, str) and value else None


def _declaration(kind: str, value) -> str | None:
    """A model or revision that the caller declares: text with a visible character, or nothing."""
    if value is not None and (_text(value) is None or not value.strip()):
        raise ValueError(f"The declared {kind} must be a nonempty string, not {value!r}")
    return value


def _recorded(result: ToolResult) -> tuple[str | None, str | None]:
    """The model name and the checkout revision that the worker recorded for the run."""
    execution = result.metadata.get("execution")
    execution = execution if isinstance(execution, Mapping) else {}
    source = execution.get("source")
    source = source if isinstance(source, Mapping) else {}
    return _text(source.get("model_name")), _text(execution.get("source_revision"))


def _same_model(tool: str, left: str, right: str) -> bool:
    """Equal, or spellings that the declaration of the adapter groups as one model."""
    return left == right or any(
        left in group and right in group
        for model in declaration(tool).model
        if model.kind == "name"
        for group in model.equivalents
    )


def _fixed_models(tool: str) -> list[set[str]]:
    """The spellings of each model name that the adapter of `tool` fixes.

    A name the caller selects (a specification field, as for Protenix and OpenDDE) is not
    fixed, so the adapter declaration cannot say which name is right and nothing is listed.
    """
    fixed = []
    for model in declaration(tool).model:
        if model.kind == "name" and model.fixed is not None:
            name = model.fixed.format(label=tool)
            fixed.append(
                {name}.union(*(set(group) for group in model.equivalents if name in group))
            )
    return fixed


def _check_recorded_model(tool: str, recorded: str | None) -> None:
    """Refuse a recorded model name that the adapter of the result tool never runs."""
    if recorded is None:
        return
    for spellings in _fixed_models(tool):
        if recorded not in spellings:
            raise ValueError(
                f"The model {recorded!r} that the worker recorded for this result is not a model "
                f"of {tool} (it runs {sorted(spellings)})"
            )


_HEXADECIMAL = frozenset("0123456789abcdef")
_HASH_LENGTHS = (40, 64)  # a Git object name: SHA-1 or SHA-256


def _same_revision(declared: str, observed: str) -> bool:
    """Equal, or `declared` abbreviates the full hash `observed` (seven or more hex digits).

    Only the declared value may be the abbreviation: a declared value that is longer than the
    observed one, or that merely begins with it, is another revision.
    """
    declared, observed = declared.lower(), observed.lower()
    return declared == observed or (
        len(observed) in _HASH_LENGTHS
        and set(observed) <= _HEXADECIMAL
        and 7 <= len(declared) < len(observed)
        and set(declared) <= _HEXADECIMAL
        and observed.startswith(declared)
    )


def _resolved(kind, same, declared, recorded, basis) -> tuple[str | None, str]:
    """The value of a reading and where it comes from; a contradiction is an error.

    `basis` names the source of a recorded value: "observed" for what the worker checked,
    "binding" for what the binding declared and the worker copied.
    """
    if recorded is None:
        return declared, "unknown" if declared is None else "declared"
    if declared is not None and not same(declared, recorded):
        raise ValueError(
            f"The declared {kind} {declared!r} contradicts the {kind} {recorded!r} that the "
            "worker recorded for this result"
        )
    return recorded, basis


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
    the adapter label of the result (for example "esmfold2-full"). The model name and
    the source revision are read from the record of the worker. `execution.source.model_name`
    is the binding's declaration of its model, copied into the record, so its basis is
    "binding"; `execution.source_revision` is the checkout HEAD that the worker observed, so
    its basis is "observed". A recorded model name that the adapter of `result.tool` fixes
    to another model is an error. A `model` or `revision` the caller supplies is
    "declared" and must be a string with a visible character; it is used when the result
    carries no record, and a value that contradicts the record is an error (an adapter label
    and its registry name are one model, and a declared abbreviation of the recorded hash is
    the same revision). A branch or a tag cannot be compared with a recorded hash, and a
    declared value longer than the recorded hash is another revision: both are refused while
    a record exists.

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
    model, revision = _declaration("model", model), _declaration("revision", revision)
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
    recorded_model, recorded_revision = _recorded(result)
    _check_recorded_model(result.tool, recorded_model)
    model, model_basis = _resolved(
        "model", lambda a, b: _same_model(result.tool, a, b), model, recorded_model, "binding"
    )
    revision, revision_basis = _resolved(
        "revision", _same_revision, revision, recorded_revision, "observed"
    )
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
        model_basis=model_basis,
        revision_basis=revision_basis,
        draw=ordinal,
        native_rank=row.get("native_rank"),
        result_state=result.state,
        group_digest=identity(digests),
        addressing="role" if unique else "instance",
        instances=declared,
    )

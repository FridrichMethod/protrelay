"""The designed sequences of a collected LigandMPNN result.

`designed_sequences` reads the FASTA artifacts of the result: exactly the roles of the draw
plan, each once and digest verified, parsed in the chain order LigandMPNN wrote them and
checked against the conversion record of the backbone, the draw plan and the prepared residue
placement. The view is a tree of immutable objects keyed by group and native draw ID. It is
computed on read; nothing is stored into the result.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from protrelay.contracts import Artifact, ToolResult
from protrelay.contracts.sequences import DrawView, GroupView, SequenceView

from ._declaration import DECLARATION
from ._fasta import plan_entry, sequence_roles
from ._handoff import RECORD_ROLE, HandoffRecord, read_conversion
from ._positions import mask_from_metadata, mask_from_record


def _plan(result: ToolResult) -> list[dict[str, Any]]:
    groups = result.metadata.get("groups")
    if not isinstance(groups, list) or not groups:
        raise ValueError("The result carries no draw plan (metadata 'groups')")
    return [plan_entry(entry) for entry in groups]


def _same(name: str, given: Iterable[str] | None, recorded: Iterable[str]) -> tuple[str, ...]:
    """The record's `recorded` chains; a stated `given` must equal them.

    Each argument is read once, so an iterator or generator is compared and named as it was
    stated, not as the comparison left it.
    """
    have = tuple(recorded)
    if given is not None and (stated := tuple(given)) != have:
        raise ValueError(f"{name} {list(stated)} differs from the prepared layout {list(have)}")
    return have


def _record(result: ToolResult, record: HandoffRecord | None) -> HandoffRecord | None:
    if record is None:
        if not any(a.role == RECORD_ROLE for a in result.artifacts):
            if "structure_conversion" in result.metadata:
                raise ValueError(
                    "The result converted an mmCIF backbone but carries no structure_conversion "
                    "record artifact. Request the role 'structure_conversion' in the "
                    'return_checkpoint roles, next to declared_roles("ligandmpnn", '
                    'kind="sequence") and declared_roles("ligandmpnn", kind="document"), '
                    "or pass record="
                )
            return None
        record = read_conversion(result)
    summary = result.metadata.get("structure_conversion")
    if summary is not None and (
        not isinstance(summary, dict) or summary.get("record_sha256") != record.sha256
    ):
        raise ValueError("The conversion record differs from the one the result names")
    if result.metadata.get("backbone_sha256") != record.output["sha256"]:
        raise ValueError(
            "The conversion record describes another backbone than the PDB LigandMPNN read"
        )
    return record


def _fastas(result: ToolResult, plan: list[dict[str, Any]]) -> list[tuple[Artifact, Path]]:
    """The FASTA artifact of each draw group with its verified file, in plan order.

    The result must hold exactly the FASTA roles of the plan, each once.
    """
    expected = sequence_roles(plan)
    held = []
    for artifact in result.artifacts:
        try:
            output, _ = DECLARATION.output(artifact.role)
        except KeyError:
            continue
        if output.kind == "sequence":
            held.append(artifact)
    roles = sorted(artifact.role for artifact in held)
    if roles != sorted(expected):
        raise ValueError(
            f"The result holds FASTA roles {roles} but its draw plan has {len(plan)} "
            f"group{'s' if len(plan) != 1 else ''} ({expected})"
        )
    by_role = {artifact.role: artifact for artifact in held}
    return [(by_role[role], by_role[role].verify()) for role in expected]


def designed_sequences(
    result: ToolResult,
    *,
    chain_order: Iterable[str] | None = None,
    designed_chains: Iterable[str] | None = None,
    record: HandoffRecord | None = None,
    seed: int | None = None,
) -> SequenceView:
    """The verified, immutable view of the FASTA artifacts of a LigandMPNN `result`.

    The prepared backbone supplies chain order, designed chains and residue placement.
    For converted inputs the conversion record also identifies source chains. Explicit
    `chain_order`, `designed_chains` and `seed` must agree with the prepared values.
    FASTA artifacts are verified and read against the same rules used at collection.
    """
    if result.state != "complete":
        raise ValueError(f"The ligandmpnn result is {result.state}, not complete")
    plan = _plan(result)
    record = _record(result, record)
    if record is None:
        mask = mask_from_metadata(result.metadata)
        source_chains = tuple((c, c) for c in mask.order)
    else:
        mask = mask_from_record(record)
        source_chains = tuple((c, record.conversion.source_chain(c)) for c in mask.order)
    order = _same("chain_order", chain_order, mask.order)
    designed = _same("designed_chains", designed_chains, mask.designed)
    digest = result.metadata.get("backbone_sha256")
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("The result carries no valid backbone digest")
    recorded_seed = result.metadata.get("seed")
    if seed is not None and (type(seed) is not int or seed != recorded_seed):
        raise ValueError(f"seed {seed!r} differs from prepared seed {recorded_seed!r}")
    seed = recorded_seed
    selected = _fastas(result, plan)
    groups = mask.read([path for _, path in selected], plan, seed)
    views, index = [], 0
    for (artifact, _), entry, parsed in zip(selected, plan, groups, strict=True):
        if parsed.sha256 != artifact.sha256:
            raise ValueError(f"Content changed for {artifact.role}")
        draws = []
        for draw in parsed.draws:
            draws.append(
                DrawView(
                    parsed.group,
                    draw.draw_id,
                    index,
                    draw.seed,
                    entry["temperature"],
                    draw.chains,
                    draw.designed,
                    draw.fixed,
                    parsed.native,
                    draw.temperature,
                    mask.fixed,
                )
            )
            index += 1
        views.append(
            GroupView(
                parsed.group,
                artifact.role,
                artifact.sha256,
                entry["count"] * entry["batches"],
                seed + entry["seed_offset"],
                entry["temperature"],
                parsed.native,
                tuple(draws),
            )
        )
    return SequenceView(
        result.tool,
        result.member_id,
        order,
        designed,
        tuple(c for c in order if c not in designed),
        source_chains,
        seed,
        digest,
        None if record is None else record.sha256,
        tuple(views),
    )

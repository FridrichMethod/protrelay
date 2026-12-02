"""Read LigandMPNN FASTA outputs by chain, group and native draw ID.

A native FASTA file holds one record for the input structure (no `id=` field)
followed by one record per draw (`id=1` ... `id=N`). Each record lists the
protein chains separated by `:` in the order LigandMPNN sorts their PDB chain
IDs. The reader needs that chain order from the caller (for a converted input,
`StructureConversion.fasta_chain_order`) and the chains the caller asked to
design; every other chain is fixed and must repeat the native sequence.

The module is a pure library with no dependency outside the standard library.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class FastaError(ValueError):
    """The FASTA output is incomplete, duplicated, or inconsistent with the request."""


@dataclass(frozen=True)
class Draw:
    """One designed record: sequences by PDB chain, split into designed and fixed chains."""

    group: int
    draw_id: int
    seed: int | None
    chains: tuple[tuple[str, str], ...]  # all chains of the record, in record order
    designed: tuple[tuple[str, str], ...]
    fixed: tuple[tuple[str, str], ...]
    header: str

    @property
    def sequences(self) -> dict[str, str]:
        return dict(self.chains)


@dataclass(frozen=True)
class GroupSequences:
    """The native record and all draws of one draw-plan group."""

    group: int
    path: str
    native: tuple[tuple[str, str], ...]
    draws: tuple[Draw, ...]


_SEQUENCE = re.compile(r"[A-Z]+(?::[A-Z]+)*")
_FIELD = re.compile(r"(?:^|, )(id|seed)=(\d+)(?=,|$)")


def _records(text: str, path: Path) -> list[tuple[str, str]]:
    records: list[tuple[str, list[str]]] = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        if line.startswith(">"):
            records.append((line[1:], []))
        elif records:
            records[-1][1].append(line.strip())
        else:
            raise FastaError(f"{path}: line {number} precedes the first header")
    return [(header, "".join(parts)) for header, parts in records]


def _split(sequence: str, chain_order: Sequence[str], where: str) -> tuple[tuple[str, str], ...]:
    if not _SEQUENCE.fullmatch(sequence):
        raise FastaError(f"{where}: invalid sequence {sequence[:40]!r}")
    parts = sequence.split(":")
    if len(parts) != len(chain_order):
        raise FastaError(
            f"{where}: record has {len(parts)} chain(s) but {len(chain_order)} were expected "
            f"({', '.join(chain_order)})"
        )
    return tuple(zip(chain_order, parts, strict=True))


_LISTED = 10


def _listed(ids: list[int], total: int) -> str:
    shown = ", ".join(str(i) for i in ids)
    return f"[{shown}]" if total <= len(ids) else f"[{shown}] and {total - len(ids)} more"


def _check_ids(seen: set[int], first_id: int, count: int, path: Path) -> None:
    """Require the draw IDs `first_id` ... `first_id + count - 1`, each once.

    The comparison needs the records read, not the range: `count` comes from result metadata
    and may be absurd. The message names a bounded number of the ids that differ.
    """
    last = first_id + count - 1
    inside = sum(1 for i in seen if first_id <= i <= last)
    if inside == count == len(seen):
        return
    extra = sorted(i for i in seen if not first_id <= i <= last)
    missing = []
    candidate = first_id
    while candidate <= last and len(missing) < _LISTED:  # at most len(seen) + _LISTED steps
        if candidate not in seen:
            missing.append(candidate)
        candidate += 1
    raise FastaError(
        f"{path}: draw ids differ from {first_id}..{last}; "
        f"missing {_listed(missing, count - inside)}, "
        f"unexpected {_listed(extra[:_LISTED], len(extra))}"
    )


def read_fasta(
    path: Path | str,
    *,
    chain_order: Sequence[str],
    designed_chains: Sequence[str],
    group: int = 0,
    expected_draws: int | None = None,
    first_id: int = 1,
    seed: int | None = None,
    native_sequences: Mapping[str, str] | None = None,
) -> GroupSequences:
    """Parse one LigandMPNN FASTA file.

    `chain_order` is the chain ID order inside each record. `designed_chains` must be
    among them. `expected_draws` (batch size times batches) makes missing and surplus
    draws errors; draw IDs must then be exactly `first_id` ... `first_id + n - 1`
    (LigandMPNN counts from 1 unless run zero-indexed). `seed` is the native seed of the
    group and is compared to each header. `native_sequences` maps chain IDs to the
    sequences read from the input structure and is compared with the native record.
    """
    path = Path(path)
    order = tuple(chain_order)
    if len(set(order)) != len(order) or not order:
        raise FastaError("chain_order must list distinct chain IDs")
    designed = tuple(designed_chains)
    if not designed or not set(designed) <= set(order):
        raise FastaError(f"designed chains {list(designed)} are not among {list(order)}")
    try:
        records = _records(path.read_text(encoding="ascii"), path)
    except UnicodeDecodeError:
        raise FastaError(f"{path}: FASTA must be ASCII") from None
    if not records:
        raise FastaError(f"{path}: no FASTA records")
    native_header, native_text = records[0]
    if "id" in dict(_FIELD.findall(native_header)):
        raise FastaError(f"{path}: the first record is a draw; the native record is missing")
    native = _split(native_text, order, f"{path} native record")
    if native_sequences is not None:
        for chain, sequence in native:
            if native_sequences.get(chain) != sequence:
                raise FastaError(
                    f"{path}: native chain {chain} differs from the input structure sequence"
                )
    lengths = {chain: len(sequence) for chain, sequence in native}
    fixed_native = {chain: sequence for chain, sequence in native if chain not in designed}
    draws: list[Draw] = []
    seen: set[int] = set()
    for header, text in records[1:]:
        fields: dict[str, int] = {key: int(value) for key, value in _FIELD.findall(header)}
        where = f"{path} record {header[:60]!r}"
        if "id" not in fields:
            raise FastaError(f"{where}: draw record has no id")
        draw_id = fields["id"]
        if draw_id in seen:
            raise FastaError(f"{path}: duplicate draw id {draw_id}")
        seen.add(draw_id)
        if seed is not None and fields.get("seed") != seed:
            raise FastaError(f"{where}: seed {fields.get('seed')} differs from native seed {seed}")
        chains = _split(text, order, where)
        for chain, sequence in chains:
            if len(sequence) != lengths[chain]:
                raise FastaError(f"{where}: chain {chain} length differs from the native record")
            if chain in fixed_native and sequence != fixed_native[chain]:
                raise FastaError(f"{where}: fixed chain {chain} differs from the native record")
        draws.append(
            Draw(
                group=group,
                draw_id=draw_id,
                seed=fields.get("seed"),
                chains=chains,
                designed=tuple((c, s) for c, s in chains if c in designed),
                fixed=tuple((c, s) for c, s in chains if c not in designed),
                header=header,
            )
        )
    if expected_draws is not None:
        _check_ids(seen, first_id, expected_draws, path)
    if not draws:
        raise FastaError(f"{path}: no draw records")
    return GroupSequences(group, str(path), native, tuple(draws))


def read_groups(
    paths: Sequence[Path | str],
    groups: Sequence[Mapping[str, Any]],
    *,
    seed: int,
    chain_order: Sequence[str],
    designed_chains: Sequence[str],
    first_id: int = 1,
    native_sequences: Mapping[str, str] | None = None,
) -> tuple[GroupSequences, ...]:
    """Read every group of a draw plan, one FASTA per group, in plan order.

    `groups` and `seed` are the `draw_plan` entries and base seed of the invocation
    (`count`, `batches`, `seed_offset`). Group numbers are the positions in the plan.
    """
    if len(paths) != len(groups):
        raise FastaError(f"{len(paths)} FASTA file(s) for {len(groups)} draw group(s)")
    return tuple(
        read_fasta(
            path,
            chain_order=chain_order,
            designed_chains=designed_chains,
            group=index,
            expected_draws=plan["count"] * plan.get("batches", 1),
            first_id=first_id,
            seed=seed + plan["seed_offset"],
            native_sequences=native_sequences,
        )
        for index, (path, plan) in enumerate(zip(paths, groups, strict=True))
    )

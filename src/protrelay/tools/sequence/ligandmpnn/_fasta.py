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

import hashlib
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Any


class FastaError(ValueError):
    """The FASTA output is incomplete, duplicated, or inconsistent with the request."""


#: Native seeds stay below this bound: `run.py` reads seed 0 as "pick a random seed", numpy
#: refuses a negative seed, and the resident driver refuses a seed of 2**31 or more.
SEED_LIMIT = 2**31


def native_seed(base: object, offset: object) -> int:
    """The seed the native tool receives for a draw group: the base seed plus the group offset.

    The one rule of `prepare`, `collect` and the sequence view. The base seed and the offset
    are integers (not booleans); the base seed lies in 1..2**31-1, and so must the sum. The
    offset itself may be negative, so base seed 51 with offset -1 draws with seed 50. Raises
    `ValueError` for anything else.
    """
    for name, value in (("seed", base), ("seed_offset", offset)):
        if type(value) is not int:
            raise ValueError(f"The LigandMPNN {name} must be an integer, not {value!r}")
    if not 0 < base < SEED_LIMIT:
        raise ValueError(f"LigandMPNN requires an explicit positive 31-bit seed, not {base}")
    effective = base + offset
    if not 0 < effective < SEED_LIMIT:
        raise ValueError(
            f"The native seed of a draw group, {base} + {offset} = {effective}, must lie in "
            f"1..{SEED_LIMIT - 1}"
        )
    return effective


def plan_entry(entry: object) -> dict[str, Any]:
    """One checked draw-plan group: `count`, `batches`, `seed_offset` and `temperature`.

    `count` and `batches` (default 1) are integers of at least 1, `seed_offset` an integer of
    either sign (`native_seed` checks it against the base seed) and `temperature` a finite
    positive number. Raises `ValueError` naming the draw plan entry otherwise.
    """
    if not isinstance(entry, Mapping) or not {"count", "seed_offset", "temperature"} <= set(entry):
        raise ValueError("A draw plan entry lacks count, seed_offset or temperature")
    count, batches = entry["count"], entry.get("batches", 1)
    offset, temperature = entry["seed_offset"], entry["temperature"]
    if (
        any(type(v) is not int or v < 1 for v in (count, batches))
        or type(offset) is not int
        or isinstance(temperature, bool)
        or not isinstance(temperature, Real)
        or not math.isfinite(temperature)
        or temperature <= 0
    ):
        raise ValueError(f"Invalid draw plan entry {entry!r}")
    return {"count": count, "batches": batches, "seed_offset": offset, "temperature": temperature}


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
    temperature: float | None = None  # the `T=` of the header, None when it has none

    @property
    def sequences(self) -> dict[str, str]:
        return dict(self.chains)


@dataclass(frozen=True)
class GroupSequences:
    """The native record and all draws of one draw-plan group."""

    group: int
    path: str
    sha256: str
    native: tuple[tuple[str, str], ...]
    draws: tuple[Draw, ...]
    temperature: float | None = None  # the `T=` of the native record's header


_SEQUENCE = re.compile(r"[A-Z]+(?::[A-Z]+)*")
_FIELD = re.compile(r"(?:^|, )(id|seed)=(\d+)(?=,|$)")
_TEMPERATURE = re.compile(r"(?:^|, )T=([^,]*)(?=,|$)")


def header_fields(header: str) -> dict[str, int]:
    """The `id` and `seed` of a native header; a field that repeats keeps its last value."""
    return {key: int(value) for key, value in _FIELD.findall(header)}


def header_temperature(header: str) -> float | None:
    """The `T=` a native header states, or None when it has none.

    Raises `FastaError` for a value that is not a finite positive number.
    """
    values = _TEMPERATURE.findall(header)
    if not values:
        return None
    try:
        value = float(values[-1])
    except ValueError:
        value = math.nan
    if not math.isfinite(value) or value <= 0:
        raise FastaError(f"header temperature {values[-1]!r} is not a finite positive number")
    return value


def check_temperature(header: str, declared: object, where: str) -> float | None:
    """The observed temperature of `header`, which must equal the `declared` one if it has any."""
    observed = header_temperature(header)
    if observed is not None and declared is not None and observed != declared:
        raise FastaError(
            f"{where}: header temperature {observed} differs from the declared {declared}"
        )
    return observed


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
    chain_order: Iterable[str],
    designed_chains: Iterable[str],
    group: int = 0,
    expected_draws: int | None = None,
    first_id: int = 1,
    seed: int | None = None,
    temperature: float | None = None,
    native_sequences: Mapping[str, str] | None = None,
) -> GroupSequences:
    """Parse one LigandMPNN FASTA file.

    `chain_order` is the chain ID order inside each record. `designed_chains` must be
    among them. `expected_draws` (batch size times batches) makes missing and surplus
    draws errors; draw IDs must then be exactly `first_id` ... `first_id + n - 1`
    (LigandMPNN counts from 1 unless run zero-indexed). `seed` is the native seed of the
    group and is compared to each header. `temperature` is the declared sampling temperature
    of the group; a header that states another one raises (a header without `T=` states none
    and each record reports what its header says). `native_sequences` maps chain IDs to the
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
        payload = path.read_bytes()
        records = _records(payload.decode("ascii"), path)
    except UnicodeDecodeError:
        raise FastaError(f"{path}: FASTA must be ASCII") from None
    if not records:
        raise FastaError(f"{path}: no FASTA records")
    native_header, native_text = records[0]
    native_fields = header_fields(native_header)
    if "id" in native_fields:
        raise FastaError(f"{path}: the first record is a draw; the native record is missing")
    if seed is not None and "seed" in native_fields and native_fields["seed"] != seed:
        raise FastaError(
            f"{path}: native record seed {native_fields['seed']} differs from native seed {seed}"
        )
    native = _split(native_text, order, f"{path} native record")
    native_temperature = check_temperature(native_header, temperature, f"{path} native record")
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
        fields = header_fields(header)
        where = f"{path} record {header[:60]!r}"
        if "id" not in fields:
            raise FastaError(f"{where}: draw record has no id")
        draw_id = fields["id"]
        if draw_id in seen:
            raise FastaError(f"{path}: duplicate draw id {draw_id}")
        seen.add(draw_id)
        if seed is not None and fields.get("seed") != seed:
            raise FastaError(f"{where}: seed {fields.get('seed')} differs from native seed {seed}")
        observed = check_temperature(header, temperature, where)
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
                temperature=observed,
            )
        )
    if expected_draws is not None:
        _check_ids(seen, first_id, expected_draws, path)
    if not draws:
        raise FastaError(f"{path}: no draw records")
    return GroupSequences(
        group,
        str(path),
        hashlib.sha256(payload).hexdigest(),
        native,
        tuple(draws),
        native_temperature,
    )


def sequence_roles(groups: Sequence) -> list[str]:
    """The FASTA roles in draw-plan order, independent of serialized mapping key order."""
    return ["sequences"] if len(groups) == 1 else [f"sequences_{i}" for i in range(len(groups))]


def read_groups(
    paths: Sequence[Path | str],
    groups: Sequence[Mapping[str, Any]],
    *,
    seed: int,
    chain_order: Iterable[str],
    designed_chains: Iterable[str],
    first_id: int = 1,
    native_sequences: Mapping[str, str] | None = None,
) -> tuple[GroupSequences, ...]:
    """Read every group of a draw plan, one FASTA per group, in plan order.

    `groups` and `seed` are the `draw_plan` entries and base seed of the invocation
    (`count`, `batches`, `seed_offset`, `temperature`). Group numbers are the positions in the
    plan. Each group's native seed is `native_seed(seed, seed_offset)` and its headers must
    state the group's declared temperature.
    """
    if len(paths) != len(groups):
        raise FastaError(f"{len(paths)} FASTA file(s) for {len(groups)} draw group(s)")
    order, designed = tuple(chain_order), tuple(designed_chains)  # every group reads them
    return tuple(
        read_fasta(
            path,
            chain_order=order,
            designed_chains=designed,
            group=index,
            expected_draws=plan["count"] * plan.get("batches", 1),
            first_id=first_id,
            seed=native_seed(seed, plan["seed_offset"]),
            temperature=plan.get("temperature"),
            native_sequences=native_sequences,
        )
        for index, (path, plan) in enumerate(zip(paths, groups, strict=True))
    )

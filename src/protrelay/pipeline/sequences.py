"""Read the designed sequences of a LigandMPNN result and apply one draw to a molecule.

`sequence_view` reads the FASTA artifacts of a collected LigandMPNN result: each file is
selected with `select_artifact` (so its digest is verified), parsed in the chain order
LigandMPNN wrote it and checked against the conversion record of the backbone, the draw
plan and the result's own `draws` metadata. The view is a tree of immutable objects keyed by
group and native draw ID. It is computed on read; nothing is stored into the result.

`apply_draw` takes the caller's `Molecule`, one `DrawView` and an explicit map from FASTA
chain to molecular instance, and returns a new `Molecule` whose designed protein instances
carry the designed sequences. Chains are matched to instances by the map alone, never by
sequence value or by name. ProtRelay does not decide whether a system is binary or ternary,
which ligands, nucleotides or ions it holds, or which MSA and template an instance uses:
the caller supplies the molecule and those choices and receives them back untouched.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from protrelay.contracts import Molecule, ToolResult

from .selection import select_artifact, select_artifacts

# The LigandMPNN readers load gemmi; they are imported where a view is built, so that
# importing `protrelay.pipeline` does not load the adapter package.
if TYPE_CHECKING:
    from protrelay.tools.sequence.ligandmpnn import HandoffRecord
    from protrelay.tools.sequence.ligandmpnn._fasta import GroupSequences

#: The residues a designed or fixed chain may contain; anything else (X, B, U, ...) is unknown.
STANDARD_RESIDUES = frozenset("ACDEFGHIKLMNPQRSTVWY")
_RECORD_ROLE = "structure_conversion"


@dataclass(frozen=True)
class DrawView:
    """One draw: the sequence of every chain in FASTA order.

    `draw_id` is the native `id=` of the draw inside its group's file and `index` its
    position over all groups, the position in the result's `draws` metadata. `chains` holds
    `(chain, sequence)` for every chain of the record; `designed` and `fixed` split it.
    `native` is the native record of the draw's group, `(chain, sequence)` as LigandMPNN read
    the input structure (`X` for a residue it does not know); a draw built by hand may leave
    it empty. `seed` is the seed the draw's header states. `temperature` is the temperature
    the request declared for the draw's group and `observed_temperature` the one the header
    states (`None` for a header without `T=`); the view refuses a header that contradicts the
    declaration. `fixed_positions` lists, per designed chain, the 0-based positions the request
    did not release for design (`fixed_residues`, or outside `redesigned_residues`) with the
    name of their residue; the view refuses a draw that changes one and `apply_draw` keeps them.
    It is empty for a draw built by hand and for a call without residue selectors.
    """

    group: int
    draw_id: int
    index: int
    seed: int
    temperature: float
    chains: tuple[tuple[str, str], ...]
    designed: tuple[tuple[str, str], ...]
    fixed: tuple[tuple[str, str], ...]
    native: tuple[tuple[str, str], ...] = ()
    observed_temperature: float | None = None
    fixed_positions: tuple[tuple[str, tuple[tuple[int, str], ...]], ...] = ()

    @property
    def sequences(self) -> dict[str, str]:
        """A new mapping of chain to sequence on every call."""
        return dict(self.chains)


@dataclass(frozen=True)
class GroupView:
    """One draw group: its FASTA artifact, native record and draws."""

    group: int
    role: str
    sha256: str
    expected_draws: int
    seed: int
    temperature: float
    native: tuple[tuple[str, str], ...]
    draws: tuple[DrawView, ...]


@dataclass(frozen=True)
class SequenceView:
    """The designed sequences of one LigandMPNN result.

    `chain_order` is the order of the chains in every FASTA record (the sorted PDB chains
    of the structure LigandMPNN read), split into `designed_chains` and `fixed_chains`.
    `source_chains` pairs each chain with the chain name of the structure that was handed
    over (the author chain of an mmCIF backbone). `seed` is the base seed of the call,
    `backbone_sha256` the digest of the PDB LigandMPNN read and `record_sha256` the digest
    of the conversion record (`None` for a PDB backbone).
    """

    tool: str
    member_id: str
    chain_order: tuple[str, ...]
    designed_chains: tuple[str, ...]
    fixed_chains: tuple[str, ...]
    source_chains: tuple[tuple[str, str], ...]
    seed: int
    backbone_sha256: str
    record_sha256: str | None
    groups: tuple[GroupView, ...]

    @property
    def draws(self) -> tuple[DrawView, ...]:
        """Every draw of every group, in group and file order."""
        return tuple(draw for group in self.groups for draw in group.draws)

    def draw(self, group: int, draw_id: int) -> DrawView:
        """The draw with native ID `draw_id` of group `group`."""
        for candidate in self.groups:
            if candidate.group == group:
                for draw in candidate.draws:
                    if draw.draw_id == draw_id:
                        return draw
        raise ValueError(f"The view has no draw {draw_id} in group {group}")

    def source_chain(self, chain: str) -> str:
        """The chain name in the handed-over structure of a FASTA chain."""
        for pdb, source in self.source_chains:
            if pdb == chain:
                return source
        raise ValueError(
            f"{chain!r} is not a source chain of this view; chains are {self.chain_order}"
        )


def _plan(result: ToolResult) -> list[dict[str, Any]]:
    from protrelay.tools.sequence.ligandmpnn._fasta import plan_entry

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
        raise ValueError(f"{name} {list(stated)} differs from the conversion record {list(have)}")
    return have


def _record(result: ToolResult, record: HandoffRecord | None) -> HandoffRecord | None:
    from protrelay.tools.sequence.ligandmpnn import read_conversion

    if record is None:
        if not any(a.role == _RECORD_ROLE for a in result.artifacts):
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
    if summary is not None and summary.get("record_sha256") != record.sha256:
        raise ValueError("The conversion record differs from the one the result names")
    if result.metadata.get("backbone_sha256") != record.output["sha256"]:
        raise ValueError(
            "The conversion record describes another backbone than the PDB LigandMPNN read"
        )
    return record


def _fixed_positions(
    result: ToolResult,
    record: HandoffRecord | None,
    order: Sequence[str],
    designed: Sequence[str],
):
    """The positions of the designed chains that the call does not release for design.

    A call with a conversion record derives them from the record (numbering table, sequences
    and applied selectors). A PDB call has no record: its collected result states them in
    `fixed_positions` when the call fixed or redesigned residues, and a result without that
    statement carries no positions to check.
    """
    from protrelay.tools.sequence.ligandmpnn._positions import mask_from_record, stated

    if record is not None:
        return mask_from_record(record).fixed
    value = result.metadata.get("fixed_positions")
    return () if value is None else stated(value, order, designed)


def _check_residues(group: GroupSequences) -> None:
    for draw in group.draws:
        for chain, sequence in draw.chains:
            for position, letter in enumerate(sequence, 1):
                if letter not in STANDARD_RESIDUES:
                    raise ValueError(
                        f"Group {group.group} draw {draw.draw_id}: unknown residue {letter!r} "
                        f"in chain {chain} at position {position}"
                    )


def sequence_view(
    result: ToolResult,
    *,
    chain_order: Iterable[str] | None = None,
    designed_chains: Iterable[str] | None = None,
    record: HandoffRecord | None = None,
    seed: int | None = None,
) -> SequenceView:
    """The verified, immutable view of the FASTA artifacts of a LigandMPNN `result`.

    A call with an mmCIF backbone has a conversion record (found in `result`, or passed as
    `record`): it supplies the chain order, the designed chains and the native sequences, and
    a stated `chain_order` or `designed_chains` must agree with it. A call with a PDB
    backbone has none, so both must be stated. `seed` is the base seed of the call; it
    defaults to the seed the files say and every group must agree with it.

    Raises `ValueError` for a result that is not a complete LigandMPNN result, a changed
    file, a group or file count that differs from the draw plan, duplicate, missing or
    surplus draw IDs, a wrong chain count, a changed fixed chain or length, a draw that
    changes a position of a designed chain that the call did not release (a `fixed_residues`
    entry, or a residue outside `redesigned_residues`; the error names the chain, the position
    and its residue), an unknown residue, or draws that differ from the result's `draws`
    metadata.
    """
    from protrelay.tools.sequence.ligandmpnn._fasta import native_seed, read_fasta, read_groups
    from protrelay.tools.sequence.ligandmpnn._positions import check_fixed

    if result.tool != "ligandmpnn":
        raise ValueError(f"A sequence view needs a ligandmpnn result, not {result.tool!r}")
    if result.state != "complete":
        raise ValueError(f"The ligandmpnn result is {result.state}, not complete")
    plan = _plan(result)
    record = _record(result, record)
    if record is None:
        if chain_order is None or designed_chains is None:
            raise ValueError(
                "A call without a conversion record (PDB backbone) needs chain_order and "
                "designed_chains"
            )
        order, designed = tuple(chain_order), tuple(designed_chains)
        native, source_chains = None, tuple((c, c) for c in order)
        digest = result.metadata.get("backbone_sha256")
        if not isinstance(digest, str):
            raise ValueError("The result carries no backbone digest")
    else:
        order = _same("chain_order", chain_order, record.conversion.fasta_chain_order)
        pdb = tuple(item["pdb"] for item in record.selectors["chains_to_design"])
        designed = _same("designed_chains", designed_chains, pdb)
        native = dict(record.conversion.chain_sequences)
        source_chains = tuple((c, record.conversion.source_chain(c)) for c in order)
        digest = record.output["sha256"]
    fixed = _fixed_positions(result, record, order, designed)
    expected = ["sequences"] if len(plan) == 1 else [f"sequences_{i}" for i in range(len(plan))]
    held = sorted(a.role for a in select_artifacts(result, kind="sequence"))
    if held != sorted(expected):
        raise ValueError(
            f"The result holds FASTA roles {held} but its draw plan has {len(plan)} "
            f"group{'s' if len(plan) != 1 else ''} ({expected})"
        )
    selected = [select_artifact(result, role=role) for role in expected]
    paths = [item.path for item in selected]
    kwargs = {
        "chain_order": order,
        "designed_chains": designed,
        "native_sequences": native,
    }
    if seed is None:
        first = read_fasta(paths[0], group=0, **kwargs)
        if first.draws[0].seed is None:
            raise ValueError("The FASTA headers carry no seed; state seed explicitly")
        seed = first.draws[0].seed - plan[0]["seed_offset"]
    for entry in plan:
        native_seed(seed, entry["seed_offset"])
    groups = read_groups(paths, plan, seed=seed, **kwargs)
    views, index = [], 0
    for item, entry, parsed in zip(selected, plan, groups, strict=True):
        _check_residues(parsed)
        draws = []
        for draw in parsed.draws:
            check_fixed(
                fixed,
                dict(parsed.native),
                dict(draw.chains),
                f"Group {parsed.group} draw {draw.draw_id}",
            )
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
                    fixed,
                )
            )
            index += 1
        views.append(
            GroupView(
                parsed.group,
                item.role,
                item.artifact.sha256,
                entry["count"] * entry["batches"],
                seed + entry["seed_offset"],
                entry["temperature"],
                parsed.native,
                tuple(draws),
            )
        )
    listed = [":".join(s for _, s in d.chains) for g in views for d in g.draws]
    if result.metadata.get("draws") != listed:
        raise ValueError("The draws in the result metadata differ from the FASTA files")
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


def _is_native(current: str, native: str) -> bool:
    """`current` is the native sequence, an `X` of the native record standing for any residue."""
    return len(current) == len(native) and all(
        n in (c, "X") for c, n in zip(current, native, strict=True)
    )


def _clip(sequence: str, width: int = 40) -> str:
    return sequence if len(sequence) <= width else f"{sequence[:width]}... ({len(sequence)})"


def apply_draw(molecule: Molecule, draw: DrawView, instances: Mapping[str, str]) -> Molecule:
    """A new molecule whose designed protein instances carry the sequences of `draw`.

    `instances` maps every FASTA chain of the draw (designed and fixed) to the instance ID
    of a protein component of `molecule`, one chain per instance. The map is the only link
    between chains and instances: two chains with one sequence are told apart by it, and
    no chain is matched by sequence value or by name. A fixed chain must equal its
    instance's sequence; a designed chain must keep its instance's length and, when the draw
    carries the native record, the instance must hold the native sequence of that chain (an
    `X` of the record matches any residue), so a swapped map of two equally long designed
    chains is refused. Start from the molecule that holds the designed structure's sequence,
    not from the result of an earlier draw. Components that
    are not mapped (ligands, ions, nucleotides, further proteins) are returned as they are,
    and `molecule` is not changed. An unmapped chain, an extra key, an instance that does
    not exist, is not a protein or is claimed twice, a differing fixed sequence, a length
    change, a designed chain whose instance is not its native sequence and a change of a
    position in `draw.fixed_positions` raise `ValueError`; the last names the chain, the
    position and its residue.
    """
    if not isinstance(molecule, Molecule):
        raise ValueError("apply_draw takes a Molecule")  # noqa: TRY004
    chains = dict(draw.chains)
    mapping = dict(instances)
    unmapped = [c for c in chains if c not in mapping]
    if unmapped:
        raise ValueError(f"Chains {unmapped} of the draw are not mapped to a molecular instance")
    extra = sorted(c for c in mapping if c not in chains)
    if extra:
        raise ValueError(f"The instance map names chains {extra} that the draw does not have")
    by_id = {c.instance_id: c for c in molecule.components}
    claimed: dict[str, str] = {}
    for chain, instance in mapping.items():
        component = by_id.get(instance)
        if component is None:
            raise ValueError(f"Chain {chain} is mapped to unknown instance {instance!r}")
        if component.kind != "protein":
            raise ValueError(
                f"Chain {chain} is mapped to instance {instance!r}, a {component.kind}"
            )
        if instance in claimed:
            raise ValueError(
                f"Chains {claimed[instance]} and {chain} are mapped to instance {instance!r}"
            )
        claimed[instance] = chain
    designed = dict(draw.designed)
    native = dict(draw.native)
    held = dict(draw.fixed_positions)
    values: dict[str, str] = {}
    for chain, instance in mapping.items():
        current, sequence = by_id[instance].value, chains[chain]
        if chain in designed:
            if len(current) != len(sequence):
                raise ValueError(
                    f"Designed chain {chain} has {len(sequence)} residues but instance "
                    f"{instance!r} has {len(current)}"
                )
            if chain in native and not _is_native(current, native[chain]):
                raise ValueError(
                    f"Designed chain {chain} was designed from {_clip(native[chain])} but "
                    f"instance {instance!r} holds {_clip(current)}"
                )
            for index, label in held.get(chain, ()):
                if not 0 <= index < len(sequence):
                    raise ValueError(
                        f"Fixed position {index + 1} ({label}) is outside designed chain {chain}"
                    )
                if sequence[index] != current[index]:
                    raise ValueError(
                        f"Designed chain {chain} position {index + 1} ({label}) is not released "
                        f"for design and would change from {current[index]} to {sequence[index]}"
                    )
            values[instance] = sequence
        elif current != sequence:
            raise ValueError(
                f"Fixed chain {chain} differs from the sequence of instance {instance!r}"
            )
    return Molecule(
        tuple(
            replace(c, value=values[c.instance_id]) if c.instance_id in values else c
            for c in molecule.components
        )
    )


__all__ = [
    "STANDARD_RESIDUES",
    "DrawView",
    "GroupView",
    "SequenceView",
    "apply_draw",
    "sequence_view",
]

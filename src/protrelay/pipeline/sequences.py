"""Read the designed sequences of a result and apply one draw to a molecule.

`sequence_view` returns the designed sequences of a collected result as its adapter reads
them (`designed_sequences`; LigandMPNN is the adapter that exports it). The view is a tree
of immutable objects keyed by group and native draw ID. It is computed on read; nothing is
stored into the result.

`apply_draw` takes the caller's `Molecule`, one `DrawView` and an explicit map from FASTA
chain to molecular instance, and returns a new `Molecule` whose designed protein instances
carry the designed sequences. Chains are matched to instances by the map alone, never by
sequence value or by name. ProtRelay does not decide whether a system is binary or ternary,
which ligands, nucleotides or ions it holds, or which MSA and template an instance uses:
the caller supplies the molecule and those choices and receives them back untouched.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import replace
from typing import TYPE_CHECKING

from protrelay.contracts import Molecule, ToolResult
from protrelay.contracts.sequences import DrawView, SequenceView

# The adapter package loads gemmi; it is imported where a view is built, so that importing
# `protrelay.pipeline` does not load it.
if TYPE_CHECKING:
    from protrelay.tools.sequence.ligandmpnn import HandoffRecord


def sequence_view(
    result: ToolResult,
    *,
    chain_order: Iterable[str] | None = None,
    designed_chains: Iterable[str] | None = None,
    record: HandoffRecord | None = None,
    seed: int | None = None,
) -> SequenceView:
    """The verified, immutable view of the designed sequences of `result`.

    The adapter of the result's tool reads them: its `designed_sequences` function takes
    these arguments, and a tool whose adapter exports none is refused. For a LigandMPNN
    result the prepared backbone supplies chain order, designed chains and residue
    placement, and the conversion record of a converted input also identifies source
    chains. Explicit `chain_order`, `designed_chains` and `seed` must agree with the
    prepared values. FASTA artifacts are verified and read against the same rules used at
    collection.
    """
    from protrelay.tools import adapter

    read = getattr(adapter(result.tool), "designed_sequences", None)
    if read is None:
        raise ValueError(f"{result.tool} produces no designed sequences")
    return read(
        result, chain_order=chain_order, designed_chains=designed_chains, record=record, seed=seed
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


__all__ = ["apply_draw", "sequence_view"]

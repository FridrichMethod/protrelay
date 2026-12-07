"""The designed sequences of one sequence-design result, as immutable records.

An adapter that designs sequences builds a `SequenceView` from its collected result: a tree
of frozen objects keyed by draw group and native draw ID. The records hold what the result's
files state and nothing a consumer decides.
"""

from __future__ import annotations

from dataclasses import dataclass

#: The one-letter codes of the twenty standard amino acids.
STANDARD_RESIDUES = frozenset("ACDEFGHIKLMNPQRSTVWY")


@dataclass(frozen=True)
class DrawView:
    """One draw: the sequence of every chain in FASTA order.

    `draw_id` is the native `id=` of the draw inside its group's file and `index` its
    position over all groups. `chains` holds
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

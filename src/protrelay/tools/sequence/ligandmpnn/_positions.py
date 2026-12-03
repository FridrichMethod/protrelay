"""Which residues of a LigandMPNN draw the request lets differ from the native record.

LigandMPNN designs a residue when its PDB chain is in `chains_to_design` and, if
`redesigned_residues` is given, the residue is listed there, or, if `fixed_residues` is
given, it is not listed (the selector grammar of `run.py`). Every other residue keeps its
native amino acid. A FASTA chain sequence lists the protein residues that have a CA atom in
file order, so position `k` of a chain is the `k`-th row of the numbering table that is a
protein residue of that PDB chain. This module places each position on its PDB residue,
derives the positions a call fixes and checks a draw against them. It reads no FASTA file.
A chain is placed when a stated selector names one of its protein residues: the grammar fixes
or frees every other designed chain as a whole, which needs no residue.

The module has no dependency outside the package.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from protrelay.contracts import file_digest

from ._structure import _ONE_LETTER, VENDOR_ALTLOC, ResidueRecord, read_numbering

#: `(chain, ((index, label), ...))`: the 0-based FASTA positions of a designed chain that the
#: request does not release, each with the name of its residue.
FixedPositions = tuple[tuple[str, tuple[tuple[int, str], ...]], ...]


def _clip(sequence: str, width: int = 40) -> str:
    return sequence if len(sequence) <= width else f"{sequence[:width]}... ({len(sequence)})"


class PositionError(ValueError):
    """A draw changes a residue the request did not release, or positions cannot be placed."""


@dataclass(frozen=True)
class Site:
    """One position of a chain's FASTA sequence and the residue it stands for."""

    index: int  # 0-based position in the chain's sequence
    name: str  # as the native selectors write it: PDB chain, number, insertion code
    source: str  # the residue in the handed structure; equal to `name` for a PDB

    @property
    def label(self) -> str:
        return self.name if self.source == self.name else f"{self.name}, source {self.source}"


def _source(row: ResidueRecord, name: str) -> str:
    same = (row.auth_chain, row.auth_number, row.auth_icode) == (
        row.pdb_chain,
        row.pdb_number,
        row.pdb_icode,
    )
    return name if same else f"{row.auth_chain}:{row.auth_number}{row.auth_icode}"


def place(
    numbering: Iterable[ResidueRecord],
    chain_sequences: Iterable[tuple[str, str]],
    chains: Iterable[str] | None = None,
) -> dict[str, tuple[Site, ...]]:
    """The residue of every position of the chains of `chain_sequences` that matter.

    The `k`-th protein row of a PDB chain in the numbering table must spell the `k`-th letter
    of the chain's sequence; a table that holds another number of protein residues (a residue
    without a CA atom is not in the sequence) or other letters cannot be placed and raises
    `PositionError`: a position that cannot be named cannot be checked. Only the PDB chains in
    `chains` are placed (all of them when it is None): a call needs the positions of the chains
    it designs, and a chain it does not design is compared whole against the native record, so
    an unplaceable chain that is not designed does not matter.
    """
    rows = [row for row in numbering if row.kind == "protein"]
    wanted = None if chains is None else set(chains)
    placed: dict[str, tuple[Site, ...]] = {}
    for chain, sequence in chain_sequences:
        if wanted is not None and chain not in wanted:
            continue
        held = [row for row in rows if row.pdb_chain == chain]
        if len(held) != len(sequence):
            raise PositionError(
                f"Chain {chain} has {len(held)} protein residues in the numbering table but "
                f"{len(sequence)} in the native sequence (a protein residue without a CA atom "
                "is not read), so its positions cannot be placed on residues"
            )
        spelled = "".join(_ONE_LETTER.get(row.residue_name, "X") for row in held)
        if spelled != sequence:
            raise PositionError(
                f"The protein residues of chain {chain} in the numbering table spell "
                f"{spelled[:40]!r}, not the native sequence {sequence[:40]!r}, so its "
                "positions cannot be placed on residues"
            )
        sites = []
        for index, row in enumerate(held):
            name = f"{row.pdb_chain}{row.pdb_number}{row.pdb_icode}"
            sites.append(Site(index, name, _source(row, name)))
        placed[chain] = tuple(sites)
    return placed


#: The name and label of a position of a chain that is fixed whole without being placed.
NOT_PLACED = "not placed"


def locate(
    numbering: Iterable[ResidueRecord],
    chain_sequences: Iterable[tuple[str, str]],
    designed: Iterable[str],
    fixed: Iterable[str] = (),
    redesigned: Iterable[str] = (),
) -> FixedPositions:
    """The positions of the `designed` chains that the native selectors do not release.

    The selectors are read as `fixed_positions` reads them (`redesigned` wins when given), and
    only the chains they need are placed on residues: a designed chain is placed when a selector
    names it (the chain is the first character of a residue name), and `PositionError` says so
    when it cannot be. Every other designed chain is decided by the grammar alone: with `fixed`
    it has no fixed position, and with `redesigned` all of its positions are fixed. The latter
    carry the name of their residue when the chain can be placed and the label `NOT_PLACED`
    when it cannot (a residue without a CA atom).
    """
    rows = [row for row in numbering if row.kind == "protein"]
    sequences = tuple(chain_sequences)
    designed, fixed, redesigned = tuple(designed), tuple(fixed), tuple(redesigned)
    named = {name[:1] for name in (redesigned or fixed)}
    placed = place(rows, sequences, [chain for chain in designed if chain in named])
    if redesigned:
        for chain, sequence in sequences:
            if chain not in designed or chain in named:
                continue
            try:
                placed.update(place(rows, [(chain, sequence)]))
            except PositionError:
                sites = (Site(index, NOT_PLACED, NOT_PLACED) for index in range(len(sequence)))
                placed[chain] = tuple(sites)
    return fixed_positions(placed, designed, fixed, redesigned)


def fixed_positions(
    placed: Mapping[str, Sequence[Site]],
    designed: Iterable[str],
    fixed: Iterable[str] = (),
    redesigned: Iterable[str] = (),
) -> FixedPositions:
    """The positions of the `designed` chains that the native selectors do not release.

    `fixed` and `redesigned` are native residue names (`A12B`). With `redesigned` only those
    residues are designed, otherwise every residue but the `fixed` ones; a name that is not a
    residue of the structure releases or holds nothing, as in the native tool.
    """
    held, chosen = set(fixed), set(redesigned)
    out = []
    for chain in designed:
        pairs = tuple(
            (site.index, site.label)
            for site in placed.get(chain, ())
            if (site.name not in chosen if chosen else site.name in held)
        )
        if pairs:
            out.append((chain, pairs))
    return tuple(out)


def check_fixed(
    fixed: FixedPositions,
    native: Mapping[str, str],
    chains: Mapping[str, str],
    where: str,
) -> None:
    """Each fixed position of each designed chain of a draw holds its native residue.

    `native` and `chains` map a chain to its sequence in the native record and in the draw;
    the sequences of one chain have one length. Raises `PositionError` naming the chain, the
    position (1-based), its residue and the two amino acids.
    """
    for chain, pairs in fixed:
        reference, sequence = native[chain], chains[chain]
        for index, label in pairs:
            if sequence[index] != reference[index]:
                raise PositionError(
                    f"{where}: chain {chain} position {index + 1} ({label}) is not released for "
                    f"design (fixed, or outside redesigned_residues) and changed from "
                    f"{reference[index]} to {sequence[index]}"
                )


def stated(value: Any, order: Sequence[str], designed: Sequence[str]) -> FixedPositions:
    """The `fixed_positions` a collected result states, read back and checked for shape."""
    if not isinstance(value, Mapping):
        raise PositionError("The result's fixed_positions is not a mapping of chain to positions")
    out = []
    for chain, pairs in value.items():
        if chain not in order:
            raise PositionError(
                f"The result's fixed_positions names chain {chain!r}, not in {order}"
            )
        if (
            not isinstance(pairs, list)
            or not pairs
            or any(
                not isinstance(pair, list)
                or len(pair) != 2
                or type(pair[0]) is not int
                or pair[0] < 0
                or not isinstance(pair[1], str)
                for pair in pairs
            )
        ):
            raise PositionError(f"The fixed_positions of chain {chain} are not [index, name] pairs")
        if chain in designed:
            out.append((chain, tuple((index, label) for index, label in pairs)))
    return tuple(out)


@dataclass(frozen=True)
class Mask:
    """What a call lets a draw change: the native record, the designed chains, the fixed positions."""

    order: tuple[str, ...]  # FASTA chain order
    native: tuple[tuple[str, str], ...]  # the native sequence of every chain, in `order`
    designed: tuple[str, ...]
    fixed: FixedPositions

    def check(self, text: str, where: str) -> None:
        """A draw record (chains joined by `:`) against the native sequences and the mask."""
        native = dict(self.native)
        chains = self._chains(text, where)
        for chain, sequence in chains.items():
            if len(sequence) != len(native[chain]):
                raise PositionError(f"{where}: chain {chain} length differs from the native record")
            if chain not in self.designed and sequence != native[chain]:
                raise PositionError(f"{where}: fixed chain {chain} differs from the native record")
        check_fixed(self.fixed, native, chains, where)

    def check_native(self, native_text: str, where: str) -> None:
        """The native record of a FASTA file spells the structure the mask was placed on."""
        for chain, sequence in self._chains(native_text, where).items():
            if sequence != dict(self.native)[chain]:
                raise PositionError(
                    f"{where}: native chain {chain} differs from the input structure sequence "
                    f"(native {_clip(sequence)!r}, structure {_clip(dict(self.native)[chain])!r})"
                )

    def matches_native(self, native_text: str) -> bool:
        """Whether `native_text` is the native record of the structure the mask was placed on."""
        parts = native_text.split(":")
        return len(parts) == len(self.order) and parts == [s for _, s in self.native]

    def _chains(self, text: str, where: str) -> dict[str, str]:
        parts = text.split(":")
        if len(parts) != len(self.order):
            raise PositionError(
                f"{where}: record has {len(parts)} chain(s) but {len(self.order)} were expected "
                f"({', '.join(self.order)})"
            )
        return dict(zip(self.order, parts, strict=True))


def _names(entries: Any, key: str) -> list[str]:
    try:
        return [entry["pdb"] for entry in entries]
    except (KeyError, TypeError):
        raise PositionError(
            f"The conversion record lists its {key} without PDB names, so positions cannot "
            "be placed"
        ) from None


def mask_from_record(record: Any) -> Mask:
    """The mask of a call with a conversion record (an mmCIF backbone).

    The record's numbering table and sequences place the positions; its selector listing
    names, in PDB terms, the designed chains, the fixed residues (the caller's and the ones
    added to keep a label chain exact) and the redesigned residues. A call without residue
    selectors needs no placement.
    """
    selectors = record.selectors
    designed = tuple(_names(selectors.get("chains_to_design", []), "chains_to_design"))
    fixed = [
        *_names(selectors.get("fixed_residues", []), "fixed_residues"),
        *_names(selectors.get("added_fixed_residues", []), "added_fixed_residues"),
    ]
    redesigned = _names(selectors.get("redesigned_residues", []), "redesigned_residues")
    conversion = record.conversion
    held: FixedPositions = ()
    if fixed or redesigned:
        held = locate(conversion.numbering, conversion.chain_sequences, designed, fixed, redesigned)
    return Mask(
        tuple(conversion.fasta_chain_order), tuple(conversion.chain_sequences), designed, held
    )


def _read_pdb_call(
    path: Path, designed: Sequence[str], fixed: Sequence[str], redesigned: Sequence[str]
) -> tuple[tuple[tuple[str, str], ...], FixedPositions]:
    """The sequences and the fixed positions of a PDB call, read the way LigandMPNN reads the PDB.

    This is the one placement of a PDB call: `check_pdb_selectors` runs it before the native run
    and `mask_from_request` after it, from the input PDB and the selectors alone.
    """
    numbering, sequences = read_numbering(path, altloc=VENDOR_ALTLOC)
    return sequences, locate(numbering, sequences, designed, fixed, redesigned)


def check_pdb_selectors(
    path: Path, designed: Sequence[str], fixed: Sequence[str], redesigned: Sequence[str]
) -> None:
    """Refuse a PDB call whose stated selectors cannot be placed, before the native run.

    The numbering table of a PDB call comes from the input PDB alone, so whether the selectors
    can be placed on residues is known when the call is prepared: `collect` would refuse every
    draw of a call that cannot (a selector names a chain with a protein residue that has no CA
    atom of occupancy above 0, which LigandMPNN does not read, or the file cannot be read as a
    table). Raises `ValueError` with the text `collect` would give, and says that the call is
    refused before the run.
    """
    try:
        _read_pdb_call(path, designed, fixed, redesigned)
    except ValueError as error:
        raise ValueError(
            f"Residue selectors cannot be checked in the draws: {error} (the input PDB decides "
            "this, so the call is refused before the native run)"
        ) from None


def mask_from_request(settings: Mapping[str, Any]) -> Mask | None:
    """The mask of a call without a record (a PDB backbone), or None when it has no selectors.

    A call that fixes or redesigns residues is read from its input PDB, whose digest must be
    the one `prepare` recorded, the way LigandMPNN reads it (`altloc="prody"`); a call without
    residue selectors needs no placement. `check_pdb_selectors` refuses, at `prepare`, a call
    whose file this cannot place.
    """
    resident = settings.get("resident")
    request = resident.get("request") if isinstance(resident, Mapping) else None
    if not isinstance(request, Mapping):
        return None
    fixed = str(request.get("fixed_residues", "")).split()
    redesigned = str(request.get("redesigned_residues", "")).split()
    if not fixed and not redesigned:
        return None
    path = Path(request["input"])
    if file_digest(path) != settings.get("backbone_sha256"):
        raise PositionError("The input structure changed after preparation")
    designed = tuple(str(request["chains_to_design"]).split(","))
    sequences, held = _read_pdb_call(path, designed, fixed, redesigned)
    return Mask(
        tuple(sorted(chain for chain, _ in sequences)), tuple(sorted(sequences)), designed, held
    )


def request_chains(settings: Mapping[str, Any]) -> tuple[tuple[str, ...], tuple[str, ...]] | None:
    """The FASTA chain order and the designed chains of a PDB call, or None when unknown.

    The chain order is read from the input PDB, which must be at hand with the digest
    `prepare` recorded and must be readable; the designed chains come from the request. A call
    whose input is gone or changed leaves the answer open: it is a check, not a requirement.
    """
    resident = settings.get("resident")
    request = resident.get("request") if isinstance(resident, Mapping) else None
    if not isinstance(request, Mapping) or not request.get("input"):
        return None
    path = Path(request["input"])
    if not path.is_file() or file_digest(path) != settings.get("backbone_sha256"):
        return None
    try:
        sequences = read_numbering(path, altloc=VENDOR_ALTLOC)[1]
    except ValueError:
        return None
    designed = tuple(str(request["chains_to_design"]).split(","))
    return tuple(sorted(chain for chain, _ in sequences)), designed


def whole_chain_mask(
    layout: tuple[tuple[str, ...], tuple[str, ...]], native_text: str
) -> Mask | None:
    """A mask that compares whole chains and places no residue, from `request_chains`.

    The native sequences are those of the FASTA's own native record `native_text`, so it need
    not spell the input PDB; None when it has another number of chains than the PDB.
    """
    order, designed = layout
    parts = native_text.split(":")
    if len(parts) != len(order):
        return None
    return Mask(order, tuple(zip(order, parts, strict=True)), designed, ())


def as_statement(fixed: FixedPositions) -> dict[str, list[list[Any]]]:
    """`fixed` as the JSON-compatible `fixed_positions` a collected result carries."""
    return {chain: [[index, label] for index, label in pairs] for chain, pairs in fixed}

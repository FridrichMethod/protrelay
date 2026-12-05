"""Convert design-output structures to the PDB form LigandMPNN reads.

The conversion keeps author (auth) chain IDs and author residue numbers, so
`fixed_residues` and `redesigned_residues` selectors written against the source
structure keep their meaning. Residues are never renumbered. A chain ID that PDB
cannot carry (several characters, or not a letter or digit) is replaced through
an explicit, reversible chain map. Anything that PDB cannot represent without
loss raises `StructureConversionError`; no partial file is published.

The module is a pure library: it imports gemmi and the standard library only and
needs no vendor environment.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import itertools
import json
import math
import os
import re
import tempfile
import zlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

import gemmi

from protrelay.contracts import file_digest
from protrelay.pipeline.objects import DEFAULT_MAX_DECOMPRESSED_BYTES

CONVERTER = "protrelay.ligandmpnn.structure-to-pdb"
CONVERTER_VERSION = 2
COORDINATE_DECIMALS = 3
#: Largest coordinate difference a round trip may show (half a unit of the last PDB decimal).
COORDINATE_TOLERANCE = 0.5 * 10**-COORDINATE_DECIMALS + 1e-9
ALTLOC_POLICIES = ("highest-occupancy", "first")
#: The reading of a PDB's alternate locations that `read_numbering` takes in addition to the
#: conversion policies: the atoms ProDy keeps when LigandMPNN reads the file (see `ALTLOCS_READ`).
VENDOR_ALTLOC = "prody"
#: The alternate locations ProDy keeps (`parsePDB` with its default `altloc="A"`): a blank one
#: (`"\0"` in gemmi) and `A`. An atom with any other alternate location is not read, so a residue
#: whose atoms all carry another one (`B`, `1`, ...) is not read at all, and of two residues that
#: share a number (microheterogeneity) the one on `A` atoms is read, whichever the file lists first.
ALTLOCS_READ = ("\0", "A")
#: Characters LigandMPNN accepts as chain identifiers, in the order a chain map draws from them.
CHAIN_CHARACTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"

_CHUNK = 1 << 20
_MIN_NUMBER, _MAX_NUMBER = -999, 9999
_MAX_SERIAL = 99999
_WATER = {"HOH", "WAT", "DOD"}
_ONE_LETTER = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
    "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
    "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}  # fmt: skip
#: The modified amino acids that ProDy's `protein` selection takes in addition to the twenty
#: standard ones: the `NONSTANDARD` table of ProDy 2.4.1, the version in the `requirements.txt`
#: of the pinned LigandMPNN source and so in the vendor environment that reads the PDB. A newer
#: ProDy also selects ARN ASH GLH HISD HISE HISP LYN TYM; the vendor environment this module
#: describes does not, and a vendor sequence that differs is refused where it is compared.
_PRODY_NONSTANDARD = frozenset(
    ("ASX", "GLX", "CSO", "CYX", "HIP", "HID", "HIE", "HSD", "HSE", "HSP", "MSE", "CME")
    + ("SEC", "SEP", "TPO", "PTR", "PHD", "XLE", "XAA", "MEN", "CSB")
)
#: The residue names LigandMPNN can read as protein: a residue is protein when its name is here
#: and it has a CA atom, whatever the record type.
PRODY_PROTEIN = frozenset(_ONE_LETTER) | _PRODY_NONSTANDARD
_PLAIN = re.compile(r"-?[0-9]+[A-Za-z]?")
_NUMBERED = re.compile(r"(-?[0-9]+)([A-Za-z]?)")


class StructureConversionError(ValueError):
    """The structure cannot be written as PDB without loss or ambiguity."""


@dataclass(frozen=True)
class ResidueRecord:
    """One row of the numbering table: a residue in source and PDB coordinates.

    `auth_*` are the author chain, number and insertion code of the source (the PDB
    values for a PDB input). `label_*` are the mmCIF label identifiers and are None
    for a PDB input or for residues without them (ligands have no label sequence ID).
    """

    auth_chain: str
    auth_number: int
    auth_icode: str
    label_asym_id: str | None
    label_seq_id: int | None
    entity_id: str | None
    residue_name: str
    kind: str  # protein, nucleic, water or hetero
    pdb_chain: str
    pdb_number: int
    pdb_icode: str


@dataclass(frozen=True)
class StructureConversion:
    """The converted file, its digests, chain map, numbering table and provenance."""

    output_path: str
    input_sha256: str
    output_sha256: str
    input_format: str  # "mmcif" or "pdb"
    converted: bool  # False when the supplied PDB bytes were published unchanged
    model_policy: str
    altloc_policy: str
    chain_map: tuple[tuple[str, str], ...]  # (source auth chain, PDB chain)
    numbering: tuple[ResidueRecord, ...]
    fasta_chain_order: tuple[str, ...]  # PDB chains with protein residues, in LigandMPNN order
    chain_sequences: tuple[tuple[str, str], ...]  # (PDB chain, one-letter sequence), CA-bearing
    atoms_in: int  # atoms of the selected model
    atoms_out: int
    atoms_dropped_by_altloc: int
    provenance: dict[str, Any] = field(default_factory=dict)

    @cached_property
    def _by_auth(self) -> dict[tuple[str, int, str], ResidueRecord]:
        return {(r.auth_chain, r.auth_number, r.auth_icode): r for r in self.numbering}

    @cached_property
    def _by_pdb(self) -> dict[tuple[str, int, str], ResidueRecord]:
        return {(r.pdb_chain, r.pdb_number, r.pdb_icode): r for r in self.numbering}

    @cached_property
    def _by_label(self) -> dict[tuple[str, int], ResidueRecord]:
        return {
            (r.label_asym_id, r.label_seq_id): r
            for r in self.numbering
            if r.label_asym_id is not None and r.label_seq_id is not None
        }

    @cached_property
    def forward_chains(self) -> dict[str, str]:
        """Source auth chain to PDB chain."""
        return dict(self.chain_map)

    @cached_property
    def reverse_chains(self) -> dict[str, str]:
        """PDB chain to source auth chain."""
        return {pdb: source for source, pdb in self.chain_map}

    def pdb_chain(self, source_chain: str) -> str:
        try:
            return self.forward_chains[source_chain]
        except KeyError:
            raise StructureConversionError(f"Unknown source chain {source_chain!r}") from None

    def source_chain(self, pdb_chain: str) -> str:
        try:
            return self.reverse_chains[pdb_chain]
        except KeyError:
            raise StructureConversionError(f"Unknown PDB chain {pdb_chain!r}") from None

    def label_chain(self, label_asym_id: str) -> str:
        """The source author chain that holds the residues of a label asym ID."""
        chains = {r.auth_chain for r in self.numbering if r.label_asym_id == label_asym_id}
        if not chains:
            raise StructureConversionError(f"No label chain {label_asym_id!r}")
        if len(chains) > 1:
            raise StructureConversionError(
                f"Label chain {label_asym_id!r} spans several author chains {sorted(chains)}"
            )
        return chains.pop()

    def pdb_chains(self, source_chains: Iterable[str], *, scheme: str = "auth") -> list[str]:
        """Translate a `chains_to_design` list written against the source chains.

        The `auth` scheme names author chains and the `label` scheme label asym IDs.
        """
        if scheme == "label":
            return [self.pdb_chain(self.label_chain(chain)) for chain in source_chains]
        if scheme != "auth":
            raise StructureConversionError(f"Unknown selector scheme {scheme!r}")
        return [self.pdb_chain(chain) for chain in source_chains]

    def residue(self, selector: str, *, scheme: str = "auth") -> ResidueRecord:
        """The numbering row a source selector names (see `to_pdb_selector` for the forms)."""
        return self._resolve(selector, scheme)

    def to_pdb_selector(self, selector: str, *, scheme: str = "auth") -> str:
        """Translate a source residue selector to the form LigandMPNN reads.

        The `auth` scheme takes `<chain><number><icode>` (`A12`, `B-3`, `A12B`) or the
        unambiguous `<chain>:<number><icode>`; it is required for chains with several
        characters. The `label` scheme takes `<label_asym_id>:<label_seq_id>`.
        """
        record = self._resolve(selector, scheme)
        return f"{record.pdb_chain}{record.pdb_number}{record.pdb_icode}"

    def to_pdb_selectors(self, selectors: Iterable[str], *, scheme: str = "auth") -> list[str]:
        return [self.to_pdb_selector(item, scheme=scheme) for item in selectors]

    def to_source_selector(self, selector: str) -> str:
        """Translate a PDB selector back to the source author numbering.

        A single-character source chain gives `A12B`; any other chain gives `AA:12B`.
        """
        match = _NUMBERED.fullmatch(selector[1:]) if selector else None
        if match is None:
            raise StructureConversionError(f"Invalid PDB residue selector {selector!r}")
        key = (selector[0], int(match[1]), match[2])
        try:
            record = self._by_pdb[key]
        except KeyError:
            raise StructureConversionError(f"No residue {selector!r} in the PDB file") from None
        number = f"{record.auth_number}{record.auth_icode}"
        if len(record.auth_chain) == 1 and record.auth_chain != ":":
            return record.auth_chain + number
        return f"{record.auth_chain}:{number}"

    def _resolve(self, selector: str, scheme: str) -> ResidueRecord:
        if scheme == "label":
            asym, _, seq = selector.rpartition(":")
            if not asym or not seq.isdigit():
                raise StructureConversionError(f"Label selector needs asym:seq, got {selector!r}")
            try:
                return self._by_label[(asym, int(seq))]
            except KeyError:
                raise StructureConversionError(f"No label residue {selector!r}") from None
        if scheme != "auth":
            raise StructureConversionError(f"Unknown selector scheme {scheme!r}")
        if ":" in selector:
            chain, _, rest = selector.rpartition(":")
            candidates = [(chain, rest)] if chain in self.forward_chains else []
        else:
            candidates = [
                (chain, selector[len(chain) :])
                for chain in self.forward_chains
                if selector.startswith(chain) and _PLAIN.fullmatch(selector[len(chain) :])
            ]
        if len(candidates) > 1:
            raise StructureConversionError(
                f"Ambiguous selector {selector!r}; write it as chain:number"
            )
        match = _NUMBERED.fullmatch(candidates[0][1]) if candidates else None
        if match is None:
            raise StructureConversionError(f"Selector {selector!r} names no known source chain")
        key = (candidates[0][0], int(match[1]), match[2])
        try:
            return self._by_auth[key]
        except KeyError:
            raise StructureConversionError(f"No source residue {selector!r}") from None

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible record, including the numbering table."""
        return {
            "schema_version": 1,
            "output_path": self.output_path,
            "input_sha256": self.input_sha256,
            "output_sha256": self.output_sha256,
            "input_format": self.input_format,
            "converted": self.converted,
            "model_policy": self.model_policy,
            "altloc_policy": self.altloc_policy,
            "chain_map": [list(pair) for pair in self.chain_map],
            "numbering": [asdict(record) for record in self.numbering],
            "fasta_chain_order": list(self.fasta_chain_order),
            "chain_sequences": [list(pair) for pair in self.chain_sequences],
            "atoms_in": self.atoms_in,
            "atoms_out": self.atoms_out,
            "atoms_dropped_by_altloc": self.atoms_dropped_by_altloc,
            "provenance": self.provenance,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StructureConversion:
        """The record of `to_dict`; a document that is not one raises `StructureConversionError`."""
        if (
            not isinstance(data, Mapping)
            or type(data.get("schema_version")) is not int
            or data["schema_version"] != 1
        ):
            raise StructureConversionError("Unsupported structure conversion schema")
        try:
            return cls(
                output_path=data["output_path"],
                input_sha256=data["input_sha256"],
                output_sha256=data["output_sha256"],
                input_format=data["input_format"],
                converted=data["converted"],
                model_policy=data["model_policy"],
                altloc_policy=data["altloc_policy"],
                chain_map=tuple((a, b) for a, b in data["chain_map"]),
                numbering=tuple(ResidueRecord(**row) for row in data["numbering"]),
                fasta_chain_order=tuple(data["fasta_chain_order"]),
                chain_sequences=tuple((a, b) for a, b in data["chain_sequences"]),
                atoms_in=data["atoms_in"],
                atoms_out=data["atoms_out"],
                atoms_dropped_by_altloc=data["atoms_dropped_by_altloc"],
                provenance=dict(data["provenance"]),
            )
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            raise StructureConversionError(
                f"Malformed structure conversion record: {error!r}"
            ) from None


@dataclass
class _Atom:
    name: str
    element: str
    x: float
    y: float
    z: float
    occupancy: float
    b_factor: float | None  # None where the source holds no value
    charge: int
    order: int = 0  # 1-based place among the atom records of a PDB read with `ordered`, else 0


@dataclass
class _Residue:
    chain: str  # source auth chain
    number: int
    icode: str
    name: str
    hetero: bool
    label_asym_id: str | None
    label_seq_id: int | None
    entity_id: str | None
    atoms: list[_Atom]

    @property
    def kind(self) -> str:
        return residue_kind(self.name, self.hetero, (atom.name for atom in self.atoms))

    @property
    def in_polymer(self) -> bool:
        """ATOM records and the amino acids LigandMPNN reads as protein despite HETATM."""
        return not self.hetero or self.kind == "protein"


def residue_kind(name: str, hetero: bool, atom_names: Iterable[str]) -> str:
    """`protein`, `nucleic`, `water` or `hetero`: how a residue is read and written.

    LigandMPNN reads protein with ProDy's `protein` selection: a residue whose name is a standard
    amino acid or one of ProDy's modified amino acids (`PRODY_PROTEIN`) and that has a CA atom.
    The selection does not depend on the record type, so a residue is protein by that name
    whether it is written as ATOM or HETATM; a residue on ATOM records is protein by its name
    alone, and a residue on HETATM records only with a CA atom (an amino acid ProDy does not
    know, such as UNK, HYP, PCA, ORN or DAL, is not protein on either). A residue on ATOM
    records that is not protein is `nucleic` when gemmi knows it as a nucleotide and `hetero`
    otherwise; any other HETATM residue is `hetero`. The converter, the read-back and the atom
    counts all call this one function.
    """
    if name in _WATER:
        return "water"
    if name in PRODY_PROTEIN:
        return "protein" if not hetero or "CA" in set(atom_names) else "hetero"
    if hetero:
        return "hetero"
    info = gemmi.find_tabulated_residue(name)
    if info is not None and info.found() and info.is_nucleic_acid():
        return "nucleic"
    return "hetero"


def _drain(stream: Any, limit: int | None, what: str) -> bytes:
    """Read `stream` to its end, refusing more than `limit` bytes without holding them."""
    chunks: list[bytes] = []
    size = 0
    while chunk := stream.read(_CHUNK):
        size += len(chunk)
        if limit is not None and size > limit:
            raise StructureConversionError(f"{what} exceeds the limit of {limit} bytes")
        chunks.append(chunk)
    return b"".join(chunks)


def _read_text(
    path: Path, limit: int | None, *, pdb_remarks: bool = False
) -> tuple[str, str, bool]:
    """The ASCII text of a structure file, the SHA-256 of the file's bytes and gzip or not.

    The file is read once and that read is what is hashed and parsed. A gzip stream (whatever
    the file name says) is expanded in chunks and refused once it passes `limit` bytes; the
    compressed file is held to the same limit.
    """
    with Path(path).open("rb") as stream:
        raw = _drain(stream, limit, "Structure file")
    digest = hashlib.sha256(raw).hexdigest()
    compressed = raw[:2] == b"\x1f\x8b"
    if compressed:
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(raw), mode="rb") as expanded:
                raw = _drain(expanded, limit, "Decompressed structure")
        except (OSError, EOFError, zlib.error) as error:
            raise StructureConversionError(f"Invalid gzip structure: {error}") from None
    try:
        if pdb_remarks and not raw.isascii():
            # REMARK text has no bearing on the coordinates read by ProDy. Retain its bytes
            # in the digest while allowing a UTF-8 remark in an otherwise ASCII PDB.
            raw = b"\n".join(line for line in raw.split(b"\n") if line[:6] != b"REMARK")
        return raw.decode("ascii"), digest, compressed
    except UnicodeDecodeError:
        raise StructureConversionError("Structure text must be ASCII") from None


def _is_mmcif(text: str) -> bool:
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        return stripped.startswith("data_")
    return False


_DIGITS36 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_SERIALS = 10**5 + 26 * 36**4  # atom serials of five characters: decimal, then upper-case hybrid-36


def _serial(position: int) -> str:
    """`position` (from 1) as the five characters of a PDB atom serial number."""
    if position < 10**5:
        return f"{position:5d}"
    value, digits = position - 10**5 + 10 * 36**4, ""
    for _ in range(5):
        value, rest = divmod(value, 36)
        digits = _DIGITS36[rest] + digits
    return digits


def _number_atoms(text: str) -> tuple[str, int]:
    """PDB text whose atom records carry their place in the file as serial number, and their count.

    gemmi keeps one residue for the blocks of one identity and one name and lists the others in
    the order they start, so after parsing only the serial number of an atom (columns 7-11) says
    where the file wrote it. Written serials need not be unique or increasing, so they are
    replaced; nothing else of a line changes. gemmi takes a line as an atom record by its first
    four letters, `ATOM` or `HETA` in any case.
    """
    lines = text.split("\n")
    count = 0
    for index, line in enumerate(lines):
        if len(line) >= 11 and line[:4].upper() in ("ATOM", "HETA"):
            count += 1
            if count >= _SERIALS:
                raise StructureConversionError(
                    f"A PDB with {_SERIALS} atom records or more cannot be put in file order"
                )
            lines[index] = line[:6] + _serial(count) + line[11:]
    return "\n".join(lines), count


def _mark_missing_b_factors(block: gemmi.cif.Block) -> None:
    """Spell every missing B factor "nan", which gemmi reads as NaN.

    gemmi reads "." and "?" as 20.0, and a token that is not a finite number as NaN. Only
    ".", "?" and the "nan" or "NaN" that some writers emit are missing; anything else that is
    not a finite number is refused.
    """
    for row in block.find(["_atom_site.B_iso_or_equiv"]):
        token = row[0]
        if gemmi.cif.is_null(token) or token.lower() == "nan":
            row[0] = "nan"
        elif not math.isfinite(gemmi.cif.as_number(token)):
            raise StructureConversionError(f"mmCIF B factor {token} is not a finite number")


def _read_models(text: str, *, ordered: bool = False) -> tuple[str, list[list[_Residue]]]:
    """Parse text into one residue list per model; residues of a chain stay file-ordered.

    With `ordered`, a PDB's atoms carry their place in the file (`_Atom.order`); an mmCIF does not.
    """
    count = 0
    if _is_mmcif(text):
        try:
            block = gemmi.cif.read_string(text).sole_block()
        except (RuntimeError, ValueError) as error:
            raise StructureConversionError(f"Unreadable mmCIF: {error}") from None
        for column in ("auth_asym_id", "auth_seq_id", "label_comp_id", "Cartn_x"):
            if not block.find(["_atom_site." + column]):
                raise StructureConversionError(f"mmCIF lacks _atom_site.{column}")
        _mark_missing_b_factors(block)
        try:
            structure = gemmi.make_structure_from_block(block)
        except (RuntimeError, ValueError) as error:
            raise StructureConversionError(f"Unreadable mmCIF: {error}") from None
        fmt = "mmcif"
    else:
        numbered, count = _number_atoms(text) if ordered else (text, 0)
        try:
            structure = gemmi.read_pdb_string(numbered)
        except (RuntimeError, ValueError) as error:
            reason: Exception = error
            if ordered:  # the message names the file as written, not the numbered text
                try:
                    gemmi.read_pdb_string(text)
                except (RuntimeError, ValueError) as original:
                    reason = original
            raise StructureConversionError(f"Unreadable PDB: {reason}") from None
        fmt = "pdb"
    models = []
    for model in structure:
        residues = []
        for chain in model:
            for residue in chain:
                atoms = []
                for atom in residue:
                    place = atom.serial if fmt == "pdb" and ordered else 0
                    if place and not 1 <= place <= count:
                        raise StructureConversionError(
                            f"Atom {atom.name} of chain {chain.name!r} residue "
                            f"{residue.seqid.num}{residue.seqid.icode.strip()} cannot be put in "
                            "file order"
                        )
                    atoms.append(
                        (
                            atom.altloc,
                            _Atom(
                                atom.name,
                                atom.element.name.upper(),
                                atom.pos.x,
                                atom.pos.y,
                                atom.pos.z,
                                atom.occ,
                                None if math.isnan(atom.b_iso) else atom.b_iso,
                                atom.charge,
                                place,
                            ),
                        )
                    )
                label = residue.subchain if fmt == "mmcif" else None
                residues.append(
                    (
                        _Residue(
                            chain.name,
                            residue.seqid.num,
                            residue.seqid.icode.strip(),
                            residue.name,
                            residue.het_flag == "H",
                            label or None,
                            residue.label_seq if fmt == "mmcif" else None,
                            (residue.entity_id or None) if fmt == "mmcif" else None,
                            [],
                        ),
                        atoms,
                    )
                )
        models.append(residues)
    if not models:
        raise StructureConversionError(
            f"The {fmt} structure has no model with atoms (an mmCIF atom_site loop needs rows "
            "and the _atom_site.label_alt_id column to be read as a model)"
        )
    return fmt, models


@dataclass(frozen=True)
class StructureInspection:
    """What a structure file offers before a policy picks from it."""

    input_format: str  # "mmcif" or "pdb"
    models: int
    conformers: bool  # some atom of some model carries an alternate location
    chains_by_model: tuple[tuple[str, ...], ...]  # source author chains, in file order


def inspect_structure(
    source: Path | str, *, max_decompressed_bytes: int | None = DEFAULT_MAX_DECOMPRESSED_BYTES
) -> StructureInspection:
    """Count the models and report alternate locations and chains without converting.

    A file, or the expansion of a gzip stream, over `max_decompressed_bytes` is refused (the
    default is the limit of `protrelay.pipeline.objects.object_view`; `None` lifts it).
    """
    text, _, _ = _read_text(Path(source), max_decompressed_bytes)
    fmt, models = _read_models(text)
    return StructureInspection(
        fmt,
        len(models),
        any(altloc != "\0" for entries in models for _, atoms in entries for altloc, _ in atoms),
        tuple(tuple(dict.fromkeys(residue.chain for residue, _ in entries)) for entries in models),
    )


def choose_altloc(occupancies: Mapping[str, Sequence[float]], policy: str) -> str | None:
    """The alternate location a conformer policy keeps, or None when there is none.

    `occupancies` maps each alternate location identifier, in the order the file lists them,
    to the occupancies of the atoms that carry it. `first` keeps the first identifier listed.
    `highest-occupancy` keeps the conformer whose atoms have the highest mean occupancy, so a
    conformer is not favored for having more atoms; means are compared to six decimals, and
    equal means go to the identifier that sorts first.
    """
    if policy not in ALTLOC_POLICIES:
        raise StructureConversionError(f"altloc must be one of {ALTLOC_POLICIES}")
    if not occupancies:
        return None
    if policy == "first":
        return next(iter(occupancies))
    return min(
        occupancies,
        key=lambda a: (-round(math.fsum(occupancies[a]) / len(occupancies[a]), 6), a),
    )


def _read_as_one_residue(survivors: list[_Residue]) -> _Residue | None:
    """The one residue ProDy reads from the kept atoms of several residue names at one identity.

    ProDy takes every atom whose residue name it selects as protein and lists the CA atoms of
    occupancy above 0, each under its own residue name, so a backbone on blank locations whose
    side chain is on `A` with another name (SER N CA C O, CYS CB SG) is one residue named by its
    CA atom. That holds when every kept name is one ProDy selects and exactly one of the residues
    holds such a CA atom: that residue carries the name and the atoms of all of them. Two CA
    atoms are two FASTA positions, no CA is no position, and an atom of a name ProDy does not
    select is not part of the residue; the numbering table holds none of these as one row, so
    None is returned and the identity stays a conflict.
    """
    if any(residue.name not in PRODY_PROTEIN for residue in survivors):
        return None
    carriers = [
        residue
        for residue in survivors
        if any(atom.name == "CA" and atom.occupancy > 0 for atom in residue.atoms)
    ]
    if len(carriers) != 1:
        return None
    (carrier,) = carriers
    carrier.atoms = [atom for residue in survivors for atom in residue.atoms]
    return carrier


def _resolve_altlocs(
    entries: list[tuple[_Residue, list[tuple[str, _Atom]]]], policy: str
) -> tuple[list[_Residue], int, bool]:
    """Apply the conformer policy per (chain, number, icode) group; reject identity conflicts.

    The `prody` policy keeps the atoms ProDy keeps (`ALTLOCS_READ`) and drops a residue none of
    whose atoms is kept; where several residue names remain at one identity it reads them as one
    residue when ProDy does (`_read_as_one_residue`); the others keep one conformer per group
    (`choose_altloc`).
    """
    groups: dict[tuple[str, int, str], list[tuple[_Residue, list[tuple[str, _Atom]]]]] = {}
    for entry in entries:
        residue = entry[0]
        groups.setdefault((residue.chain, residue.number, residue.icode), []).append(entry)
    kept: list[_Residue] = []
    dropped = 0
    had_altloc = False
    for key, group in groups.items():
        occupancies: dict[str, list[float]] = {}
        for _, atoms in group:
            for altloc, atom in atoms:
                if altloc != "\0":
                    occupancies.setdefault(altloc, []).append(atom.occupancy)
        if not occupancies and len(group) > 1:
            names = ", ".join(sorted({entry[0].name for entry in group}))
            raise StructureConversionError(
                f"Residue identity {key[0]!r} {key[1]}{key[2]} is used by several residues ({names})"
            )
        if policy == VENDOR_ALTLOC:
            wanted: tuple[str, ...] = ALTLOCS_READ
            had_altloc = had_altloc or bool(occupancies)
        else:
            chosen = choose_altloc(occupancies, policy)
            wanted = ("\0", chosen) if chosen is not None else ("\0",)
            had_altloc = had_altloc or chosen is not None
        survivors = []
        for residue, atoms in group:
            residue.atoms = [a for alt, a in atoms if alt in wanted]
            dropped += len(atoms) - len(residue.atoms)
            if residue.atoms:
                survivors.append(residue)
        if not survivors and policy == VENDOR_ALTLOC:
            continue
        if len(survivors) > 1 and policy == VENDOR_ALTLOC:
            one = _read_as_one_residue(survivors)
            survivors = survivors if one is None else [one]
        if len(survivors) != 1:
            raise StructureConversionError(
                f"Residue identity {key[0]!r} {key[1]}{key[2]} has conflicting residues "
                "after conformer selection"
            )
        names = [atom.name for atom in survivors[0].atoms]
        if len(set(names)) != len(names):
            raise StructureConversionError(
                f"Duplicate atom names in residue {key[0]!r} {key[1]}{key[2]}"
            )
        kept.append(survivors[0])
    return (_in_vendor_order(kept) if policy == VENDOR_ALTLOC else kept), dropped, had_altloc


def _ca_atom(residue: _Residue) -> _Atom | None:
    """The CA atom that makes a protein residue a position of a FASTA sequence, or None.

    LigandMPNN lists one position per CA atom of occupancy above 0 of a residue ProDy selects as
    protein; a protein residue without one (no CA, or CA occupancy 0) is no position.
    """
    if residue.kind != "protein":
        return None
    return next((atom for atom in residue.atoms if atom.name == "CA" and atom.occupancy > 0), None)


def _in_vendor_order(residues: list[_Residue]) -> list[_Residue]:
    """`residues` with the positions of each chain listed in the file order of their CA atoms.

    ProDy lists one position per CA atom, in the order the file writes the atoms, whereas the
    residues are listed by where their identity (chain, number, insertion code) first appears.
    The two orders differ when a residue's CA atom is written after a later residue, for example
    an `A` conformer written after the blank-location atoms of the next residues. The residues
    that are positions (`_ca_atom`) are permuted among the places they hold, chain by chain, into
    the file order of their CA atoms; every other residue keeps its place, so a table already in
    that order is returned unchanged. An atom without a place (`_Atom.order` 0, an mmCIF) leaves
    the order as it is.
    """
    places: dict[str, list[int]] = {}
    file_place: dict[int, int] = {}
    for index, residue in enumerate(residues):
        if (atom := _ca_atom(residue)) is not None:
            places.setdefault(residue.chain, []).append(index)
            file_place[index] = atom.order
    ordered = list(residues)
    for held in places.values():
        for index, source in zip(held, sorted(held, key=file_place.__getitem__), strict=True):
            ordered[index] = residues[source]
    return ordered


def _chains_in_order(residues: Iterable[_Residue]) -> list[str]:
    seen: dict[str, None] = {}
    for residue in residues:
        seen.setdefault(residue.chain)
    return list(seen)


def _build_chain_map(chains: list[str], explicit: Mapping[str, str] | None) -> dict[str, str]:
    """Map every source chain to a distinct letter or digit, keeping usable IDs as they are."""
    explicit = dict(explicit or {})
    unknown = sorted(set(explicit) - set(chains))
    if unknown:
        raise StructureConversionError(f"chain_map names unknown source chains {unknown}")
    mapping: dict[str, str] = {}
    for source, target in explicit.items():
        if len(target) != 1 or target not in CHAIN_CHARACTERS:
            raise StructureConversionError(f"chain_map target {target!r} is not a letter or digit")
        mapping[source] = target
    for chain in chains:
        if chain not in mapping and len(chain) == 1 and chain in CHAIN_CHARACTERS:
            mapping[chain] = chain
    if len(set(mapping.values())) != len(mapping):
        raise StructureConversionError("Chain map is not one-to-one")
    pool = (c for c in CHAIN_CHARACTERS if c not in mapping.values())
    for chain in chains:
        if chain not in mapping:
            try:
                mapping[chain] = next(pool)
            except StopIteration:
                raise StructureConversionError(
                    f"No chain map exists: {len(chains)} chains exceed the {len(CHAIN_CHARACTERS)} "
                    "single-character identifiers PDB readers accept"
                ) from None
    return {chain: mapping[chain] for chain in chains}


def _atom_name_field(atom: _Atom) -> str:
    if len(atom.name) == 4 or len(atom.element) == 2:
        return atom.name.ljust(4)
    return " " + atom.name.ljust(3)


def _check_representable(residues: list[_Residue]) -> None:
    for residue in residues:
        where = f"{residue.chain!r} {residue.number}{residue.icode} {residue.name}"
        if not _MIN_NUMBER <= residue.number <= _MAX_NUMBER:
            raise StructureConversionError(
                f"Author number of residue {where} is outside the PDB range "
                f"{_MIN_NUMBER}..{_MAX_NUMBER}"
            )
        if len(residue.icode) > 1:
            raise StructureConversionError(f"Insertion code of residue {where} is too long")
        if not 1 <= len(residue.name) <= 3 or not residue.name.isprintable():
            raise StructureConversionError(f"Residue name of {where} does not fit PDB columns")
        if not residue.chain.isascii() or not residue.chain.isprintable():
            raise StructureConversionError(f"Chain ID {residue.chain!r} is not printable ASCII")
        for atom in residue.atoms:
            if not 1 <= len(atom.name) <= 4 or not atom.name.isprintable() or " " in atom.name:
                raise StructureConversionError(f"Atom name {atom.name!r} of {where} does not fit")
            if atom.element in ("", "X", "?") or len(atom.element) > 2:
                raise StructureConversionError(f"Atom {atom.name} of {where} has no element")
            for value in (atom.x, atom.y, atom.z):
                if not math.isfinite(value):
                    raise StructureConversionError(f"Nonfinite coordinate in {where}")
                if len(f"{value:.{COORDINATE_DECIMALS}f}") > 8:
                    raise StructureConversionError(f"Coordinate {value} of {where} overflows PDB")
            if len(f"{atom.occupancy:.2f}") > 6 or len(_b_field(atom)) > 6:
                raise StructureConversionError(f"Occupancy or B factor of {where} overflows PDB")
            if not -9 <= atom.charge <= 9:
                raise StructureConversionError(f"Charge of atom {atom.name} of {where} overflows")


def _chain_members(residues: list[_Residue], source_chain: str) -> tuple[list, list]:
    """The residues of a chain that precede its TER record, in file order, and those after it."""
    members = [r for r in residues if r.chain == source_chain]
    return [r for r in members if r.in_polymer], [r for r in members if not r.in_polymer]


def _b_field(atom: _Atom) -> str:
    """The tempFactor columns of a PDB record, blank where the atom has no B factor."""
    return " " * 6 if atom.b_factor is None else f"{atom.b_factor:6.2f}"


def _pdb_text(
    residues: list[_Residue], chain_map: Mapping[str, str], remarks: list[str]
) -> tuple[str, int]:
    """Render each chain's polymer residues in file order, then TER, then its other residues.

    A residue keeps its own record type; a modified amino acid on HETATM records stays among
    the polymer residues, where LigandMPNN reads it.
    """
    lines = [f"REMARK 999 {remark}"[:80] for remark in remarks]
    serial = 0
    atoms_written = 0

    def put(record: str, residue: _Residue, atom: _Atom, chain: str) -> None:
        nonlocal serial, atoms_written
        serial += 1
        atoms_written += 1
        charge = f"{abs(atom.charge)}{'+' if atom.charge > 0 else '-'}" if atom.charge else "  "
        lines.append(
            f"{record:<6}{serial:>5} {_atom_name_field(atom)} {residue.name:>3} {chain}"
            f"{residue.number:>4}{residue.icode or ' '}   "
            f"{atom.x:8.3f}{atom.y:8.3f}{atom.z:8.3f}{atom.occupancy:6.2f}{_b_field(atom)}"
            f"          {atom.element:>2}{charge}"
        )

    for source_chain in _chains_in_order(residues):
        chain = chain_map[source_chain]
        polymer, hetero = _chain_members(residues, source_chain)
        for residue in polymer:
            for atom in residue.atoms:
                put("HETATM" if residue.hetero else "ATOM", residue, atom, chain)
        if polymer:
            serial += 1
            last = polymer[-1]
            lines.append(
                f"TER   {serial:>5}      {last.name:>3} {chain}{last.number:>4}{last.icode or ' '}"
            )
        for residue in hetero:
            for atom in residue.atoms:
                put("HETATM", residue, atom, chain)
    lines.append("END")
    if serial > _MAX_SERIAL:
        raise StructureConversionError(
            f"{serial} PDB records exceed the {_MAX_SERIAL} atom serial numbers of the format"
        )
    return "\n".join(lines) + "\n", atoms_written


def _verify_roundtrip(text: str, residues: list[_Residue], chain_map: Mapping[str, str]) -> None:
    """Read the rendered PDB back and require the same residues, atoms and coordinates."""
    expected = []
    for source_chain in _chains_in_order(residues):
        for residue in itertools.chain.from_iterable(_chain_members(residues, source_chain)):
            expected.append((chain_map[source_chain], residue))
    try:
        structure = gemmi.read_pdb_string(text)
    except (RuntimeError, ValueError) as error:
        raise StructureConversionError(f"Rendered PDB is unreadable: {error}") from None
    if len(structure) != 1:
        raise StructureConversionError("Rendered PDB has an unexpected number of models")
    observed = [(chain.name, residue) for chain in structure[0] for residue in chain]
    if len(observed) != len(expected):
        raise StructureConversionError(
            f"Residue loss in PDB output: {len(expected)} expected, {len(observed)} read back"
        )
    for (chain, want), (read_chain, got) in zip(expected, observed, strict=True):
        key = (chain, want.number, want.icode, want.name, want.hetero)
        read = (read_chain, got.seqid.num, got.seqid.icode.strip(), got.name, got.het_flag == "H")
        if key != read:
            raise StructureConversionError(f"Residue changed in PDB output: {key} became {read}")
        if len(got) != len(want.atoms):
            raise StructureConversionError(
                f"Atom loss in residue {key}: {len(want.atoms)} expected, {len(got)} read back"
            )
        for atom, back in zip(want.atoms, got, strict=True):
            if atom.name != back.name or atom.element != back.element.name.upper():
                raise StructureConversionError(f"Atom identity changed in residue {key}")
            if atom.charge != back.charge:
                raise StructureConversionError(f"Charge changed in residue {key}")
            shift = max(
                abs(atom.x - back.pos.x), abs(atom.y - back.pos.y), abs(atom.z - back.pos.z)
            )
            if shift > COORDINATE_TOLERANCE:
                raise StructureConversionError(f"Coordinates of {atom.name} in {key} moved {shift}")


def _protein_sequences(
    residues: list[_Residue], chain_map: Mapping[str, str]
) -> tuple[tuple[str, str], ...]:
    sequences: dict[str, list[str]] = {}
    for residue in residues:
        if _ca_atom(residue) is not None:
            sequences.setdefault(chain_map[residue.chain], []).append(
                _ONE_LETTER.get(residue.name, "X")
            )
    return tuple((chain, "".join(letters)) for chain, letters in sequences.items())


def _numbering(residues: list[_Residue], chain_map: Mapping[str, str]) -> tuple[ResidueRecord, ...]:
    """The numbering table of the residues that are written, in file order."""
    return tuple(
        ResidueRecord(
            r.chain,
            r.number,
            r.icode,
            r.label_asym_id,
            r.label_seq_id,
            r.entity_id,
            r.name,
            r.kind,
            chain_map[r.chain],
            r.number,
            r.icode,
        )
        for r in residues
    )


def read_numbering(
    source: Path | str,
    *,
    model: int = 1,
    altloc: str = "first",
    max_decompressed_bytes: int | None = DEFAULT_MAX_DECOMPRESSED_BYTES,
) -> tuple[tuple[ResidueRecord, ...], tuple[tuple[str, str], ...]]:
    """The numbering table and protein sequences of a structure as LigandMPNN reads it.

    Returns the rows of `convert_to_pdb` for `source` with its chain IDs unchanged, and the
    `(chain, one-letter sequence)` pairs of its CA-bearing protein residues. Nothing is
    written and the chain IDs are not checked against the PDB format. `altloc` is a
    conversion policy (`first`, `highest-occupancy`) or `prody`, which keeps the atoms ProDy
    keeps when LigandMPNN reads a PDB (`ALTLOCS_READ`): the rows and sequences are then the
    vendor's whatever the file's alternate locations, which no conversion policy guarantees,
    and the protein residues of a chain are listed in the file order of their CA atoms
    (`_in_vendor_order`; an mmCIF has no file order to follow).
    """
    _, numbering, sequences = _read_numbering_with_digest(
        source, model=model, altloc=altloc, max_decompressed_bytes=max_decompressed_bytes
    )
    return numbering, sequences


def _read_numbering_with_digest(
    source: Path | str,
    *,
    positions: bool = True,
    model: int = 1,
    altloc: str = "first",
    max_decompressed_bytes: int | None = DEFAULT_MAX_DECOMPRESSED_BYTES,
) -> tuple[str, tuple[ResidueRecord, ...], tuple[tuple[str, str], ...]]:
    """Digest and numbering derived from the same input bytes."""
    path = Path(source)
    vendor_pdb = path.suffix.lower() == ".pdb" and altloc == VENDOR_ALTLOC
    text, digest, _ = _read_text(path, max_decompressed_bytes, pdb_remarks=vendor_pdb)
    if vendor_pdb:
        # Gemmi also accepts record types such as ATOMXX that ProDy ignores.
        text = "\n".join(
            line
            for line in text.split("\n")
            if line[:4].upper() not in ("ATOM", "HETA") or line[:6].strip() in ("ATOM", "HETATM")
        )
    _, models = _read_models(text, ordered=altloc == VENDOR_ALTLOC)
    if not isinstance(model, int) or not 1 <= model <= len(models):
        raise StructureConversionError(f"Structure has {len(models)} model(s); requested {model}")
    if not positions:
        # With no residue selectors only the CA stream matters. Several CA atoms at one
        # author residue can have an unambiguous sequence and no unique numbering table.
        assert vendor_pdb
        atoms = sorted(
            (atom.order, residue.chain, _ONE_LETTER.get(residue.name, "X"))
            for residue, entries in models[model - 1]
            if residue.name in PRODY_PROTEIN
            for location, atom in entries
            if location in ALTLOCS_READ and atom.name == "CA" and atom.occupancy > 0
        )
        letters: dict[str, list[str]] = {}
        for _, chain, letter in atoms:
            letters.setdefault(chain, []).append(letter)
        return digest, (), tuple((c, "".join(seq)) for c, seq in letters.items())
    residues, _, _ = _resolve_altlocs(models[model - 1], altloc)
    identity = {chain: chain for chain in _chains_in_order(residues)}
    return digest, _numbering(residues, identity), _protein_sequences(residues, identity)


def _publish(destination: Path, payload: bytes) -> None:
    """Atomically publish new bytes; an existing file must already hold the same bytes."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=destination.parent, prefix=".pdb-")
    pending = Path(name)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(payload)
        try:
            os.link(pending, destination)
        except FileExistsError:
            if destination.read_bytes() != payload:
                raise FileExistsError(
                    f"{destination} already holds a different structure"
                ) from None
    finally:
        pending.unlink(missing_ok=True)


def convert_to_pdb(
    source: Path | str,
    destination: Path | str,
    *,
    model: int = 1,
    altloc: str = "highest-occupancy",
    chain_map: Mapping[str, str] | None = None,
    max_decompressed_bytes: int | None = DEFAULT_MAX_DECOMPRESSED_BYTES,
) -> StructureConversion:
    """Write `source` (mmCIF or PDB, optionally gzip) as the PDB LigandMPNN reads.

    `model` selects the 1-based model to keep; the rest are dropped and counted in
    `model_policy`. `altloc` selects one conformer per residue: `highest-occupancy`
    keeps the alternate location whose atoms have the highest mean occupancy (ties go
    to the lowest identifier; see `choose_altloc`) and `first` keeps the first one listed
    in the file. Atoms
    of other conformers are dropped and counted. A single-model, altloc-free PDB
    whose chains are letters or digits is published byte for byte (`converted` is
    False). `chain_map` pins source-to-PDB chain assignments; the remaining chains
    keep their ID when it is a letter or digit and otherwise take the first unused
    letter or digit, in file order.

    Nothing is written when the structure is unrepresentable (chain or residue
    conflicts, numbers outside -999..9999, names or coordinates that overflow PDB
    columns, a failed read-back comparison, a file or a gzip expansion over
    `max_decompressed_bytes`) and an existing, different destination raises
    FileExistsError. The file is read once; `input_sha256` is the digest of those bytes.
    """
    source = Path(source)
    destination = Path(destination)
    if altloc not in ALTLOC_POLICIES:
        raise StructureConversionError(f"altloc must be one of {ALTLOC_POLICIES}")
    text, input_digest, compressed = _read_text(source, max_decompressed_bytes)
    fmt, models = _read_models(text, ordered=True)
    if not isinstance(model, int) or not 1 <= model <= len(models):
        raise StructureConversionError(f"Structure has {len(models)} model(s); requested {model}")
    entries = models[model - 1]
    atoms_in = sum(len(atoms) for _, atoms in entries)
    if not atoms_in:
        raise StructureConversionError("Structure has no atoms")
    residues, dropped, had_altloc = _resolve_altlocs(entries, altloc)
    _check_representable(residues)
    chains = _chains_in_order(residues)
    mapping = _build_chain_map(chains, chain_map)
    identity = all(source_chain == pdb for source_chain, pdb in mapping.items())
    verbatim = fmt == "pdb" and not compressed and identity and len(models) == 1 and not had_altloc
    if verbatim:  # the published bytes are the file, which ProDy reads in the order it writes it
        residues = _in_vendor_order(residues)
    sequences = _protein_sequences(residues, mapping)
    if not sequences:
        raise StructureConversionError("Structure has no protein residues with a CA atom")

    model_policy = f"model {model} of {len(models)}"
    remarks = [
        f"{CONVERTER} v{CONVERTER_VERSION}",
        f"SOURCE SHA256 {input_digest[:32]}",
        f"SOURCE FORMAT {fmt}; {model_policy}; ALTLOC {altloc}",
    ] + [
        f"CHAIN {source_chain} -> {pdb}"
        for source_chain, pdb in mapping.items()
        if source_chain != pdb
    ]
    if verbatim:
        payload = text.encode("ascii")  # the bytes that were read: ASCII decoding is lossless
        atoms_out = atoms_in
    else:
        rendered, atoms_out = _pdb_text(residues, mapping, remarks)
        _verify_roundtrip(rendered, residues, mapping)
        payload = rendered.encode("ascii")
    _publish(destination, payload)
    output_digest = file_digest(destination)
    numbering = _numbering(residues, mapping)
    provenance = {
        "converter": CONVERTER,
        "converter_version": CONVERTER_VERSION,
        "gemmi_version": gemmi.__version__,
        "coordinate_decimals": COORDINATE_DECIMALS,
        "models_in_input": len(models),
        "conformers_present": had_altloc,
        "passthrough": verbatim,
    }
    return StructureConversion(
        output_path=str(destination),
        input_sha256=input_digest,
        output_sha256=output_digest,
        input_format=fmt,
        converted=not verbatim,
        model_policy=model_policy,
        altloc_policy=altloc,
        chain_map=tuple(mapping.items()),
        numbering=numbering,
        fasta_chain_order=tuple(sorted({chain for chain, _ in sequences})),
        chain_sequences=sequences,
        atoms_in=atoms_in,
        atoms_out=atoms_out,
        atoms_dropped_by_altloc=dropped,
        provenance=provenance,
    )


def conversion_json(conversion: StructureConversion) -> str:
    """Canonical JSON text of a conversion record."""
    return json.dumps(conversion.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)

"""Structure input side of the design -> LigandMPNN handoff.

LigandMPNN reads PDB. A design adapter emits mmCIF, so `prepare_backbone` converts a CIF
backbone into the member workdir, translates the residue and chain selectors written in
author (or label) terms to the identifiers the PDB carries, re-reads the PDB against the
CIF, and writes a conversion record next to the member. A PDB backbone is used where it is
and is never parsed or rewritten.

The record (`HandoffRecord`) is a JSON document without absolute paths, so its bytes depend
only on the inputs and the stated policies. It names the source structure (role, declared
mode, file name, digest), the converted PDB digest, the numbering table with its digest, the
model, conformer, chain-map and selector policies, the selectors as given and as applied,
the verification figures and the flags that a consumer can act on. ProtRelay verifies and
reports; the consumer decides which structure to use.

The module imports gemmi and the standard library only and needs no vendor environment.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import gemmi

from protrelay.contracts import Artifact, NativeInvocation, ToolResult, file_digest
from protrelay.contracts.roles import OUTPUT_MODES

from ._positions import check_pdb_selectors, locate
from ._structure import (
    ALTLOC_POLICIES,
    CHAIN_CHARACTERS,
    COORDINATE_TOLERANCE,
    PRODY_PROTEIN,
    ResidueRecord,
    StructureConversion,
    StructureConversionError,
    _publish,
    choose_altloc,
    convert_to_pdb,
    inspect_structure,
    residue_kind,
)

RECORD_KIND = "protrelay.structure-handoff"
RECORD_VERSION = 1
RECORD_ROLE = "structure_conversion"
RECORD_NAME = "structure_conversion.json"
#: Where a mode that the caller did not declare is recorded.
UNKNOWN_MODE = "unknown"
MODES = (*OUTPUT_MODES, UNKNOWN_MODE)
CIF_SUFFIXES = (".cif", ".mmcif")
STRUCTURE_SUFFIXES = (".pdb", *CIF_SUFFIXES)
SELECTOR_SCHEMES = ("auth", "label")
#: Keys of the `structure` specification mapping.
_STRUCTURE_KEYS = {"model", "altloc", "chain_map", "selectors"}
_ORIGIN_KEYS = {"role", "tool", "kind", "declared_mode", "mode", "sha256"}
#: The atom counts a verification compares between the source and the PDB.
ATOM_CATEGORIES = (
    "hydrogen",
    "ligand_heavy",
    "metal",
    "nucleic_heavy",
    "protein_heavy",
    "water",
)
_SELECTOR_TEXT = re.compile(r"(-?[0-9]+)([A-Za-z]?)")
_STANDARD = frozenset(
    ("ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE")
    + ("LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL")
)


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value: Any) -> str:
    return hashlib.sha256(_json(value).encode("ascii")).hexdigest()


def _is_cif(path: Path) -> bool:
    return path.suffix.lower() in CIF_SUFFIXES


def check_suffix(path: Path) -> None:
    if path.suffix.lower() in STRUCTURE_SUFFIXES:
        return
    message = (
        f"LigandMPNN requires a supplied PDB or mmCIF backbone ({', '.join(STRUCTURE_SUFFIXES)}), "
        f"not {path.name!r}"
    )
    if re.fullmatch(r"[0-9a-f]{64}", path.name):
        message += (
            "; a stored checkpoint object (objects/<sha256>) has no suffix. Obtain a suffixed "
            "view of it with read_checkpoint(directory, views=...) or view_result(...) from "
            "protrelay.pipeline and hand over the view"
        )
    raise ValueError(message)


# -- the caller's statements about the structure ------------------------------------------


def normalize_origin(value: Any, digest: str) -> dict[str, Any]:
    """The origin of the backbone as the record states it, checked against the file digest.

    `value` is the optional `backbone_origin` specification mapping (`role`, `tool`, `kind`,
    `declared_mode`, `mode`, `sha256`). `mode` is the effective mode of the file and
    `declared_mode` the mode its role declares; they differ for a BoltzGen backbone that no
    residue replaced. Both default to `unknown`, which is recorded as such.
    """
    if value is None:
        value = {}
    if not isinstance(value, dict) or set(value) - _ORIGIN_KEYS:
        raise ValueError(f"backbone_origin takes only {sorted(_ORIGIN_KEYS)}")
    mode = value.get("mode", UNKNOWN_MODE)
    declared = value.get("declared_mode", mode)
    for item in (mode, declared):
        if item not in MODES:
            raise ValueError(f"Unknown backbone mode {item!r}; expected one of {MODES}")
    if value.get("kind", "structure") != "structure":
        raise ValueError("backbone_origin names a file that is not a structure")
    for key in ("role", "tool"):
        if value.get(key) is not None and not isinstance(value[key], str):
            raise ValueError(f"backbone_origin {key} must be a string")
    if value.get("sha256", digest) != digest:
        raise ValueError(
            f"backbone_origin digest {value['sha256']} differs from the backbone file {digest}"
        )
    return {
        "role": value.get("role"),
        "tool": value.get("tool"),
        "declared_mode": declared,
        "mode": mode,
    }


def check_modes(spec: dict, origin: dict[str, Any]) -> None:
    """Refuse a backbone whose effective mode the consumer did not accept."""
    allowed = spec.get("backbone_modes")
    if allowed is None:
        return
    if (
        not isinstance(allowed, (list, tuple))
        or not allowed
        or any(item not in MODES for item in allowed)
    ):
        raise ValueError(f"backbone_modes lists modes of {MODES}")
    if origin["mode"] not in allowed:
        raise ValueError(
            f"Backbone of role {origin['role']!r} has mode {origin['mode']!r}; "
            f"this step accepts {sorted(allowed)}"
        )


def _structure_options(spec: dict) -> dict[str, Any]:
    options = spec.get("structure", {})
    if not isinstance(options, dict) or set(options) - _STRUCTURE_KEYS:
        raise ValueError(f"structure takes only {sorted(_STRUCTURE_KEYS)}")
    return options


# -- the record -------------------------------------------------------------------------------


@dataclass(frozen=True)
class HandoffRecord:
    """A conversion record: its provenance, policies, selectors and verification figures.

    `source` and `output` carry names and digests, `policies` what was chosen and whether
    the caller chose it, `selectors` every selector as given and as applied, `verification`
    the figures of the re-read, `flags` the observations a consumer may act on and
    `conversion` the `StructureConversion` with the numbering table.
    """

    source: dict[str, Any]
    output: dict[str, Any]
    policies: dict[str, Any]
    selectors: dict[str, Any]
    verification: dict[str, Any]
    flags: tuple[str, ...]
    conversion: StructureConversion
    numbering_sha256: str

    @cached_property
    def sha256(self) -> str:
        """Digest of the record's JSON text, as of its file."""
        return hashlib.sha256(self.text().encode("ascii")).hexdigest()

    def to_pdb_selector(self, selector: str, *, scheme: str | None = None) -> str:
        return self.conversion.to_pdb_selector(
            selector, scheme=scheme or self.policies["selectors"]
        )

    def summary(self) -> dict[str, Any]:
        """The digests and the source statement that a result's metadata carries."""
        return {
            "source_role": self.source["role"],
            "source_mode": self.source["mode"],
            "source_sha256": self.source["sha256"],
            "output_sha256": self.output["sha256"],
            "numbering_sha256": self.numbering_sha256,
            "record_sha256": self.sha256,
        }

    def to_dict(self) -> dict[str, Any]:
        conversion = self.conversion.to_dict()
        conversion["output_path"] = self.output["file"]
        return {
            "kind": RECORD_KIND,
            "schema_version": RECORD_VERSION,
            "source": self.source,
            "output": self.output,
            "policies": self.policies,
            "numbering_sha256": self.numbering_sha256,
            "selectors": self.selectors,
            "verification": self.verification,
            "flags": list(self.flags),
            "conversion": conversion,
        }

    def text(self) -> str:
        return _json(self.to_dict())

    @classmethod
    def from_dict(cls, data: Any) -> HandoffRecord:
        """The record of `to_dict`; any other document raises `ValueError`."""
        if (
            not isinstance(data, dict)
            or data.get("kind") != RECORD_KIND
            or type(data.get("schema_version")) is not int
            or data["schema_version"] != RECORD_VERSION
        ):
            raise ValueError("Not a structure handoff record of schema version 1")
        try:
            return cls._read(data)
        except (KeyError, TypeError, AttributeError, RecursionError) as error:
            raise ValueError(f"Malformed structure handoff record: {error!r}") from None

    @classmethod
    def _read(cls, data: dict) -> HandoffRecord:
        conversion = StructureConversion.from_dict(data["conversion"])
        if _digest(data["conversion"]["numbering"]) != data["numbering_sha256"]:
            raise ValueError("The numbering table does not match its recorded digest")
        source, output, policies = data["source"], data["output"], data["policies"]
        flags = data["flags"]
        if not all(isinstance(part, dict) for part in (source, output, policies)) or not (
            isinstance(flags, list) and all(isinstance(flag, str) for flag in flags)
        ):
            raise ValueError("The record's source, output, policies and flags are malformed")
        if (
            conversion.output_sha256 != output["sha256"]
            or conversion.input_sha256 != source["sha256"]
        ):
            raise ValueError("The conversion digests differ from the record's source and output")
        for key in ("mode", "declared_mode"):
            if source[key] not in MODES:
                raise ValueError(f"The record's source {key} {source[key]!r} is not a mode")
        for key in ("role", "tool"):
            if source[key] is not None and not isinstance(source[key], str):
                raise ValueError(f"The record's source {key} must be text or null")
        if not all(isinstance(policies[key], dict) for key in ("model", "altloc")):
            raise ValueError("The record's model and altloc policies are malformed")
        for part in (data["selectors"], data["verification"]):
            if not isinstance(part, dict):
                raise ValueError(  # noqa: TRY004
                    "The record's selectors and verification are malformed"
                )
        if not all("value" in policies[key] for key in ("model", "altloc")) or (
            "selectors" not in policies
        ):
            raise ValueError("The record's policies lack a value")
        return cls(
            source,
            output,
            policies,
            data["selectors"],
            data["verification"],
            tuple(flags),
            conversion,
            data["numbering_sha256"],
        )


def read_conversion(source: Any) -> HandoffRecord:
    """The conversion record of a prepared invocation, a collected result, an artifact or a file.

    A call with a PDB backbone has no conversion and raises `ValueError`. The file is
    verified against the digest the invocation or artifact states.
    """
    if isinstance(source, NativeInvocation):
        entry = source.settings.get("structure_conversion")
        if entry is None:
            raise ValueError("The invocation has no structure conversion (PDB backbone)")
        path = Path(entry["sidecar"])
        if file_digest(path) != entry["sha256"]:
            raise ValueError("The structure conversion record changed after preparation")
    elif isinstance(source, ToolResult):
        matches = [a for a in source.artifacts if a.role == RECORD_ROLE]
        if len(matches) != 1:
            raise ValueError("The result has no structure conversion record")
        path = matches[0].verify()
    elif isinstance(source, Artifact):
        path = source.verify()
    else:
        path = Path(source)
    try:
        data = json.loads(path.read_text(encoding="ascii"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, RecursionError) as error:
        raise ValueError(f"Unreadable structure handoff record: {error}") from None
    return HandoffRecord.from_dict(data)


# -- verification against the source ------------------------------------------------------


def _category(name: str, hetero: bool, atoms: list[tuple[str, str]]) -> str:
    heavy = [a for a in atoms if a[1] not in ("H", "D")]
    kind = residue_kind(name, hetero, (a[0] for a in atoms))
    if kind == "water":
        return "water"
    if kind == "protein":
        return "protein_heavy"
    if kind == "nucleic":
        return "nucleic_heavy"
    if len(heavy) == 1 and gemmi.Element(heavy[0][1]).is_metal:
        return "metal"
    return "ligand_heavy"


def _atom_counts(name: str, hetero: bool, atoms: list[tuple[str, str]]) -> Counter:
    heavy = [a for a in atoms if a[1] not in ("H", "D")]
    counts: Counter = Counter()
    counts["hydrogen"] += len(atoms) - len(heavy)
    counts[_category(name, hetero, atoms)] += len(heavy)
    return counts


def _residue_key(residue) -> tuple[int, str]:
    return residue.seqid.num, residue.seqid.icode.strip()


def _locate(model, given: str, scheme: str):
    """Find the source residue a selector names directly in the structure."""
    if scheme == "label":
        asym, _, seq = given.rpartition(":")
        if not asym or not seq.isdigit():
            raise StructureConversionError(f"Label selector needs asym:seq, got {given!r}")
        found = [
            (chain.name, r)
            for chain in model
            for r in chain
            if r.subchain == asym and r.label_seq == int(seq)
        ]
    else:
        names = {chain.name for chain in model}
        if ":" in given:
            chain_name, _, rest = given.rpartition(":")
            options = [(chain_name, rest)]
        else:
            options = [
                (name, given[len(name) :])
                for name in names
                if given.startswith(name) and _SELECTOR_TEXT.fullmatch(given[len(name) :])
            ]
        options = [o for o in options if o[0] in names and _SELECTOR_TEXT.fullmatch(o[1])]
        if len(options) != 1:
            raise StructureConversionError(
                f"Selector {given!r} is ambiguous or names no chain of the source"
            )
        chain_name, rest = options[0]
        number, icode = _SELECTOR_TEXT.fullmatch(rest).groups()
        found = [
            (chain.name, r)
            for chain in model
            if chain.name == chain_name
            for r in chain
            if _residue_key(r) == (int(number), icode)
        ]
    if not found:
        raise StructureConversionError(f"Residue {given!r} is not in the source structure")
    if len({r.name for _, r in found}) != 1 or len({c for c, _ in found}) != 1:
        raise StructureConversionError(f"Residue {given!r} names several residues in the source")
    return found


def _chosen_conformer(residues, policy: str) -> str:
    """The alternate location the conformer policy keeps for the residues of one identity.

    The rule is `choose_altloc`, the one the converter applies; `"\0"` when no atom has one.
    """
    occupancies: dict[str, list[float]] = {}
    for residue in residues:
        for atom in residue:
            if atom.altloc != "\0":
                occupancies.setdefault(atom.altloc, []).append(atom.occ)
    return choose_altloc(occupancies, policy) or "\0"


def _source_atoms(
    residues, chosen: str | None = None
) -> dict[str, list[tuple[str, tuple[float, float, float]]]]:
    """Atoms by name; with `chosen`, only the atoms without an alternate location and those of it."""
    atoms: dict[str, list] = {}
    for residue in residues:
        for atom in residue:
            if chosen is not None and atom.altloc not in ("\0", chosen):
                continue
            atoms.setdefault(atom.name, []).append(
                (atom.element.name, (atom.pos.x, atom.pos.y, atom.pos.z))
            )
    return atoms


def verify_conversion(
    source: Path | str,
    conversion: StructureConversion,
    *,
    model: int,
    selections: list[tuple[str, str, ResidueRecord]],
) -> dict[str, Any]:
    """Re-read the published PDB and compare it with the source structure.

    Every row of the numbering table must name the same residue (chain translated, author
    number and insertion code unchanged, same residue name), carry the same atoms (names and
    elements) and place each of them within `COORDINATE_TOLERANCE` of the source atom of the
    conformer the recorded `altloc_policy` selects (half the PDB coordinate grid). The chain
    map must send each row's author chain to its PDB chain. The atoms of each category
    (protein heavy atoms, ligand heavy atoms, metal ions, water, hydrogens) must add up to
    the same count in the source and in the PDB. Each selector in `selections` (`given` text, scheme and resolved row) is
    located again directly in the source structure and must land on the residue the PDB
    selector reads, with the same residue name. Raises
    `StructureConversionError` on the first difference and returns the figures otherwise.
    """
    original = gemmi.read_structure(str(source), format=gemmi.CoorFormat.Mmcif)
    published = gemmi.read_structure(conversion.output_path)
    if len(published) != 1:
        raise StructureConversionError("The converted PDB has an unexpected number of models")
    source_model, pdb_model = original[model - 1], published[0]
    in_source: dict[tuple[str, int, str], list] = {}
    for chain in source_model:
        for residue in chain:
            in_source.setdefault((chain.name, *_residue_key(residue)), []).append(residue)
    in_pdb: dict[tuple[str, int, str], Any] = {}
    for chain in pdb_model:
        for residue in chain:
            key = (chain.name, *_residue_key(residue))
            if key in in_pdb:
                raise StructureConversionError(f"The converted PDB repeats residue {key}")
            in_pdb[key] = residue
    if not len(conversion.numbering) == len(in_source) == len(in_pdb):
        raise StructureConversionError(
            f"Residue count differs: {len(in_source)} in the source, "
            f"{len(conversion.numbering)} in the numbering table, {len(in_pdb)} in the PDB"
        )
    counts = {"source": Counter(), "pdb": Counter()}
    shift = 0.0
    hetero = []
    for row in conversion.numbering:
        where = f"{row.auth_chain!r} {row.auth_number}{row.auth_icode} {row.residue_name}"
        group = [
            r
            for r in in_source.get((row.auth_chain, row.auth_number, row.auth_icode), [])
            if r.name == row.residue_name
        ]
        read = in_pdb.get((row.pdb_chain, row.pdb_number, row.pdb_icode))
        if not group or read is None or read.name != row.residue_name:
            raise StructureConversionError(f"Residue {where} is not the same in the PDB")
        if (row.pdb_number, row.pdb_icode) != (row.auth_number, row.auth_icode):
            raise StructureConversionError(f"Residue {where} was renumbered")
        key = (row.auth_chain, row.auth_number, row.auth_icode)
        if conversion.forward_chains.get(row.auth_chain) != row.pdb_chain:
            raise StructureConversionError(
                f"Residue {where} sits in PDB chain {row.pdb_chain!r} but the chain map "
                f"sends {row.auth_chain!r} to {conversion.forward_chains.get(row.auth_chain)!r}"
            )
        chosen = _chosen_conformer(in_source[key], conversion.altloc_policy)
        wanted = _source_atoms(group, chosen)
        names = [atom.name for atom in read]
        if len(names) != len(set(names)) or set(names) != set(wanted):
            raise StructureConversionError(f"Atoms of residue {where} differ in the PDB")
        for atom in read:
            best = None
            for element, xyz in wanted[atom.name]:
                if element != atom.element.name:
                    continue
                moved = max(abs(a - b) for a, b in zip(xyz, (atom.pos.x, atom.pos.y, atom.pos.z)))
                best = moved if best is None else min(best, moved)
            if best is None or best > COORDINATE_TOLERANCE:
                raise StructureConversionError(
                    f"Atom {atom.name} of residue {where} is not within the PDB precision of "
                    f"the conformer the {conversion.altloc_policy!r} policy selects"
                )
            shift = max(shift, best)
        pairs = {a.name: a.element.name for a in read}
        hetero_flag = read.het_flag == "H"
        counts["source"] += _atom_counts(
            row.residue_name, group[0].het_flag == "H", [(n, wanted[n][0][0]) for n in wanted]
        )
        counts["pdb"] += _atom_counts(row.residue_name, hetero_flag, list(pairs.items()))
        if row.kind in ("hetero", "nucleic"):
            hetero.append(
                {
                    "auth": f"{row.auth_chain}:{row.auth_number}{row.auth_icode}",
                    "name": row.residue_name,
                    "atoms": len(names),
                    "category": _category(row.residue_name, hetero_flag, list(pairs.items())),
                }
            )
    if counts["source"] != counts["pdb"]:
        raise StructureConversionError(
            f"Atom selection differs: {dict(counts['source'])} in the source, "
            f"{dict(counts['pdb'])} in the PDB"
        )
    for given, scheme, row in selections:
        located = _locate(source_model, given, scheme)
        chain_name, first = located[0]
        number, icode = _residue_key(first)
        read = in_pdb.get((row.pdb_chain, row.pdb_number, row.pdb_icode))
        if (
            conversion.forward_chains.get(chain_name) != row.pdb_chain
            or (number, icode) != (row.pdb_number, row.pdb_icode)
            or read is None
            or read.name != first.name
            or first.name != row.residue_name
        ):
            raise StructureConversionError(
                f"Selector {given!r} does not name the same residue in the CIF and the PDB"
            )
    return {
        "residues": len(conversion.numbering),
        "selectors": len(selections),
        "coordinate_tolerance": COORDINATE_TOLERANCE,
        "max_coordinate_shift": round(shift, 6),
        "atoms": {side: {k: counts[side][k] for k in ATOM_CATEGORIES} for side in counts},
        "hetero": hetero,
    }


# -- preparing a backbone -----------------------------------------------------------------------


@dataclass(frozen=True)
class PreparedBackbone:
    """The file LigandMPNN reads and the chain and residue selectors in its terms.

    `settings` holds the entry that a CIF call adds to the invocation settings (empty for a
    PDB call).
    """

    path: Path
    chains: list[str]
    fixed: list[str]
    redesigned: list[str]
    settings: dict[str, Any]


def _selectors(
    conversion: StructureConversion, items: list[str], scheme: str
) -> tuple[list[str], list[tuple[str, str, ResidueRecord]], list[dict[str, Any]]]:
    pdb: list[str] = []
    resolved: list[tuple[str, str, ResidueRecord]] = []
    listed: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, str):
            raise ValueError(f"Residue selector {item!r} is not text")  # noqa: TRY004
        row = conversion.residue(item, scheme=scheme)
        if row.kind != "protein":
            raise ValueError(
                f"Selector {item!r} names {row.residue_name} ({row.kind}), not a protein residue"
            )
        if not re.fullmatch(r"[A-Za-z]?", row.pdb_icode):
            raise ValueError(
                f"Selector {item!r} names a residue with insertion code {row.pdb_icode!r}; "
                "a LigandMPNN selector carries a letter or none"
            )
        text = f"{row.pdb_chain}{row.pdb_number}{row.pdb_icode}"
        if text in pdb:
            raise ValueError(f"Residue {item!r} ({text}) is selected twice")
        pdb.append(text)
        resolved.append((item, scheme, row))
        listed.append(
            {
                "given": item,
                "pdb": text,
                "residue_name": row.residue_name,
                "auth": f"{row.auth_chain}:{row.auth_number}{row.auth_icode}",
                "label": (
                    None
                    if row.label_asym_id is None or row.label_seq_id is None
                    else f"{row.label_asym_id}:{row.label_seq_id}"
                ),
            }
        )
    return pdb, resolved, listed


def _chains(conversion: StructureConversion, chains: list[str], scheme: str) -> list[str]:
    out = conversion.pdb_chains(chains, scheme=scheme)
    if len(set(chains)) != len(chains):
        raise ValueError("A chain is listed twice in chains_to_design")
    protein = {r.pdb_chain for r in conversion.numbering if r.kind == "protein"}
    labeled = {r.label_asym_id for r in conversion.numbering if r.kind == "protein"}
    for chain, pdb in zip(chains, out, strict=True):
        if pdb not in protein or (scheme == "label" and chain not in labeled):
            raise ValueError(f"Chain {chain!r} has no protein residues to design")
    return out


def _widened(
    conversion: StructureConversion,
    chains: list[str],
    pdb_chains: list[str],
    scheme: str,
    fixed: list[tuple[str, str, ResidueRecord]],
    redesigned: list[tuple[str, str, ResidueRecord]],
) -> list[ResidueRecord]:
    """The protein residues the native request would design that the caller did not authorize.

    The native selector grammar designs a residue when its PDB chain is in `chains_to_design`
    and, if `redesigned_residues` is given, it is listed there, or, if `fixed_residues` is
    given, it is not listed. The caller authorized the residues of the chains it named in
    `scheme` terms (author chains or label asym IDs) that survive the same two lists. A label
    chain that is a part of an author chain makes the first set larger than the second.
    """
    named = set(chains)
    native = set(pdb_chains)
    held = {(row.auth_chain, row.auth_number, row.auth_icode) for _, _, row in fixed}
    chosen = {(row.auth_chain, row.auth_number, row.auth_icode) for _, _, row in redesigned}
    widened = []
    for row in conversion.numbering:
        key = (row.auth_chain, row.auth_number, row.auth_icode)
        designed = key in chosen if chosen else key not in held
        if row.kind != "protein" or row.pdb_chain not in native or not designed:
            continue
        if (row.label_asym_id if scheme == "label" else row.auth_chain) not in named:
            widened.append(row)
    return widened


def _restrict(
    conversion: StructureConversion,
    chains: list[str],
    pdb_chains: list[str],
    scheme: str,
    fixed: list[tuple[str, str, ResidueRecord]],
    redesigned: list[tuple[str, str, ResidueRecord]],
) -> tuple[list[str], list[dict[str, Any]]]:
    """Native selectors that remove every residue the caller did not authorize, or an error.

    Residues outside the named label chains that share a PDB chain with them are listed as
    fixed (the selector the grammar offers for that); with `redesigned_residues` the
    grammar cannot do that, so the call is refused naming the residues.
    """
    extra = _widened(conversion, chains, pdb_chains, scheme, fixed, redesigned)
    if not extra:
        return [], []
    names = [f"{r.pdb_chain}{r.pdb_number}{r.pdb_icode}" for r in extra]
    others = sorted({r.label_asym_id or "?" for r in extra})
    where = (
        f"Label chain(s) {sorted(set(chains))} share PDB chain(s) {sorted(set(pdb_chains))} "
        f"with label chain(s) {others}, so the native request would also design"
    )
    shown = ", ".join(names[:10]) + (f" and {len(names) - 10} more" if len(names) > 10 else "")
    if redesigned:
        raise ValueError(
            f"{where} {shown}, and redesigned_residues cannot exclude residues of a designed "
            "chain: name those label chains in chains_to_design or drop their redesigned_residues"
        )
    unwritable = [
        name
        for name, row in zip(names, extra, strict=True)
        if not re.fullmatch(r"[A-Za-z]?", row.pdb_icode)
    ]
    if unwritable:
        raise ValueError(
            f"{where} {shown}, and the insertion code of {unwritable[0]} cannot be written as a "
            "fixed_residues selector"
        )
    listed = [
        {
            "pdb": name,
            "residue_name": row.residue_name,
            "auth": f"{row.auth_chain}:{row.auth_number}{row.auth_icode}",
            "label": (
                None
                if row.label_asym_id is None or row.label_seq_id is None
                else f"{row.label_asym_id}:{row.label_seq_id}"
            ),
        }
        for name, row in zip(names, extra, strict=True)
    ]
    return names, listed


def _flags(origin: dict[str, Any], conversion: StructureConversion, published) -> list[str]:
    flags = []
    if origin["mode"] == "placeholder":
        flags.append("placeholder_backbone")
    elif origin["mode"] == "folded":
        flags.append("predicted_backbone")
    elif origin["mode"] == UNKNOWN_MODE:
        flags.append("unknown_mode")
    nonstandard = Counter(
        r.residue_name
        for r in conversion.numbering
        if r.kind == "protein" and r.residue_name not in _STANDARD
    )
    flags += [f"nonstandard_protein_residue:{n}={c}" for n, c in sorted(nonstandard.items())]
    unread = Counter(
        residue.name
        for chain in published[0]
        for residue in chain
        if residue.het_flag == "A"
        and residue.name not in PRODY_PROTEIN
        and gemmi.find_tabulated_residue(residue.name).is_amino_acid()
    )
    flags += [f"polymer_residue_not_protein:{n}={c}" for n, c in sorted(unread.items())]
    unrecognized = Counter(
        residue.name
        for chain in published[0]
        for residue in chain
        if residue.het_flag == "A" and not gemmi.find_tabulated_residue(residue.name).found()
    )
    flags += [f"unrecognized_polymer_residue:{n}={c}" for n, c in sorted(unrecognized.items())]
    return flags


def _convert(
    backbone: Path,
    directory: Path,
    spec: dict,
    origin: dict[str, Any],
    chains: list[str],
    fixed: list[str],
    redesigned: list[str],
) -> PreparedBackbone:
    options = _structure_options(spec)
    inspection = inspect_structure(backbone)
    model = options.get("model")
    if model is not None and (type(model) is not int or not 1 <= model <= inspection.models):
        raise ValueError(
            f"structure.model {model!r} is not a model of the {inspection.models} in the file"
        )
    if model is None:
        if inspection.models > 1:
            raise ValueError(
                f"The structure has {inspection.models} models; set structure.model explicitly"
            )
        model = 1
    altloc = options.get("altloc")
    if altloc is not None and altloc not in ALTLOC_POLICIES:
        raise ValueError(f"structure.altloc must be one of {ALTLOC_POLICIES}")
    if altloc is None:
        if inspection.conformers:
            raise ValueError(
                "The structure has alternate locations; set structure.altloc to one of "
                f"{ALTLOC_POLICIES}"
            )
        altloc = ALTLOC_POLICIES[0]
    scheme = options.get("selectors", "auth")
    if scheme not in SELECTOR_SCHEMES:
        raise ValueError(f"structure.selectors must be one of {SELECTOR_SCHEMES}")
    chain_map = options.get("chain_map", {})
    if not isinstance(chain_map, dict) or any(
        not isinstance(k, str) or not isinstance(v, str) for k, v in chain_map.items()
    ):
        raise ValueError("structure.chain_map maps source chain IDs to PDB chain IDs")
    present = inspection.chains_by_model[model - 1]
    if len(present) > len(CHAIN_CHARACTERS):
        raise ValueError(
            f"{len(present)} chains exceed the {len(CHAIN_CHARACTERS)} single-character "
            "chain IDs of a PDB file; split the structure"
        )
    unusable = [c for c in present if not (len(c) == 1 and c in CHAIN_CHARACTERS)]
    missing = [c for c in unusable if c not in chain_map]
    if missing:
        raise ValueError(
            f"Chains {missing} cannot be PDB chain IDs; give each a single letter or digit "
            "in structure.chain_map"
        )
    stem = backbone.name[: -len(backbone.suffix)]
    destination = directory / "backbone" / f"{stem}.pdb"
    existed = destination.exists()
    conversion = convert_to_pdb(
        backbone, destination, model=model, altloc=altloc, chain_map=chain_map or None
    )
    try:
        pdb_chains = _chains(conversion, chains, scheme)
        fixed_pdb, fixed_rows, fixed_listed = _selectors(conversion, fixed, scheme)
        designed_pdb, designed_rows, designed_listed = _selectors(conversion, redesigned, scheme)
        added_pdb, added_listed = _restrict(
            conversion, chains, pdb_chains, scheme, fixed_rows, designed_rows
        )
        if fixed_pdb or designed_pdb or added_pdb:
            try:
                locate(
                    conversion.numbering,
                    conversion.chain_sequences,
                    pdb_chains,
                    fixed_pdb + added_pdb,
                    designed_pdb,
                )
            except ValueError as error:
                raise ValueError(
                    f"Residue selectors cannot be checked in the draws: {error}"
                ) from None
        verification = verify_conversion(
            backbone, conversion, model=model, selections=fixed_rows + designed_rows
        )
    except ValueError:
        if not existed:
            destination.unlink(missing_ok=True)
        raise
    flags = _flags(origin, conversion, gemmi.read_structure(conversion.output_path))
    record = HandoffRecord(
        source={
            **origin,
            "file": backbone.name,
            "format": conversion.input_format,
            "sha256": conversion.input_sha256,
        },
        output={"file": destination.name, "sha256": conversion.output_sha256},
        policies={
            "model": {
                "value": model,
                "explicit": options.get("model") is not None,
                "models_in_input": inspection.models,
            },
            "altloc": {
                "value": altloc,
                "explicit": options.get("altloc") is not None,
                "conformers_present": inspection.conformers,
            },
            "chain_map": {
                "explicit": dict(sorted(chain_map.items())),
                "applied": [list(pair) for pair in conversion.chain_map],
            },
            "selectors": scheme,
        },
        selectors={
            "chains_to_design": [
                {"given": given, "pdb": pdb} for given, pdb in zip(chains, pdb_chains, strict=True)
            ],
            "fixed_residues": fixed_listed,
            "redesigned_residues": designed_listed,
            **({"added_fixed_residues": added_listed} if added_listed else {}),
        },
        verification=verification,
        flags=tuple(flags),
        conversion=conversion,
        numbering_sha256=_digest(conversion.to_dict()["numbering"]),
    )
    sidecar = directory / RECORD_NAME
    _publish(sidecar, record.text().encode("ascii"))
    return PreparedBackbone(
        destination,
        pdb_chains,
        fixed_pdb + added_pdb,
        designed_pdb,
        {"structure_conversion": {"sidecar": str(sidecar), "sha256": file_digest(sidecar)}},
    )


def prepare_backbone(
    spec: dict,
    backbone: Path,
    directory: Path,
    chains: list[str],
    fixed: list[str],
    redesigned: list[str],
) -> PreparedBackbone:
    """The PDB LigandMPNN reads for `backbone` and the selectors in its terms.

    A PDB backbone is returned as it is with the selectors unchanged; when it states residue
    selectors the file is read, not changed, and a call whose selectors cannot be placed on the
    residues LigandMPNN reads is refused (`check_pdb_selectors`). A CIF backbone is
    converted into `directory` under the `structure` policies of `spec`, its selectors are
    translated (`structure.selectors` names the author or label scheme) and the conversion
    record is written to `directory`. `backbone_origin` states what the file is and
    `backbone_modes` the modes this call accepts; a PDB backbone may carry both.
    """
    wanted = spec.get("backbone_origin")
    cif = _is_cif(backbone)
    origin = normalize_origin(wanted, file_digest(backbone) if cif or wanted else "")
    check_modes(spec, origin)
    if not cif:
        if "structure" in spec:
            raise ValueError("The structure conversion parameters apply to an mmCIF backbone only")
        if fixed or redesigned:
            check_pdb_selectors(backbone, chains, fixed, redesigned)
        return PreparedBackbone(backbone, chains, fixed, redesigned, {})
    return _convert(backbone, directory, spec, origin, chains, fixed, redesigned)


def recorded_artifact(invocation: NativeInvocation) -> Artifact | None:
    """The record of a CIF call as an artifact of role `structure_conversion`, or None."""
    entry = invocation.settings.get("structure_conversion")
    if entry is None:
        return None
    path = Path(entry["sidecar"])
    if file_digest(path) != entry["sha256"]:
        raise ValueError("The structure conversion record changed after preparation")
    return Artifact.from_path("structure_conversion", path)

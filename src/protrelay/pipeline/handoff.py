"""Hand a selected design structure to LigandMPNN and trace what the handed file is.

A design adapter emits `backbone` as a raw native structure (RFD4, BindCraft2), as the raw
native structure itself (BoltzGen when no residue needed a placeholder) or as a derived
placeholder (BoltzGen and PXDesign when residues were replaced), and keeps the raw native
structure under `native_structure`. `select_artifact` names which one a caller means.
`backbone_input` turns that selection into the specification entries LigandMPNN `prepare`
reads (`backbone` and `backbone_origin`), so that the conversion record states the role,
the declared and effective mode and the digest of what was handed over.

`read_placeholder_receipt` reads the placeholder receipt of the producers that write one
and verifies the digests it names. `structure_lineage` joins a design result with the
conversion record of a LigandMPNN call: raw native, placeholder and converted PDB, their
digests and the operations between them, and says what evidence backs them: the digests
a frozen result and record state, or those digests re-checked against the files as they are
now. ProtRelay verifies and reports; the consumer decides which structure a step uses.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from protrelay.contracts import Artifact, ToolResult, file_digest
from protrelay.contracts.roles import OUTPUT_MODES

from .selection import Selected, select_artifact

if TYPE_CHECKING:
    from protrelay.tools.sequence.ligandmpnn import HandoffRecord

#: The modes a structure can carry; `unknown` marks a structure whose producer is not declared.
MODES = (*OUTPUT_MODES, "unknown")

#: What backs the digests of a `StructureLineage`: the result and record as they were written
#: (`frozen_receipt`), every file the lineage names, the converted PDB included, compared with
#: its digest now (`current_file_verified`), or only some of them (`partial_file_verified`, the
#: files listed in `verified`).
EVIDENCE = ("frozen_receipt", "current_file_verified", "partial_file_verified")

#: Producers whose placeholder receipt (`placeholder.json`, schema version 1) a reader knows,
#: keyed by the receipt's `native_format`.
PLACEHOLDER_FORMATS = {
    "boltzgen-atom14-UNK": "boltzgen",
    "pxdesign-xpb-backbone": "pxdesign",
}


def effective_mode(selected: Selected) -> str:
    """The mode of the selected file: its declared mode, unless the result says otherwise.

    A BoltzGen `backbone` is declared a placeholder; when no residue was replaced the file is
    the native file and the effective mode is `raw_native`. A role no declaration lists has
    mode `unknown`.
    """
    if selected.mode is None:
        return "unknown"
    if selected.mode == "placeholder" and not selected.is_placeholder:
        return "raw_native"
    return selected.mode


def origin_of(selected: Selected, *, tool: str | None = None) -> dict[str, Any]:
    """The `backbone_origin` mapping of a verified selection."""
    if selected.path is None:
        raise ValueError("Select the artifact with verification before handing it over")
    if selected.kind not in (None, "structure"):
        raise ValueError(f"Role {selected.role!r} is a {selected.kind}, not a structure")
    return {
        "role": selected.role,
        "tool": tool,
        "kind": "structure",
        "declared_mode": selected.mode or "unknown",
        "mode": effective_mode(selected),
        "sha256": selected.artifact.sha256,
    }


def require_modes(origin: Selected | dict[str, Any], modes: Iterable[str], *, step: str) -> None:
    """Refuse a structure whose effective mode a step does not accept."""
    allowed = sorted(set(modes))
    if any(mode not in MODES for mode in allowed):
        raise ValueError(f"Unknown structure mode in {allowed}; expected one of {MODES}")
    mode = effective_mode(origin) if isinstance(origin, Selected) else origin["mode"]
    role = origin.role if isinstance(origin, Selected) else origin["role"]
    if mode not in allowed:
        raise ValueError(
            f"{step} needs a structure of mode {allowed}; role {role!r} has mode {mode!r}"
        )


def backbone_input(
    selected: Selected, *, tool: str | None = None, modes: Iterable[str] | None = None
) -> dict[str, Any]:
    """Specification entries that hand a selected structure to LigandMPNN `prepare`.

    Merge the result into the specification: `{**backbone_input(selected), ...}`. `tool` is
    the producing execution label. `modes` lists the modes this call accepts; a selection
    of another mode raises here and `prepare` checks the list again.
    """
    origin = origin_of(selected, tool=tool)
    entries: dict[str, Any] = {"backbone": str(selected.path), "backbone_origin": origin}
    if modes is not None:
        modes = sorted(set(modes))
        require_modes(origin, modes, step="LigandMPNN")
        entries["backbone_modes"] = modes
    return entries


# -- placeholder receipts ----------------------------------------------------------------


@dataclass(frozen=True)
class PlaceholderTrace:
    """What a producer's placeholder receipt states, with its digests verified.

    `native_sha256` and `placeholder_sha256` are the digests of the raw native and of the
    placeholder structure; `replaced` and `replacement` the residue names before and after;
    `residues` the author chain and residue of every replaced residue when the receipt lists
    them. A reader never trusts the receipt alone: `verified` names the files whose bytes
    were compared with the receipt.
    """

    producer: str
    native_format: str
    native_sha256: str
    placeholder_sha256: str
    replaced: str
    replacement: str
    residues: tuple[tuple[str, str], ...]
    receipt_sha256: str
    verified: tuple[str, ...]


def _file(value: Artifact | Path | str, verify: bool = True) -> tuple[Path, str]:
    """The path and digest of a file; an `Artifact` is hashed again unless `verify` is false."""
    if isinstance(value, Artifact):
        if not verify:
            return Path(value.path), value.sha256
        try:
            path = value.verify()
        except OSError as error:
            raise ValueError(f"The file of role {value.role!r} cannot be read: {error}") from None
        return path, value.sha256
    path = Path(value)
    try:
        return path, file_digest(path)
    except OSError as error:
        raise ValueError(f"The file {path.name!r} cannot be read: {error}") from None


def read_placeholder_receipt(
    receipt: Artifact | Path | str,
    *,
    native: Artifact | Path | str | None = None,
    placeholder: Artifact | Path | str | None = None,
    verify: bool = True,
) -> PlaceholderTrace:
    """Read a BoltzGen or PXDesign `placeholder.json` and verify the digests it names.

    The producer follows from the receipt's `native_format`; an unknown format or schema
    version raises `ValueError`. When `native` or `placeholder` is given its digest must equal
    the receipt's, otherwise the receipt does not describe that file. An `Artifact` is hashed
    again against its recorded digest unless `verify` is false, which compares the receipt
    with the digests the artifacts record and reads the receipt file without hashing it;
    `PlaceholderTrace.verified` then names no file.
    """
    path, receipt_digest = _file(receipt, verify)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, RecursionError) as error:
        raise ValueError(f"Unreadable placeholder receipt: {error}") from None
    if (
        not isinstance(data, dict)
        or type(data.get("schema_version")) is not int
        or data["schema_version"] != 1
    ):
        raise ValueError("Placeholder receipt is not a version 1 document")
    native_format = data.get("native_format")
    producer = PLACEHOLDER_FORMATS.get(native_format) if isinstance(native_format, str) else None
    if producer is None:
        raise ValueError(f"Unknown placeholder receipt format {native_format!r}")
    try:
        native_digest = data["native_structure"]["sha256"]
        placeholder_digest = data["prepared_structure"]["sha256"]
        replacement = data["replacement"]
        names = (replacement["source_resname"], replacement["placeholder_resname"])
        residues = tuple(
            (row["author_chain"], row["author_residue"]) for row in data.get("residues", [])
        )
    except (KeyError, TypeError) as error:
        raise ValueError(f"Placeholder receipt lacks {error}") from None
    if not all(isinstance(v, str) for v in (native_digest, placeholder_digest, *names)) or any(
        not isinstance(v, str) for row in residues for v in row
    ):
        raise ValueError("Placeholder receipt digests, residue names and residues must be text")
    verified = []
    for label, wanted, expected in (
        ("native", native, native_digest),
        ("placeholder", placeholder, placeholder_digest),
    ):
        if wanted is None:
            continue
        if _file(wanted, verify)[1] != expected:
            raise ValueError(f"The {label} structure differs from the placeholder receipt digest")
        if verify:
            verified.append(label)
    return PlaceholderTrace(
        producer,
        data["native_format"],
        native_digest,
        placeholder_digest,
        names[0],
        names[1],
        residues,
        receipt_digest,
        tuple(verified),
    )


# -- lineage of a handed structure -----------------------------------------------------------


@dataclass(frozen=True)
class LineageStep:
    """One operation between two digests: `source_sha256` became `sha256`."""

    operation: str
    source_sha256: str
    sha256: str
    detail: str = ""


@dataclass(frozen=True)
class StructureLineage:
    """The digests and operations that connect raw native, placeholder and converted PDB.

    `source_role` and `mode` describe the structure handed to LigandMPNN. `raw_native_sha256`
    is the native file's digest when the result or its receipt provides it and `None` for a
    structure that is not native (a folded structure). `placeholder_sha256` is set exactly
    when the handed file is a placeholder. `shared_roles` lists every role of the design result
    that holds the handed file's digest. `steps` run from the raw native file to the PDB.
    `evidence` says what backs these digests, `verified` which files were hashed again
    (artifact roles, and `converted_pdb`) and found to hold the digest the result and record
    state: `current_file_verified` when every file the lineage names was, the converted PDB
    included; `partial_file_verified` when some were (the converted PDB is hashed only when
    `pdb` is given); `frozen_receipt` when only the statements were read. A digest of a file
    that `verified` does not list is a statement, not a check.
    """

    tool: str
    source_role: str
    mode: str
    declared_mode: str
    source_sha256: str
    raw_native_sha256: str | None
    placeholder_sha256: str | None
    pdb_sha256: str
    shared_roles: tuple[str, ...]
    steps: tuple[LineageStep, ...]
    flags: tuple[str, ...]
    evidence: str = "frozen_receipt"
    verified: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool": self.tool,
            "source_role": self.source_role,
            "mode": self.mode,
            "declared_mode": self.declared_mode,
            "source_sha256": self.source_sha256,
            "raw_native_sha256": self.raw_native_sha256,
            "placeholder_sha256": self.placeholder_sha256,
            "pdb_sha256": self.pdb_sha256,
            "shared_roles": list(self.shared_roles),
            "steps": [asdict(step) for step in self.steps],
            "flags": list(self.flags),
            "evidence": self.evidence,
            "verified": list(self.verified),
        }


def structure_lineage(
    result: ToolResult,
    record: HandoffRecord,
    *,
    verify: bool = True,
    pdb: Artifact | Path | str | None = None,
) -> StructureLineage:
    """Join a design result with the conversion record of a LigandMPNN call.

    The record's source must be an artifact of `result` (same role and digest) and its stated
    mode must equal what the result's declaration and metadata say; a record that names a
    placeholder as native, or the reverse, raises `ValueError`. A placeholder needs the
    producer's receipt in the result: its digests must match the native and placeholder
    files, and the lineage then runs raw native, placeholder, PDB. Nothing is inferred from
    names alone.

    With `verify` (the default) every file of the result that the lineage names (the handed
    structure and, for a placeholder, `native_structure` and the receipt) is hashed again:
    a file that changed or is missing raises `ValueError` and those roles are listed in
    `verified`. With `verify=False` the call reads the result and record as frozen
    statements and never hashes an artifact; use it for a receipt whose files are no longer
    at hand. `pdb`, the converted PDB, is checked against the record's output digest in
    either mode and listed as `converted_pdb` when given (the record does not locate the
    file). `evidence` is `current_file_verified` only when every digest of the lineage was
    checked, so with `verify` and `pdb`; `partial_file_verified` when some file was hashed
    but not all, and `frozen_receipt` when none was.
    """
    if not hasattr(record, "source") or not hasattr(record, "conversion"):
        raise ValueError("structure_lineage needs a conversion record from read_conversion")
    if not isinstance(result, ToolResult):
        raise ValueError(  # noqa: TRY004
            "structure_lineage needs the ToolResult that the record was made from"
        )
    try:
        return _lineage(result, record, verify, pdb)
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"Malformed conversion record: {error!r}") from None


def _lineage(
    result: ToolResult, record: HandoffRecord, verify: bool, pdb: Artifact | Path | str | None
) -> StructureLineage:
    source = record.source
    texts = (source["sha256"], source["mode"], source["declared_mode"], record.output["sha256"])
    if not all(isinstance(text, str) for text in texts) or not (
        source["role"] is None or isinstance(source["role"], str)
    ):
        raise ValueError("The conversion record's source and output fields must be text")
    selected = (
        select_artifact(result, role=source["role"], verify=False) if source["role"] else None
    )
    if selected is None:
        raise ValueError("The conversion record names no source role")
    if selected.artifact.sha256 != source["sha256"]:
        raise ValueError("The conversion record describes another file than the result's artifact")
    mode = effective_mode(selected)
    declared = selected.mode or "unknown"
    if mode != source["mode"] or declared != source["declared_mode"]:
        raise ValueError(
            f"The record calls role {source['role']!r} {source['mode']!r} "
            f"(declared {source['declared_mode']!r}) but the result says {mode!r} "
            f"(declared {declared!r})"
        )
    shared = tuple(a.role for a in result.artifacts if a.sha256 == source["sha256"])
    native = next((a for a in result.artifacts if a.role == "native_structure"), None)
    steps: list[LineageStep] = []
    placeholder = None
    verified: list[str] = []
    if verify:
        _file(selected.artifact)
        verified.append(selected.role)
    if mode == "placeholder":
        receipt = next((a for a in result.artifacts if a.role == "placeholder"), None)
        if receipt is None or native is None:
            raise ValueError("A placeholder needs the producer's receipt and native_structure")
        trace = read_placeholder_receipt(
            receipt, native=native, placeholder=selected.artifact, verify=verify
        )
        if verify:
            verified += [native.role, receipt.role]
        raw_native, placeholder = trace.native_sha256, trace.placeholder_sha256
        steps.append(
            LineageStep(
                "derive_placeholder",
                raw_native,
                placeholder,
                f"{trace.native_format}: {trace.replaced} -> {trace.replacement}"
                f" in {len(trace.residues)} residues",
            )
        )
    elif mode == "raw_native":
        raw_native = source["sha256"]
    else:
        raw_native = None
    steps.append(
        LineageStep(
            "convert_to_pdb",
            source["sha256"],
            record.output["sha256"],
            f"model {record.policies['model']['value']}, "
            f"altloc {record.policies['altloc']['value']}",
        )
    )
    if pdb is not None:
        if _file(pdb, verify=True)[1] != record.output["sha256"]:
            raise ValueError("The converted PDB differs from the output digest of the record")
        verified.append("converted_pdb")
    if not verified:
        evidence = "frozen_receipt"
    elif verify and pdb is not None:
        evidence = "current_file_verified"
    else:
        evidence = "partial_file_verified"
    return StructureLineage(
        result.tool,
        source["role"],
        mode,
        declared,
        source["sha256"],
        raw_native,
        placeholder,
        record.output["sha256"],
        shared,
        tuple(steps),
        tuple(record.flags),
        evidence,
        tuple(verified),
    )

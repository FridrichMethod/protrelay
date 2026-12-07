"""Convert PXDesign's documented xpb backbone placeholder for inverse folding."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gemmi

from .._products import placeholder_atoms, write_placeholder
from ._declaration import DECLARATION


def prepare_px_backbone(
    source: Path, out: Path, *, binder_length: int
) -> dict[str, Any]:
    """Copy one xpb chain as GLY without assigning a designed amino-acid sequence.

    PXDesign data/constants.py maps xpb to GLY for backbone-only processing.
    The original native file remains untouched. Only one all-xpb chain is accepted;
    every N/CA/C/O must be finite and occupied, with optional terminal OXT only.
    Subsequent generic audits still check exact target sequences and chemistry.
    """
    if type(binder_length) is not int or binder_length < 1:
        raise ValueError("PXDesign binder_length must be an explicit positive integer")
    structure = gemmi.read_structure(str(source))
    candidates = [
        chain for chain in structure[0] if any(r.name == "xpb" for r in chain)
    ]
    if len(candidates) != 1:
        raise ValueError("Expected exactly one PXDesign xpb backbone chain")
    binder = candidates[0]
    if len(binder) != binder_length or any(r.name != "xpb" for r in binder):
        raise ValueError(
            "PXDesign placeholder chain differs from requested binder length/type"
        )
    converted = []
    for index, residue in enumerate(binder):
        atoms = placeholder_atoms(residue)
        allowed = {"N", "CA", "C", "O"} | (
            {"OXT"} if index == len(binder) - 1 else set()
        )
        if not {"N", "CA", "C", "O"}.issubset(atoms) or not set(atoms).issubset(
            allowed
        ):
            raise ValueError(
                "PXDesign xpb residue has missing backbone or unexpected atoms"
            )
        for name, atom in atoms.items():
            if atom.element.name != (
                "N" if name == "N" else "O" if name.startswith("O") else "C"
            ):
                raise ValueError(
                    "PXDesign xpb backbone atom has wrong chemical element"
                )
        converted.append(
            {"author_chain": binder.name, "author_residue": str(residue.seqid)}
        )
        residue.name = "GLY"
        residue.entity_type = gemmi.EntityType.Polymer
    for entity in structure.entities:
        entity.full_sequence = [
            "GLY" if name == "xpb" else name for name in entity.full_sequence
        ]
    return write_placeholder(
        structure,
        source,
        out,
        native_format=DECLARATION.placeholder_format,
        replacement={"source_resname": "xpb", "placeholder_resname": "GLY"},
        residues=converted,
    )

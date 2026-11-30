"""Explicit canonical derivatives of free BoltzGen atom14 UNK placeholders."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gemmi
import numpy as np

from protrelay.contracts import file_digest
from .._products import derived_file, placeholder_atoms

import json


def _protein_chains(structure: gemmi.Structure) -> dict[str, list[gemmi.Residue]]:
    result = {}
    for chain in structure[0]:
        residues = [
            r for r in chain if gemmi.find_tabulated_residue(r.name).is_amino_acid()
        ]
        if residues:
            if len(residues) != len(chain):
                raise ValueError("BoltzGen protein chain contains non-protein residues")
            result[chain.name] = residues
    return result


def _binder(chains: dict, target_sequences: dict[str, str], binder_length: int) -> str:
    targets = set()
    for role, expected in target_sequences.items():
        matches = [
            name
            for name, residues in chains.items()
            if all(r.name != "UNK" for r in residues)
            and "".join(
                gemmi.find_tabulated_residue(r.name).one_letter_code for r in residues
            )
            == expected
        ]
        if len(matches) != 1 or matches[0] in targets:
            raise ValueError(f"Cannot resolve exact BoltzGen target sequence: {role}")
        targets.add(matches[0])
    remaining = set(chains) - targets
    if len(remaining) != 1:
        raise ValueError(
            "Expected exactly one BoltzGen binder chain after exact target matching"
        )
    binder = remaining.pop()
    if len(chains[binder]) != binder_length:
        raise ValueError(
            "BoltzGen placeholder binder length differs from requested arm"
        )
    return binder


def prepare_boltzgen_backbone(  # ruff: ignore[complex-structure]
    source: Path,
    out: Path,
    *,
    binder_length: int,
    target_sequences: dict[str, str],
    motif_mapping: dict[str, Any],
) -> dict[str, Any] | None:
    """Rename only free, native-design-mask UNK(N/CA/C/O/CB) residues to ALA.

    BoltzGen's pinned ``res_from_atom14`` emits UNK for undecodable placement
    counts, using those five real output atoms. ALA is only an inverse-folding
    placeholder; this conversion does not infer an amino-acid identity or repair
    geometry. No atom is removed or moved. Canonical residues and all motif
    positions keep their native identity, including non-fixed sidechains.
    """
    structure = gemmi.read_structure(str(source))
    if not any(residue.name == "UNK" for chain in structure[0] for residue in chain):
        return None
    if type(binder_length) is not int or binder_length < 1:
        raise ValueError("BoltzGen requires an explicit positive binder length")
    chains = _protein_chains(structure)
    binder_name = _binder(chains, target_sequences, binder_length)
    native_metadata = source.with_suffix(".npz")
    with np.load(native_metadata, allow_pickle=False) as arrays:
        design_mask, mol_type = arrays["design_mask"], arrays["mol_type"]
    if (
        design_mask.ndim != 1
        or mol_type.shape != design_mask.shape
        or not np.isin(design_mask, [0, 1]).all()
    ):
        raise ValueError("Malformed native BoltzGen residue design mask")
    # Native writer preserves token/chain order; ligands are atomized tokens and
    # therefore must be removed by mol_type, never by an assumed token offset.
    protein_mask = design_mask[mol_type == 0].astype(bool)
    if len(protein_mask) != sum(len(residues) for residues in chains.values()):
        raise ValueError(
            "Native design-mask protein tokens do not match output residues"
        )
    motif_positions = {
        int(row["binder_position"]) for row in motif_mapping.get("residues", [])
    }
    fixed_positions = {
        int(position): letter
        for position, letter in motif_mapping.get("fixed_positions", {}).items()
    }
    if any(
        not 1 <= position <= binder_length
        for position in motif_positions | set(fixed_positions)
    ):
        raise ValueError("BoltzGen motif position outside exact binder")
    protected = motif_positions | set(fixed_positions)
    converted, token_index = [], 0
    for chain_name, residues in chains.items():
        for position, residue in enumerate(residues, 1):
            designed = bool(protein_mask[token_index])
            token_index += 1
            if chain_name != binder_name:
                if designed or residue.name == "UNK":
                    raise ValueError(
                        "BoltzGen target residue cannot be a free UNK placeholder"
                    )
                continue
            if position in protected:
                actual = gemmi.find_tabulated_residue(residue.name).one_letter_code
                if (
                    residue.name == "UNK"
                    or designed
                    or (
                        position in fixed_positions
                        and actual != fixed_positions[position]
                    )
                ):
                    raise ValueError(
                        "BoltzGen motif identity/design mask differs from the frozen mapping"
                    )
            if residue.name != "UNK":
                continue
            if not designed or position in protected:
                raise ValueError(
                    "Only free designed BoltzGen UNK residues can be converted"
                )
            atoms = placeholder_atoms(residue)
            if set(atoms) != {"N", "CA", "C", "O", "CB"}:
                raise ValueError("BoltzGen UNK requires exactly N/CA/C/O/CB atoms")
            if any(
                atom.element.name != {"N": "N", "O": "O"}.get(name, "C")
                for name, atom in atoms.items()
            ):
                raise ValueError("BoltzGen UNK atom has the wrong chemical element")
            converted.append(
                {
                    "author_chain": chain_name,
                    "author_residue": str(residue.seqid),
                    "binder_position": position,
                    "native_design_mask": True,
                }
            )
            residue.name = "ALA"
            residue.entity_type = gemmi.EntityType.Polymer
    for entity in structure.entities:
        if "UNK" in entity.full_sequence:
            if len(entity.full_sequence) != binder_length:
                raise ValueError("Unexpected UNK in non-binder entity sequence")
            entity.full_sequence = [
                "ALA" if name == "UNK" else name for name in entity.full_sequence
            ]
    out.mkdir(parents=True, exist_ok=True)
    prepared, receipt = out / "backbone-placeholder.cif", out / "placeholder.json"
    derived_file(prepared, structure.make_mmcif_document().as_string().encode())
    record = {
        "schema_version": 1,
        "native_format": "boltzgen-atom14-UNK",
        "native_structure": {
            "sha256": file_digest(source),
            "size": source.stat().st_size,
        },
        "native_metadata": {
            "sha256": file_digest(native_metadata),
            "size": native_metadata.stat().st_size,
        },
        "prepared_structure": {
            "sha256": file_digest(prepared),
            "size": prepared.stat().st_size,
        },
        "replacement": {
            "source_resname": "UNK",
            "placeholder_resname": "ALA",
            "retained_atoms": ["N", "CA", "C", "O", "CB"],
        },
        "residues": converted,
        "protected_motif_positions": sorted(protected),
        "binder_sequence_status": "placeholder_not_designed_requires_ligandmpnn",
        "sequence_is_placeholder": True,
        "raw_bytes_preserved": True,
        "atoms_removed": 0,
        "coordinates_modified": False,
        "output_artifact_roles": {
            "native_structure": "native_structure",
            "prepared_structure": "placeholder_structure",
            "native_metadata": "boltzgen_native_metadata",
        },
    }
    derived_file(receipt, json.dumps(record, sort_keys=True, allow_nan=False).encode())
    return {
        "structure": prepared,
        "receipt": receipt,
        "metadata": record,
        "native_metadata": native_metadata,
    }

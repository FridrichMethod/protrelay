"""Heavy-atom selections, proper rigid fits and chain-pair geometry in angstroms."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import gemmi
import numpy as np

BACKBONE_ATOMS = ("N", "CA", "C", "O")


def read_structure(path: Path) -> gemmi.Structure:
    """Read one coordinate model with unique author chain IDs.

    A B factor that an mmCIF does not give is NaN; gemmi alone reads "." and "?" as 20.0.
    Write such a structure with `mmcif_document` or `pdb_text`.
    """
    structure = gemmi.read_structure(str(path))
    if len(structure) != 1:
        raise ValueError(f"Expected one model in {path}, got {len(structure)}")
    ids = [chain.name for chain in structure[0]]
    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate author chain IDs in {path}")
    if structure.input_format == gemmi.CoorFormat.Mmcif:
        _keep_missing_b_factors(structure, path)
    return structure


def _keep_missing_b_factors(structure: gemmi.Structure, path: Path) -> None:
    """Set the B factor of the atoms whose "." or "?" gemmi read as a number to NaN."""
    missing, given = set(), set()
    for block in gemmi.cif.read(str(path)):
        for row in block.find("_atom_site.", ["id", "B_iso_or_equiv"]):
            (missing if gemmi.cif.is_null(row[1]) else given).add(row[0])
    if not missing:
        return
    if missing & given or not all(token.isdigit() for token in missing):
        raise ValueError(f"A missing B factor needs a unique integer _atom_site.id: {path}")
    serials = {int(token) for token in missing}
    for model in structure:
        for chain in model:
            for residue in chain:
                for atom in residue:
                    if atom.serial in serials:
                        atom.b_iso = math.nan


def mmcif_document(structure: gemmi.Structure) -> gemmi.cif.Document:
    """`Structure.make_mmcif_document` with a missing (NaN) B factor written as "."."""
    document = structure.make_mmcif_document()
    for row in document.sole_block().find(["_atom_site.B_iso_or_equiv"]):
        if row[0].lower() == "nan":
            row[0] = "."
    return document


def pdb_text(structure: gemmi.Structure) -> str:
    """`Structure.make_pdb_string` with a missing (NaN) B factor left blank."""
    lines = structure.make_pdb_string().split("\n")
    for index, line in enumerate(lines):
        if line.startswith(("ATOM  ", "HETATM")) and line[60:66].strip().lower() == "nan":
            lines[index] = line[:60] + " " * 6 + line[66:]
    return "\n".join(lines)


def residue_key(residue: gemmi.Residue) -> str:
    """Return the author residue number and optional insertion code."""
    return f"{residue.seqid.num}{residue.seqid.icode.strip()}"


def protein_residues(chain: gemmi.Chain) -> list[gemmi.Residue]:
    """Select canonical amino acids, checking author IDs in file order."""
    residues = []
    seen = set()
    for residue in chain:
        info = gemmi.find_tabulated_residue(residue.name)
        if not info.is_amino_acid():
            if residue.name != "CA" and residue.find_atom("CA", "*") is not None:
                raise ValueError(
                    f"Unrecognized protein residue {chain.name}:{residue.seqid}"
                )
            continue
        key = residue_key(residue)
        if key in seen or info.one_letter_code not in "ACDEFGHIKLMNPQRSTVWY":
            raise ValueError(
                f"Ambiguous or noncanonical protein residue {chain.name}:{key}"
            )
        seen.add(key)
        residues.append(residue)
    return residues


def residue_sequence(residues: Sequence[gemmi.Residue]) -> str:
    """Return the sequence in the supplied order."""
    return "".join(
        gemmi.find_tabulated_residue(r.name).one_letter_code for r in residues
    )


def residue_atoms(residue: gemmi.Residue) -> dict[str, gemmi.Atom]:
    """Select unique, occupied heavy atoms in a resolved residue."""
    atoms = {}
    for atom in residue:
        if atom.is_hydrogen():
            continue
        if atom.name in atoms or atom.altloc not in {"\0", " ", ""}:
            raise ValueError(f"Duplicate or alternate atom {residue.seqid}:{atom.name}")
        if (
            not np.isfinite([atom.occ, atom.pos.x, atom.pos.y, atom.pos.z]).all()
            or atom.occ <= 0
        ):
            raise ValueError(
                f"Unoccupied or nonfinite atom {residue.seqid}:{atom.name}"
            )
        atoms[atom.name] = atom
    return atoms


def select_coordinates(
    chain: gemmi.Chain,
    residue_ids: Sequence[str | int] | None,
    atom_names: Sequence[str],
) -> np.ndarray:
    """Return (residue, atom, xyz) flattened to (N, 3) in explicit selection order."""
    residues = {residue_key(r): r for r in protein_residues(chain)}
    keys = list(residues) if residue_ids is None else [str(r) for r in residue_ids]
    if not keys or len(keys) != len(set(keys)):
        raise ValueError("Residue selection must be nonempty and unique")
    if not atom_names or len(atom_names) != len(set(atom_names)):
        raise ValueError("Atom selection must be nonempty and unique")
    points = []
    for key in keys:
        if key not in residues:
            raise ValueError(f"Missing required residue {chain.name}:{key}")
        atoms = residue_atoms(residues[key])
        for name in atom_names:
            if name not in atoms:
                raise ValueError(f"Missing required atom {chain.name}:{key}:{name}")
            points.append(atoms[name].pos.tolist())
    return np.asarray(points, dtype=float)


def coordinates(chain: gemmi.Chain, residue_ids=None, atom: str = "CA") -> np.ndarray:
    """Extract one atom per selected protein residue."""
    return select_coordinates(chain, residue_ids, (atom,))


def backbone_coordinates(chain: gemmi.Chain, selected=None) -> np.ndarray:
    """Extract N, CA, C and O in residue-major order."""
    return select_coordinates(chain, selected, BACKBONE_ATOMS)


def _xyz(values) -> np.ndarray:
    result = np.asarray(values, dtype=float)
    if (
        result.ndim != 2
        or result.shape[1] != 3
        or not len(result)
        or not np.isfinite(result).all()
    ):
        raise ValueError("Expected finite nonempty (N, 3) coordinates")
    return result


def kabsch_fit(mobile, reference) -> tuple[np.ndarray, np.ndarray]:
    """Find the proper rigid transform applied as mobile @ rotation.T + translation."""
    p, q = _xyz(mobile), _xyz(reference)
    if p.shape != q.shape:
        raise ValueError("Fit requires complete equal-length atom correspondence")
    pc, qc = p - p.mean(axis=0), q - q.mean(axis=0)
    u, _, vt = np.linalg.svd(pc.T @ qc)
    correction = np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T))])
    rotation = vt.T @ correction @ u.T
    return rotation, q.mean(axis=0) - rotation @ p.mean(axis=0)


def rmsd(p, q, *, align: bool = True) -> float:
    """Measure RMSD in angstroms on ordered, matched points."""
    p, q = _xyz(p), _xyz(q)
    if p.shape != q.shape:
        raise ValueError("RMSD requires complete equal-length atom correspondence")
    if align:
        rotation, translation = kabsch_fit(p, q)
        p = p @ rotation.T + translation
    return float(np.sqrt(np.mean(np.sum((p - q) ** 2, axis=1))))


def fitted_pose_rmsd(
    mobile_fit, reference_fit, mobile_measure, reference_measure
) -> float:
    """Fit the anchors, apply the transform to a second selection and measure its RMSD."""
    p, q = _xyz(mobile_fit), _xyz(reference_fit)
    if min(np.linalg.matrix_rank(a - a.mean(axis=0)) for a in (p, q)) < 2:
        raise ValueError(
            "Pose fit requires at least three noncollinear matched anchors"
        )
    rotation, translation = kabsch_fit(p, q)
    return rmsd(
        _xyz(mobile_measure) @ rotation.T + translation, reference_measure, align=False
    )


def _heavy_atoms(chain: gemmi.Chain, atom_names):
    points, radii, ids = [], [], []
    for residue in protein_residues(chain):
        atoms = residue_atoms(residue)
        if atom_names is not None and set(atom_names) - atoms.keys():
            raise ValueError(f"Missing selected atoms on {chain.name}:{residue.seqid}")
        for name in atoms if atom_names is None else atom_names:
            atom = atoms[name]
            points.append(atom.pos.tolist())
            radii.append(atom.element.vdw_r)
            ids.append(residue_key(residue))
    return _xyz(points), np.asarray(radii), ids


def pair_geometry(
    first, second, *, contact_cutoff=4.5, severe_overlap=1.0, atom_names=None
):
    """Measure strict heavy-atom distance contacts and positive van der Waals overlaps."""
    if not all(np.isfinite(x) and x > 0 for x in (contact_cutoff, severe_overlap)):
        raise ValueError("Geometry cutoffs must be finite and positive")
    if atom_names is not None and (
        not atom_names or len(atom_names) != len(set(atom_names))
    ):
        raise ValueError("Atom selection must be nonempty and unique")
    p, pr, pi = _heavy_atoms(first, atom_names)
    q, qr, qi = _heavy_atoms(second, atom_names)
    contacts = clashes = 0
    minimum, maximum = float("inf"), 0.0
    pairs = set()
    for start in range(0, len(p), 256):
        distance = np.linalg.norm(p[start : start + 256, None] - q[None], axis=-1)
        overlap = pr[start : start + 256, None] + qr[None] - distance
        minimum = min(minimum, float(distance.min()))
        maximum = max(maximum, float(overlap.max()))
        near = distance < contact_cutoff
        contacts += int(near.sum())
        clashes += int(np.count_nonzero(overlap > severe_overlap))
        pairs.update(
            (pi[start + i], qi[j]) for i, j in zip(*np.nonzero(near), strict=True)
        )
    return {
        "min_distance_A": minimum,
        "max_vdw_overlap_A": maximum,
        "contact_atom_pairs": contacts,
        "severe_overlap_atom_pairs": clashes,
        "contact_residue_pairs": [list(pair) for pair in sorted(pairs)],
        "contact_cutoff_A": contact_cutoff,
        "severe_overlap_cutoff_A": severe_overlap,
        "chains": [first.name, second.name],
        "atom_names": list(atom_names) if atom_names is not None else "heavy",
        "evaluator": "heavy-atom-vdw-v1",
    }

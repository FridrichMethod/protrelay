"""Common on-disk preparation and structure readback for design adapters."""

from __future__ import annotations

import json
import math
from pathlib import Path

import gemmi

from protrelay.contracts import Artifact, ToolResult, file_digest


def workspace(path):
    path = Path(path).resolve()
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise FileExistsError(f"Generation requires a fresh attempt directory: {path}")
    return path


def document(value):
    if isinstance(value, (str, Path)):
        with Path(value).open() as handle:
            return json.load(handle)
    return value


def write_json(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
    return str(path)


def path_value(value):
    if isinstance(value, dict):
        return str(Artifact(**value).verify().absolute())
    return str(Path(value).expanduser().absolute())


def seed_for(spec):
    seed = spec["seed"]
    if type(seed) is not int or not 0 < seed < 2**31:
        raise ValueError("Supply an explicit positive 31-bit native seed")
    return seed


def chains(path):
    structure = gemmi.read_structure(str(path))
    if len(structure) != 1:
        raise ValueError("Expected one structure model")
    sequences = {}
    for chain in structure[0]:
        if chain.name in sequences:
            raise ValueError(f"Duplicate chain {chain.name}")
        letters = []
        for residue in chain:
            for atom in residue:
                if not all(math.isfinite(x) for x in atom.pos):
                    raise ValueError("Nonfinite native coordinates")
            info = gemmi.find_tabulated_residue(residue.name)
            if info.is_amino_acid():
                if not len(residue):
                    raise ValueError("Empty amino acid residue")
                letters.append(info.one_letter_code)
        if letters:
            sequences[chain.name] = "".join(letters)
    if not sequences:
        raise ValueError("Native structure has no protein residues")
    return sequences


def unique_backbone(native):
    base = (
        native / "intermediate_designs"
        if (native / "intermediate_designs").is_dir()
        else native
    )
    candidates = [
        p
        for p in base.rglob("*")
        if p.is_file()
        and p.name.endswith((".cif", ".pdb", ".cif.gz"))
        and not p.name.endswith("_wounresol.cif")
    ]
    if not candidates:
        raise FileNotFoundError(f"No native design under {base}")
    if len(candidates) != 1:
        raise ValueError(f"Ambiguous native design under {base}")
    return candidates[0]


def failure(tool, member_id, error):
    state = "missing" if isinstance(error, FileNotFoundError) else "failed"
    return ToolResult(member_id, tool, state, metadata={"reason": str(error)})


def resident(tool_dir, tool, request, compatibility, engine="torch"):
    return {
        "module": str(tool_dir / f"_resident_{tool}.py"),
        "request": request,
        "engine": engine,
        "compatibility": compatibility,
    }


def placeholder_atoms(residue):
    atoms = {}
    for atom in residue:
        if (
            atom.name in atoms
            or atom.occ <= 0
            or not all(math.isfinite(x) for x in atom.pos)
        ):
            raise ValueError("Ambiguous or invalid placeholder atom")
        atoms[atom.name] = atom
    return atoms


def derived_file(path, data):
    """Converge concurrent readback on identical derived bytes."""
    import os
    import tempfile

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(data)
        tmp.flush()
        try:
            os.link(tmp.name, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise ValueError(f"Conflicting design derivative at {path}") from None
    return path


def write_placeholder(
    structure, source, out, *, native_format, replacement, residues, extra=None, roles=None
):
    """Write the placeholder structure and the receipt that binds it to the native file.

    ``extra`` adds the receipt keys only one producer writes and ``roles`` its entries of
    ``output_artifact_roles``.
    """
    out.mkdir(parents=True, exist_ok=True)
    prepared, receipt = out / "backbone-placeholder.cif", out / "placeholder.json"
    derived_file(prepared, structure.make_mmcif_document().as_string().encode())
    record = {
        "schema_version": 1,
        "native_format": native_format,
        "native_structure": {"sha256": file_digest(source), "size": source.stat().st_size},
        "prepared_structure": {"sha256": file_digest(prepared), "size": prepared.stat().st_size},
        "output_artifact_roles": {
            "native_structure": "native_structure",
            "prepared_structure": "placeholder_structure",
            **(roles or {}),
        },
        "replacement": replacement,
        "residues": residues,
        "binder_sequence_status": "placeholder_not_designed_requires_ligandmpnn",
        "sequence_is_placeholder": True,
        "raw_bytes_preserved": True,
        **(extra or {}),
    }
    derived_file(receipt, json.dumps(record, sort_keys=True, allow_nan=False).encode())
    return {"structure": prepared, "receipt": receipt}

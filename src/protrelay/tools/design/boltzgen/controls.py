"""Pinned projection support and validation of serialized coordinates."""

import json
from pathlib import Path, PurePosixPath
from typing import Any

import gemmi

from protrelay import revisions

ADAPTER_API = frozenset({1})


def registered_revision(source_sha: str | None = None) -> revisions.Revision:
    """Select the registered BoltzGen revision this adapter can serve.

    The revision is selected by its full source sha, or is the only registered revision when
    none is declared. Its guarded files must lie in the imported ``boltzgen`` package.
    """
    revision = revisions.lock("boltzgen").resolve(source_sha).require_api(ADAPTER_API)
    guarded = revision.guarded
    if guarded is None or PurePosixPath(guarded[0]).name != "boltzgen":
        raise ValueError(
            f"BoltzGen revision {revision.id} must guard files of the imported boltzgen package"
        )
    return revision


def vendor_hashes(source_sha: str | None = None) -> dict[str, str]:
    """Return the registered hashes of the BoltzGen files the controls depend on.

    Keys are relative to the imported ``boltzgen`` package directory, in the order recorded in
    the registry, because the native process compares them against
    ``Path(boltzgen.__file__).parent``.
    """
    return registered_revision(source_sha).guarded[1]


def validate_output(structure: Path, receipt: Path) -> dict[str, Any]:
    """Re-read fixed output atoms and require native serialization accuracy."""
    evidence = json.loads(receipt.read_text(encoding="utf-8"))
    observed = {}
    for chain in gemmi.read_structure(str(structure))[0]:
        for residue in chain:
            for atom in residue:
                key = (chain.name, residue.seqid.num, residue.name, atom.name)
                if key in observed:
                    raise ValueError(f"Duplicate BoltzGen output atom: {key}")
                observed[key] = atom.pos
    maximum = 0.0
    for atom in evidence["fixed_atoms"]:
        key = (atom["output_chain"], atom["residue"], atom["name"], atom["atom"])
        if key not in observed:
            raise ValueError(f"Missing fixed BoltzGen output atom: {key}")
        error = observed[key].dist(gemmi.Position(*atom["xyz"]))
        maximum = max(maximum, error)
    if maximum > 0.002:
        raise ValueError(f"BoltzGen fixed output error {maximum:.6g} A exceeds 0.002 A")
    return {
        "fixed_atoms": len(evidence["fixed_atoms"]),
        "max_fixed_atom_error_A": maximum,
    }

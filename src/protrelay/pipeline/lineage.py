"""Join native products by scientific identity, preserving explicitly named instances."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from protrelay.contracts import Artifact, Molecule, identity


def stage_inputs(artifacts: Iterable[Artifact], required_roles: Iterable[str]) -> dict[str, Path]:
    """Resolve exactly one verified input for each requested downstream role."""
    by_role: dict[str, list[Artifact]] = {}
    for artifact in artifacts:
        by_role.setdefault(artifact.role, []).append(artifact)
    paths = {}
    for role in required_roles:
        matches = by_role.get(role, ())
        if len(matches) != 1:
            raise ValueError(f"Expected one {role} artifact, found {len(matches)}")
        paths[role] = matches[0].verify()
    return paths


def prediction_id(molecule: Molecule, protocol: Mapping, inputs: Iterable[Artifact] = ()) -> str:
    """Identify a fold by its instances, protocol, and verified effective inputs.

    The caller supplies effective settings such as model, seed, dtype and MSA
    mode. Include parent coordinates only if they condition the predictor.
    """
    artifacts = []
    for artifact in inputs:
        artifact.verify()
        artifacts.append((artifact.role, artifact.sha256))
    return identity(
        {
            "schema_version": 1,
            "molecule": molecule.to_dict(),
            "protocol": dict(protocol),
            "inputs": sorted(artifacts),
        }
    )


@dataclass(frozen=True)
class Observation:
    """One registered observation, including missing values, on explicit instances."""

    role: str
    instances: tuple[str, ...]
    value: float | None


def observation_summary(molecule: Molecule, observations: Iterable[Observation]) -> dict:
    """Keep each registered observation in the denominator through JSON readback."""
    instances = {component.instance_id for component in molecule.components}
    rows = []
    keys = set()
    for entry in observations:
        if not entry.role or not entry.instances or not set(entry.instances) <= instances:
            raise ValueError("Observation must reference known molecular instances")
        key = (entry.role, tuple(entry.instances))
        if key in keys:
            raise ValueError(f"Duplicate observation {key}")
        if entry.value is not None and not isfinite(entry.value):
            raise ValueError("Use None for missing observations")
        keys.add(key)
        rows.append({"role": entry.role, "instances": list(entry.instances), "value": entry.value})
    return {
        "schema_version": 1,
        "molecule": molecule.to_dict(),
        "observations": rows,
        "total": len(rows),
        "observed": sum(row["value"] is not None for row in rows),
    }

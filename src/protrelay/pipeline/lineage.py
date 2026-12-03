"""Join native products by scientific identity, preserving explicitly named instances."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from protrelay.contracts import Artifact, Molecule, identity, wire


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


def observation_summary(
    molecule: Molecule, observations: Iterable[Observation], *, tagged: bool = False
) -> dict:
    """Keep each registered observation in the denominator through JSON readback.

    The summary is untagged version 1 unless ``tagged`` adds the explicit ``kind``. A value is
    a finite number or ``None``: the writer refuses anything ``read_observation_summary`` would
    refuse, a boolean included, so what it returns always reads back.
    """
    instances = {component.instance_id for component in molecule.components}
    rows = []
    keys = set()
    for entry in observations:
        if not entry.role or not entry.instances or not set(entry.instances) <= instances:
            raise ValueError("Observation must reference known molecular instances")
        key = (entry.role, tuple(entry.instances))
        if key in keys:
            raise ValueError(f"Duplicate observation {key}")
        if entry.value is not None and not wire.is_number(entry.value):
            if isinstance(entry.value, (int, float)) and not isinstance(entry.value, bool):
                raise ValueError("Use None for missing observations")
            raise ValueError(
                f"An observation value is a finite number or None, not {entry.value!r}"
            )
        keys.add(key)
        rows.append({"role": entry.role, "instances": list(entry.instances), "value": entry.value})
    summary = {
        "schema_version": 1,
        "molecule": molecule.to_dict(),
        "observations": rows,
        "total": len(rows),
        "observed": sum(row["value"] is not None for row in rows),
    }
    return wire.tag(summary, "observation_summary") if tagged else summary


def read_observation_summary(source: Path | Mapping) -> dict:
    """Read an observation summary, untagged or explicit, and check its denominators.

    ``source`` is a JSON file or an already parsed document. The registered molecule, the
    total and the observed count must agree with the rows, and every row must name known
    instances once. A kind, version, member or type mismatch is a ``WireError``.
    """
    if isinstance(source, Mapping):
        document = dict(source)
        info = wire.check(document, "observation_summary")
    else:
        document = wire.loads(Path(source).read_bytes(), "observation_summary")
        info = wire.check(document, "observation_summary")
    try:
        molecule = Molecule.from_dict(document["molecule"])
    except (TypeError, KeyError, ValueError) as exc:
        raise wire.WireError(
            info.kind, info.version, "molecule", f"invalid molecule: {exc}"
        ) from exc
    instances = {component.instance_id for component in molecule.components}
    keys = set()
    for row in document["observations"]:
        key = (row["role"], tuple(row["instances"]))
        if not row["role"] or not key[1] or not set(key[1]) <= instances:
            raise ValueError("Observation must reference known molecular instances")
        if key in keys:
            raise ValueError(f"Duplicate observation {key}")
        keys.add(key)
    rows = document["observations"]
    if document["total"] != len(rows):
        raise wire.WireError(
            info.kind, info.version, "total", f"{document['total']} != {len(rows)} rows"
        )
    observed = sum(row["value"] is not None for row in rows)
    if document["observed"] != observed:
        raise wire.WireError(
            info.kind, info.version, "observed", f"{document['observed']} != {observed} values"
        )
    return document

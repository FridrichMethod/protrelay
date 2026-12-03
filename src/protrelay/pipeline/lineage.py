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


def _value_refusal(value) -> str | None:
    """Why ``read_observation_summary`` would refuse ``value``, or ``None`` when it takes it."""
    if value is None or wire.is_number(value):
        return None
    if isinstance(value, float):
        return "Use None for missing observations"
    if isinstance(value, int) and not isinstance(value, bool):
        return (
            "An observation value is an integer outside the float range; "
            "use None for a missing observation"
        )
    kind = type(value)
    module = "" if kind.__module__ == "builtins" else f"{kind.__module__}."
    return (
        f"An observation value is a finite number or None, not {value!r} (a {module}"
        f"{kind.__qualname__}); convert a numeric scalar of numpy or another library with "
        "float() before it is written"
    )


def observation_summary(
    molecule: Molecule, observations: Iterable[Observation], *, tagged: bool = False
) -> dict:
    """Keep each registered observation in the denominator through JSON readback.

    The summary is untagged version 1 unless ``tagged`` adds the explicit ``kind``. A role is a
    non-empty string, ``instances`` name registered instances (an iterator is read once) and a
    value is a finite number or ``None``. The document is checked with
    ``read_observation_summary`` before it is returned, so what the writer returns always reads
    back and what the reader would refuse is a ``ValueError`` on write.
    """
    instances = {component.instance_id for component in molecule.components}
    rows = []
    keys = set()
    for entry in observations:
        try:
            names = tuple(entry.instances)
        except TypeError:  # not iterable: it names no instance
            names = ()
        if not isinstance(entry.role, str):
            # ValueError like every other refusal here; the reader's WireError is one too.
            raise ValueError(f"An observation role is a string, not {entry.role!r}")  # noqa: TRY004
        if (
            not entry.role
            or not names
            or not all(isinstance(name, str) for name in names)
            or not set(names) <= instances
        ):
            raise ValueError("Observation must reference known molecular instances")
        key = (entry.role, names)
        if key in keys:
            raise ValueError(f"Duplicate observation {key}")
        if refusal := _value_refusal(entry.value):
            raise ValueError(refusal)
        keys.add(key)
        rows.append({"role": entry.role, "instances": list(names), "value": entry.value})
    summary = {
        "schema_version": 1,
        "molecule": molecule.to_dict(),
        "observations": rows,
        "total": len(rows),
        "observed": sum(row["value"] is not None for row in rows),
    }
    document = wire.tag(summary, "observation_summary") if tagged else summary
    read_observation_summary(document)
    return document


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

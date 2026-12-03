"""Measurement records of pair geometry, TM-align, RMSD and persisted score outcomes."""

from __future__ import annotations

from collections.abc import Mapping

from protrelay.contracts import Measurement

from ._common import input_identities, make

RMSD_EVALUATORS = {
    "aligned": "kabsch-rmsd-v1",
    "fixed": "fixed-frame-rmsd-v1",
    "fitted_pose": "fitted-pose-rmsd-v1",
}
_GEOMETRY = (
    ("min_distance_A", "angstrom"),
    ("max_vdw_overlap_A", "angstrom"),
    ("contact_atom_pairs", "count"),
    ("severe_overlap_atom_pairs", "count"),
)


def _need(record: Mapping, keys, what: str) -> None:
    missing = [key for key in keys if key not in record]
    if missing:
        raise ValueError(f"{what} lacks {missing}")


def project_pair_geometry(record: Mapping, *, inputs: Mapping[str, str]) -> tuple[Measurement, ...]:
    """Records of the four scalars of ``pair_geometry``; the residue contact set stays a set.

    ``pair_geometry`` sees chains, not files, so ``inputs`` names the digests of the
    structures the caller read them from (for example ``{"first": ..., "second": ...}``).
    """
    _need(record, [k for k, _ in _GEOMETRY] + ["evaluator", "chains", "atom_names"], "Geometry")
    identities = input_identities(inputs)
    if not identities:
        raise ValueError("Geometry records need the digests of their input structures")
    parameters = {
        "contact_cutoff_A": record["contact_cutoff_A"],
        "contact_comparison": "<",
        "severe_overlap_cutoff_A": record["severe_overlap_cutoff_A"],
        "severe_overlap_comparison": ">",
        "chains": list(record["chains"]),
        "atom_names": record["atom_names"],
    }
    return tuple(
        make(name, record[name], units, record["evaluator"], parameters, identities)
        for name, units in _GEOMETRY
    )


def project_tmalign(record: Mapping) -> tuple[Measurement, ...]:
    """Records of the paired TM-scores and coverages and the aligned length of ``tmalign``.

    Index 0 of each array is the left chain and index 1 the right chain, as in the report.
    """
    _need(record, ("tm_scores", "coverage", "aligned_length", "inputs", "evaluator"), "TM-align")
    scores, fractions, files = record["tm_scores"], record["coverage"], record["inputs"]
    if len(scores) != 2 or len(fractions) != 2 or len(files) != 2:
        raise ValueError("TM-align tm_scores, coverage and inputs hold one entry per chain")
    digests = {"left": files[0]["sha256"], "right": files[1]["sha256"]}
    if record.get("executable_sha256"):
        digests["executable_sha256"] = record["executable_sha256"]
    identities = input_identities(digests)
    common = {
        "chains": [files[0]["chain"], files[1]["chain"]],
        "software_version": record.get("software_version"),
    }
    rows = []
    for name, units, values in (
        ("tm_score", "dimensionless", scores),
        ("coverage", "fraction", fractions),
    ):
        for side, value in zip(("left", "right"), values, strict=True):
            normalized = {"normalized_by": f"{side}_chain_length"}
            rows.append(
                make(
                    f"{name}_{side}",
                    value,
                    units,
                    record["evaluator"],
                    {**common, **normalized},
                    identities,
                    bounds=(0.0, 1.0),
                )
            )
    rows.append(
        make(
            "aligned_length",
            record["aligned_length"],
            "count",
            record["evaluator"],
            common,
            identities,
        )
    )
    return tuple(rows)


def project_rmsd(value, *, mode: str, inputs: Mapping[str, str]) -> Measurement:
    """A record of the float of ``rmsd`` or ``fitted_pose_rmsd``, in angstroms.

    ``mode`` is ``aligned`` (``rmsd(align=True)``), ``fixed`` (``rmsd(align=False)``) or
    ``fitted_pose`` (``fitted_pose_rmsd``). ``None`` records an RMSD that was not measured.
    """
    if mode not in RMSD_EVALUATORS:
        raise ValueError(f"Unknown RMSD mode {mode!r}; expected one of {sorted(RMSD_EVALUATORS)}")
    reason = "" if value is not None else "not_measured"
    return make(
        "rmsd_A",
        value,
        "angstrom",
        RMSD_EVALUATORS[mode],
        {"mode": mode},
        input_identities(inputs),
        reason=reason,
    )


def project_outcome(outcome, *, units: Mapping[str, str] | None = None) -> tuple[Measurement, ...]:
    """Read-time records of the ``measurements`` of a persisted ``ParentOutcome``.

    Each key is one record, in name order, so a missing value (``None``) is an ``unavailable``
    record and zero and negative values are measured: no observation leaves the denominator.
    The evaluator, parameters and input identities of the outcome carry over, and the parent
    and prediction identities join the inputs. ``units`` maps names to the consumer's units; a
    name without one is ``unspecified``. The outcome and its ``score_id`` are not changed.
    """
    units = {} if units is None else dict(units)
    names = outcome.measurements
    unknown = sorted(set(units) - set(names))
    blank = sorted(name for name, unit in units.items() if not isinstance(unit, str) or not unit)
    if unknown or blank:
        raise ValueError(f"Bad units: unknown names {unknown}, empty units {blank}")
    provenance = dict(outcome.inputs)
    for key in ("parent_id", "prediction_id"):
        value = getattr(outcome, key)
        if key in provenance and provenance[key] != value:
            raise ValueError(f"Score input {key} contradicts the outcome identity")
        provenance[key] = value
    identities = input_identities(provenance)
    return tuple(
        make(
            name,
            names[name],
            units.get(name, "unspecified"),
            outcome.evaluator,
            outcome.parameters,
            identities,
            reason="missing_in_outcome",
        )
        for name in sorted(names)
    )

"""Measurement records of persisted scalar results: unit, evaluator, parameters, inputs."""

from __future__ import annotations

from protrelay.analysis.confidence import confidence_metrics_from_reading
from protrelay.contracts import Measurement

from ._confidence import project_confidence, restore_selection
from ._document import measurement_document, read_measurement_document
from ._scalars import project_outcome, project_pair_geometry, project_rmsd, project_tmalign


def confidence_measurements(reading, **arguments) -> tuple[Measurement, ...]:
    """Measure a ``ConfidenceReading`` and project its scalars.

    ``arguments`` are those of ``confidence_metrics_from_reading``, so the thresholds are the
    consumer's. The pLDDT scale is the scale of the reading.
    """
    return project_confidence(confidence_metrics_from_reading(reading, **arguments))


__all__ = [
    "confidence_measurements",
    "measurement_document",
    "project_confidence",
    "project_outcome",
    "project_pair_geometry",
    "project_rmsd",
    "project_tmalign",
    "read_measurement_document",
    "restore_selection",
]

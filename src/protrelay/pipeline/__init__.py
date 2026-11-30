"""Join adapter outputs, retain lineage, and transfer campaign-selected artifacts."""

from .lineage import Observation, observation_summary, prediction_id, stage_inputs
from .manifests import ResultStore, read_worker_results
from .transfer import (
    ParentOutcome,
    export_backbones,
    read_scores,
    read_staged_parents,
    stage_parents,
    write_scores,
)

__all__ = [
    "Observation",
    "ParentOutcome",
    "ResultStore",
    "export_backbones",
    "observation_summary",
    "prediction_id",
    "read_scores",
    "read_staged_parents",
    "read_worker_results",
    "stage_inputs",
    "stage_parents",
    "write_scores",
]

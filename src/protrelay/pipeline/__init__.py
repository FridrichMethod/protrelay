"""Join adapter outputs, retain lineage, and transfer campaign-selected artifacts."""

from .lineage import (
    Observation,
    observation_summary,
    prediction_id,
    read_observation_summary,
    stage_inputs,
)
from .manifests import ResultStore, read_worker_results
from .selection import (
    BACKBONE_ROLE,
    Selected,
    declared_roles,
    select_artifact,
    select_artifacts,
)
from .transfer import (
    ParentOutcome,
    export_backbones,
    read_scores,
    read_staged_parents,
    stage_parents,
    write_scores,
)
from .transport import (
    ConsumableResult,
    Conversion,
    read_checkpoint,
    view_artifact,
    view_result,
)

__all__ = [
    "BACKBONE_ROLE",
    "ConsumableResult",
    "Conversion",
    "Observation",
    "ParentOutcome",
    "ResultStore",
    "Selected",
    "declared_roles",
    "export_backbones",
    "observation_summary",
    "prediction_id",
    "read_checkpoint",
    "read_observation_summary",
    "read_scores",
    "read_staged_parents",
    "read_worker_results",
    "select_artifact",
    "select_artifacts",
    "stage_inputs",
    "stage_parents",
    "view_artifact",
    "view_result",
    "write_scores",
]

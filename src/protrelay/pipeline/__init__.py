"""Join adapter outputs, retain lineage, and transfer campaign-selected artifacts."""

from protrelay.contracts.sequences import DrawView, GroupView, SequenceView

from .handoff import (
    LineageStep,
    PlaceholderTrace,
    StructureLineage,
    backbone_input,
    origin_of,
    read_placeholder_receipt,
    require_modes,
    structure_lineage,
)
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
from .sequences import apply_draw, sequence_view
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
    "DrawView",
    "GroupView",
    "LineageStep",
    "Observation",
    "ParentOutcome",
    "PlaceholderTrace",
    "ResultStore",
    "Selected",
    "SequenceView",
    "StructureLineage",
    "apply_draw",
    "backbone_input",
    "declared_roles",
    "export_backbones",
    "observation_summary",
    "origin_of",
    "prediction_id",
    "read_checkpoint",
    "read_observation_summary",
    "read_placeholder_receipt",
    "read_scores",
    "read_staged_parents",
    "read_worker_results",
    "require_modes",
    "select_artifact",
    "select_artifacts",
    "sequence_view",
    "stage_inputs",
    "stage_parents",
    "structure_lineage",
    "view_artifact",
    "view_result",
    "write_scores",
]

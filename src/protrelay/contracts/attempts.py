"""Attempt contract shared by the coordinator, execution backends and the Kit integration.

Two vocabularies are kept apart.

* ``Observation`` is what a backend reports about the external job. Its ``state`` is an
  ``ObservationState``.
* ``AttemptRecord`` is the coordinator's durable view of one attempt. Its ``state`` is an
  ``AttemptState``: the observation states plus ``intent``, which only the coordinator
  writes, before a backend is called.

``lifecycle_after`` is the single mapping from a report to the stored lifecycle.
"""

from dataclasses import dataclass, field
from typing import Any, Literal, get_args

ObservationState = Literal["unknown", "pending", "running", "terminal", "not_submitted"]
AttemptState = Literal["intent", "unknown", "pending", "running", "terminal", "not_submitted"]

OBSERVATION_STATES: frozenset[str] = frozenset(get_args(ObservationState))
ATTEMPT_STATES: frozenset[str] = frozenset(get_args(AttemptState))


@dataclass(frozen=True)
class Assignment:
    token: str
    site: str
    shard_id: str
    task_id: str
    shard: dict
    admit: tuple[str, ...]
    job_id: str | None = None
    next: Any = None
    check_at: float = 0
    provenance: dict = field(default_factory=dict)

    def worker_document(self):
        return self.shard | {"admit": list(self.admit), "attempt": self.token}


@dataclass(frozen=True)
class Observation:
    """An external report about one attempt.

    ``unknown`` keeps the owner and says nothing about the job. ``pending`` and ``running``
    keep the owner. ``terminal`` with ``restartable=True`` means the scheduler may still
    restart the attempt, so the owner stays; with ``restartable=False`` the owner is
    released only by a reconciled return. ``not_submitted`` needs ``restartable=False``,
    is definitive evidence that nothing ran, and releases the owner.
    """

    state: ObservationState
    job_id: str | None = None
    next: Any = None
    check_after: float = 0
    restartable: bool = True
    provenance: dict = field(default_factory=dict)


@dataclass(frozen=True)
class AttemptRecord:
    """The coordinator's persisted lifecycle of one attempt.

    ``active`` is true while the attempt owns its shard. At most one attempt per shard is
    active.
    """

    token: str
    shard_id: str
    site: str
    state: AttemptState
    active: bool
    restartable: bool
    job_id: str | None = None
    check_at: float = 0


def lifecycle_after(observed: Observation) -> tuple[AttemptState, bool]:
    """Map a backend report to the stored ``(state, active)`` pair.

    The stored string equals the reported one. Only a definite ``not_submitted`` releases
    ownership. ``intent`` is not reportable.
    """
    if observed.state not in OBSERVATION_STATES:
        raise ValueError(f"Unknown observation: {observed.state}")
    return observed.state, observed.state != "not_submitted"

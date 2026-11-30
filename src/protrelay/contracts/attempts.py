"""Durable assignment and observation records for an execution attempt."""
from dataclasses import dataclass, field
from typing import Any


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
    state: str
    job_id: str | None = None
    next: Any = None
    check_after: float = 0
    restartable: bool = True
    provenance: dict = field(default_factory=dict)

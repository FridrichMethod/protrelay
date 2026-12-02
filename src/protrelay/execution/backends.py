"""Execution backend protocol and capability discovery.

A backend is any object with ``submit(assignment)`` and ``status(assignment)``, each
returning an ``Observation``. Two operations are optional and found by capability:

* ``status_many(assignments)`` reads several assignments of one site together and returns
  a mapping from attempt token to ``Observation``.
* ``collect(assignment)`` returns the complete versioned return envelope of an attempt.

Backends depend on ``protrelay.contracts.attempts`` only. This module imports neither the
coordinator nor any scheduler integration.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from protrelay.contracts.attempts import Assignment, Observation

Collector = Callable[[Assignment], dict]
BatchStatus = Callable[[Sequence[Assignment]], Mapping[str, Observation]]


@runtime_checkable
class ExecutionBackend(Protocol):
    """The required pair. ``submit`` must be safe to call once per attempt token."""

    def submit(self, assignment: Assignment) -> Observation: ...

    def status(self, assignment: Assignment) -> Observation: ...


@runtime_checkable
class BatchedStatus(Protocol):
    def status_many(self, assignments: Sequence[Assignment]) -> Mapping[str, Observation]: ...


@runtime_checkable
class CollectingBackend(Protocol):
    def collect(self, assignment: Assignment) -> dict: ...


@dataclass(frozen=True)
class BackendCapabilities:
    status_many: bool
    collect: bool


def _method(backend, name: str):
    method = getattr(backend, name, None)
    return method if callable(method) else None


def capabilities(backend) -> BackendCapabilities:
    """Report which optional operations a backend provides."""
    return BackendCapabilities(
        _method(backend, "status_many") is not None, _method(backend, "collect") is not None
    )


def batch_status(backend) -> BatchStatus | None:
    return _method(backend, "status_many")


def collector(backend) -> Collector | None:
    return _method(backend, "collect")


def require_backend(site: str, backend) -> None:
    """Raise ``TypeError`` unless the backend provides callable ``submit`` and ``status``."""
    missing = [n for n in ("submit", "status") if _method(backend, n) is None]
    if missing:
        raise TypeError(f"Backend for site {site} lacks {' and '.join(missing)}")

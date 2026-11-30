"""Compatibility imports for the sherlock-kit integration."""

from .backend import SlurmBackend
from .client import KitClient, KitError, UnsupportedSchema
from .jobs import SiteProfile, Submission, render_worker_script
from .returns import ReturnLocation, checkpoint_return, collect_returns
from .staging import StagedWorkers, stage_workers

__all__ = [
    "KitClient",
    "KitError",
    "ReturnLocation",
    "SiteProfile",
    "SlurmBackend",
    "StagedWorkers",
    "Submission",
    "UnsupportedSchema",
    "checkpoint_return",
    "collect_returns",
    "render_worker_script",
    "stage_workers",
]

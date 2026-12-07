"""Slurm execution through a configured sherlock-kit CLI."""

from .backend import SlurmBackend
from .client import KitClient, KitError, KitIdentity, KitRefusal, UnsupportedSchema
from .jobs import SiteProfile, Submission, render_worker_script
from .returns import ReturnLocation, collect_returns
from .staging import StagedWorkers, stage_workers

__all__ = [
    "KitClient",
    "KitError",
    "KitIdentity",
    "KitRefusal",
    "SiteProfile",
    "SlurmBackend",
    "Submission",
    "UnsupportedSchema",
    "render_worker_script",
    "StagedWorkers",
    "stage_workers",
    "ReturnLocation",
    "collect_returns",
]

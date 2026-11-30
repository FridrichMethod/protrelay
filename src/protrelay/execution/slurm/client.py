"""Compatibility imports for the sherlock-kit client."""

from protrelay.integrations.sherlock_kit.client import (
    MINIMUM_VERSION,
    KitClient,
    KitError,
    KitIdentity,
    KitRefusal,
    UnsupportedSchema,
)

__all__ = [
    "MINIMUM_VERSION",
    "KitClient",
    "KitError",
    "KitIdentity",
    "KitRefusal",
    "UnsupportedSchema",
]

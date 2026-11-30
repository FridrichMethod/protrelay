"""Compatibility imports for sherlock-kit return handling."""

from protrelay.integrations.sherlock_kit.returns import (
    ReturnLocation,
    checkpoint_return,
    collect_returns,
    element_count,
)

__all__ = ["ReturnLocation", "checkpoint_return", "collect_returns", "element_count"]

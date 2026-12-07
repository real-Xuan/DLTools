from dlpreflight.core import RuleRegistry

from .lr_finder import DOCTOR001_RULE, LRFinderResult, check_lr_range, find_lr
from .watchdog import ModelWatchdog, WatchEvent, watch


def get_doctor_registry() -> RuleRegistry:
    """Return a registry containing the built-in doctor rules."""
    registry = RuleRegistry()
    registry.register(DOCTOR001_RULE)
    return registry


__all__ = [
    "DOCTOR001_RULE",
    "LRFinderResult",
    "ModelWatchdog",
    "WatchEvent",
    "check_lr_range",
    "find_lr",
    "get_doctor_registry",
    "watch",
]

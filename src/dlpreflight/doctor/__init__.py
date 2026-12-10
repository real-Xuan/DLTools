from pathlib import Path

from dlpreflight.core import RuleRegistry
from dlpreflight.plugins import load_plugin_rules

from .lr_finder import DOCTOR001_RULE, LRFinderResult, check_lr_range, find_lr
from .watchdog import ModelWatchdog, WatchEvent, watch


def get_doctor_registry(
    plugins: list[str] | None = None,
    *,
    plugin_base: str | Path | None = None,
) -> RuleRegistry:
    """Return a registry containing the built-in doctor rules."""
    registry = RuleRegistry()
    registry.register(DOCTOR001_RULE)
    builtin_codes = [rule.code for rule in registry.list()]
    for rule in load_plugin_rules(plugins, base_dir=plugin_base, builtin_codes=builtin_codes):
        if rule.scope == "doctor":
            registry.register(rule)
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

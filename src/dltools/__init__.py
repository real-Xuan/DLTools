"""DLTools: Preflight checks and runtime diagnostics for deep learning."""

from .core import Finding, Report, RuleRegistry, RuleSpec, Severity, run_rules
from .preflight import preflight

__all__ = [
    "Finding",
    "Report",
    "RuleRegistry",
    "RuleSpec",
    "Severity",
    "run_rules",
    "preflight",
]
__version__ = "0.2.0a0"

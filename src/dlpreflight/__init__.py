"""DLPreflight: Preflight checks and runtime diagnostics for deep learning."""

from importlib import import_module

from .core import (
    Finding,
    Report,
    RuleRegistry,
    RuleSpec,
    Severity,
    render_github_annotations,
    render_markdown_summary,
    render_sarif,
    run_rules,
)
from .preflight import preflight

_LAZY_EXPORTS = {
    "audit_dataset": ("dlpreflight.audit", "audit_dataset"),
    "find_lr": ("dlpreflight.doctor", "find_lr"),
    "watch": ("dlpreflight.doctor", "watch"),
}


def __getattr__(name: str):
    try:
        module_name, attribute_name = _LAZY_EXPORTS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    attribute = getattr(import_module(module_name), attribute_name)
    globals()[name] = attribute
    return attribute


__all__ = [
    "Finding",
    "Report",
    "RuleRegistry",
    "RuleSpec",
    "Severity",
    "run_rules",
    "render_sarif",
    "render_github_annotations",
    "render_markdown_summary",
    "audit_dataset",
    "preflight",
    "find_lr",
    "watch",
]
__version__ = "0.5.0"

"""Zero-dependency core rule engine contracts for DLPreflight."""

from .ci_render import render_github_annotations, render_markdown_summary, render_sarif
from .report import Finding, Report, Severity
from .rule import RuleRegistry, RuleSpec
from .runner import run_rules

__all__ = [
    "Finding",
    "Report",
    "RuleRegistry",
    "RuleSpec",
    "Severity",
    "run_rules",
    "render_github_annotations",
    "render_markdown_summary",
    "render_sarif",
]

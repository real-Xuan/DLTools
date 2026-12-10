"""Dataset audit context and rules."""

from pathlib import Path

from dlpreflight.core import Report, RuleRegistry, run_rules
from dlpreflight.plugins import load_plugin_rules

from .context import AuditContext, SampleRecord
from .drift_rules import DATA007_RULE, check_feature_drift
from .image_rules import DATA001_RULE, check_corrupt_files
from .image_stats_rules import DATA003_RULE, check_image_consistency
from .jsonl_rules import DATA008_RULE
from .label_rules import DATA004_RULE
from .layout_rules import DATA005_RULE
from .leakage_rules import DATA002_RULE
from .tabular_rules import DATA006_RULE


def get_audit_registry(
    plugins: list[str] | None = None,
    *,
    plugin_base: str | Path | None = None,
) -> RuleRegistry:
    """Return a registry containing the built-in dataset audit rules."""
    registry = RuleRegistry()
    for rule in (
        DATA001_RULE,
        DATA002_RULE,
        DATA003_RULE,
        DATA004_RULE,
        DATA005_RULE,
        DATA006_RULE,
        DATA007_RULE,
        DATA008_RULE,
    ):
        registry.register(rule)
    builtin_codes = [rule.code for rule in registry.list()]
    for rule in load_plugin_rules(plugins, base_dir=plugin_base, builtin_codes=builtin_codes):
        if rule.scope == "audit":
            registry.register(rule)
    return registry


def audit_dataset(
    path: str | Path,
    *,
    include: set[str] | None = None,
    exclude: set[str] | None = None,
    fail_fast: bool = False,
    max_evidence: int = 20,
    plugins: list[str] | None = None,
    plugin_base: str | Path | None = None,
) -> Report:
    """Run selected built-in audit rules against a dataset directory."""
    root = Path(path)
    context = AuditContext(root, max_evidence=max_evidence)
    rules = get_audit_registry(plugins, plugin_base=plugin_base).list(
        scope="audit", include=include, exclude=exclude
    )
    return run_rules(
        rules,
        target=str(root),
        scope="audit",
        context=context,
        fail_fast=fail_fast,
    )


__all__ = [
    "AuditContext",
    "SampleRecord",
    "DATA001_RULE",
    "DATA002_RULE",
    "DATA003_RULE",
    "DATA004_RULE",
    "DATA005_RULE",
    "DATA006_RULE",
    "DATA007_RULE",
    "DATA008_RULE",
    "check_corrupt_files",
    "check_image_consistency",
    "check_feature_drift",
    "get_audit_registry",
    "audit_dataset",
]

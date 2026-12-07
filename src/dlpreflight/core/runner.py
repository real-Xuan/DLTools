from __future__ import annotations

import time
from collections.abc import Iterable
from typing import Any

from .report import Report, Severity
from .rule import RuleSpec


def run_rules(
    rules: Iterable[RuleSpec],
    *,
    target: str,
    scope: str,
    context: Any,
    fail_fast: bool = False,
) -> Report:
    """Execute rules sequentially against context and aggregate findings into a Report."""
    report = Report(target=target, scope=scope)
    timings_ms: dict[str, float] = {}

    for rule in rules:
        start = time.perf_counter()
        findings = rule.fn(context)
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)

        timings_ms[rule.code] = elapsed_ms
        report.extend(findings)

        if fail_fast and any(item.severity is Severity.ERROR for item in findings):
            break

    report.metadata["timings_ms"] = timings_ms
    report.metadata["rules_run"] = list(timings_ms.keys())
    return report

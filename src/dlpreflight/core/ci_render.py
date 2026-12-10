from __future__ import annotations

import json
from typing import Any

from .report import Report, Severity


def _file_path(evidence: dict[str, Any]) -> str | None:
    for key in ("path", "file"):
        value = evidence.get(key)
        if isinstance(value, str) and value:
            return value
    for key in ("sample_files", "sample_paths", "corrupted_files", "files"):
        values = evidence.get(key)
        if isinstance(values, (list, tuple)) and values and isinstance(values[0], str):
            return values[0]
    return None


def render_sarif(report: Report, *, include_pass: bool = False) -> str:
    """Render a report as SARIF 2.1.0 JSON."""
    findings = [
        finding
        for finding in report.findings
        if include_pass or finding.severity is not Severity.PASS
    ]
    rules: dict[str, dict[str, Any]] = {}
    results = []
    levels = {
        Severity.ERROR: "error",
        Severity.WARN: "warning",
        Severity.INFO: "note",
        Severity.PASS: "none",
    }
    for finding in report.findings:
        rules.setdefault(
            finding.code,
            {
                "id": finding.code,
                "shortDescription": {"text": finding.title},
            },
        )
    for finding in findings:
        result: dict[str, Any] = {
            "ruleId": finding.code,
            "level": levels[finding.severity],
            "message": {"text": finding.summary},
            "properties": {
                "severity": finding.severity.value,
                "title": finding.title,
                "fixHint": finding.fix_hint,
                "evidence": finding.evidence,
            },
        }
        path = _file_path(finding.evidence)
        if path:
            result["locations"] = [{"physicalLocation": {"artifactLocation": {"uri": path}}}]
        results.append(result)
    from dlpreflight import __version__

    sarif = {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "DLPreflight",
                        "version": __version__,
                        "rules": list(rules.values()),
                    }
                },
                "results": results,
            }
        ],
    }
    return json.dumps(sarif, ensure_ascii=False, allow_nan=False)


def _command_escape(value: str) -> str:
    return value.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def _property_escape(value: str) -> str:
    return _command_escape(value).replace(":", "%3A").replace(",", "%2C")


def render_github_annotations(report: Report) -> str:
    """Render findings as GitHub Actions workflow annotations."""
    commands = []
    commands_by_severity = {
        Severity.ERROR: "error",
        Severity.WARN: "warning",
        Severity.INFO: "notice",
    }
    for finding in report.findings:
        command = commands_by_severity.get(finding.severity)
        if command is None:
            continue
        path = _file_path(finding.evidence)
        properties = [f"title={_property_escape(f'{finding.code}: {finding.title}')}"]
        if path:
            properties.insert(0, f"file={_property_escape(path)}")
        message = _command_escape(finding.summary)
        commands.append(f"::{command} {','.join(properties)}::{message}")
    commands.append(
        f"DLPreflight {report.scope}: {report.error_count} error(s), "
        f"{report.warn_count} warning(s), {len(report.findings)} finding(s)."
    )
    return "\n".join(commands)


def render_markdown_summary(report: Report) -> str:
    """Render a GitHub Step Summary-compatible Markdown report."""
    counts = {
        severity: sum(1 for finding in report.findings if finding.severity is severity)
        for severity in Severity
    }
    status = "✅ Passed" if report.passed else "❌ Failed"

    def cell(value: str) -> str:
        return value.replace("|", "\\|").replace("\r", " ").replace("\n", " ")

    rows = [
        "# DLPreflight report",
        "",
        f"**Status:** {status}  ",
        f"**Target:** `{cell(report.target)}`  ",
        f"**Scope:** {cell(report.scope)}",
        "",
        "| Severity | Count |",
        "| --- | ---: |",
    ]
    rows.extend(f"| {severity.value.upper()} | {counts[severity]} |" for severity in Severity)
    rows.extend(["", "| Rule | Severity | Summary | Recommendation |", "| --- | --- | --- | --- |"])
    rows.extend(
        f"| {cell(finding.code)} | {finding.severity.value.upper()} | "
        f"{cell(finding.summary)} | {cell(finding.fix_hint or '—')} |"
        for finding in report.findings
    )
    return "\n".join(rows) + "\n"


__all__ = ["render_github_annotations", "render_markdown_summary", "render_sarif"]

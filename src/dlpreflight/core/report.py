from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class Severity(str, Enum):
    """Diagnostic severity level for a rule finding."""

    PASS = "pass"
    INFO = "info"
    WARN = "warn"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class Finding:
    """Single diagnostic finding emitted by a DLPreflight check rule."""

    code: str
    severity: Severity
    title: str
    summary: str
    evidence: dict[str, Any] = field(default_factory=dict)
    fix_hint: str = ""

    def __post_init__(self) -> None:
        if not self.code.strip():
            raise ValueError("Finding.code must be a non-empty string")
        if not self.title.strip():
            raise ValueError("Finding.title must be a non-empty string")

    def to_dict(self) -> dict[str, Any]:
        """Convert finding to a JSON-serializable dictionary."""
        return {
            "code": self.code,
            "severity": self.severity.value,
            "title": self.title,
            "summary": self.summary,
            "evidence": self.evidence,
            "fix_hint": self.fix_hint,
        }


@dataclass(slots=True)
class Report:
    """Aggregated diagnostic report produced by running a set of rules."""

    target: str
    scope: str
    findings: list[Finding] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @property
    def error_count(self) -> int:
        return sum(1 for item in self.findings if item.severity is Severity.ERROR)

    @property
    def warn_count(self) -> int:
        return sum(1 for item in self.findings if item.severity is Severity.WARN)

    @property
    def passed(self) -> bool:
        return self.error_count == 0

    @property
    def exit_code(self) -> int:
        return 0 if self.passed else 1

    def add(self, finding: Finding) -> None:
        """Append a single finding to the report."""
        self.findings.append(finding)

    def extend(self, findings: Iterable[Finding]) -> None:
        """Append multiple findings to the report."""
        self.findings.extend(findings)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the full report to a JSON-compatible dictionary."""
        return {
            "target": self.target,
            "scope": self.scope,
            "passed": self.passed,
            "error_count": self.error_count,
            "warn_count": self.warn_count,
            "created_at": self.created_at,
            "metadata": self.metadata,
            "findings": [item.to_dict() for item in self.findings],
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize the report to formatted JSON."""
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

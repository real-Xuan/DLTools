from __future__ import annotations

import json

import pytest

from dlpreflight import (
    Finding,
    Report,
    RuleRegistry,
    RuleSpec,
    Severity,
    __version__,
    run_rules,
)
from dlpreflight.cli import main as cli_main


def test_finding_creation_to_dict_and_validation() -> None:
    finding = Finding(
        code="DATA001",
        severity=Severity.WARN,
        title="Zero-byte file",
        summary="Found 1 empty file.",
        evidence={"count": 1},
        fix_hint="Remove empty files.",
    )
    payload = finding.to_dict()
    assert payload == {
        "code": "DATA001",
        "severity": "warn",
        "title": "Zero-byte file",
        "summary": "Found 1 empty file.",
        "evidence": {"count": 1},
        "fix_hint": "Remove empty files.",
    }

    with pytest.raises(ValueError):
        Finding(code="   ", severity=Severity.INFO, title="Valid", summary="Body")

    with pytest.raises(ValueError):
        Finding(code="DATA001", severity=Severity.INFO, title="", summary="Body")


def test_report_aggregation_counts_exit_code_and_json() -> None:
    report = Report(target="./data", scope="audit")
    assert report.passed is True
    assert report.exit_code == 0
    assert report.error_count == 0
    assert report.warn_count == 0

    report.add(Finding(code="DATA001", severity=Severity.PASS, title="OK", summary="Clean"))
    report.extend([Finding(code="DATA004", severity=Severity.WARN, title="Skew", summary="10:1")])
    assert report.warn_count == 1
    assert report.error_count == 0
    assert report.passed is True
    assert report.exit_code == 0

    report.add(Finding(code="DATA002", severity=Severity.ERROR, title="Leak", summary="Dup"))
    assert report.error_count == 1
    assert report.passed is False
    assert report.exit_code == 1

    decoded = json.loads(report.to_json())
    assert decoded["target"] == "./data"
    assert decoded["scope"] == "audit"
    assert decoded["passed"] is False
    assert decoded["error_count"] == 1
    assert decoded["warn_count"] == 1
    assert len(decoded["findings"]) == 3


def test_rule_spec_and_registry_filtering() -> None:
    with pytest.raises(ValueError):
        RuleSpec(
            code="BAD001",
            name="bad-scope",
            scope="unknown",
            description="Invalid scope",
            fn=lambda _: [],
        )

    registry = RuleRegistry()
    r2 = RuleSpec(code="DATA002", name="leak", scope="audit", description="d2", fn=lambda _: [])
    r1 = RuleSpec(code="DATA001", name="corrupt", scope="audit", description="d1", fn=lambda _: [])
    r3 = RuleSpec(
        code="MODEL001", name="overfit", scope="preflight", description="m1", fn=lambda _: []
    )
    registry.register(r2)
    registry.register(r1)
    registry.register(r3)

    assert registry.get("DATA001") is r1
    with pytest.raises(KeyError):
        registry.get("MISSING")
    with pytest.raises(ValueError):
        registry.register(r1)

    assert [r.code for r in registry.list()] == ["DATA001", "DATA002", "MODEL001"]
    assert [r.code for r in registry.list(scope="audit")] == ["DATA001", "DATA002"]
    assert [r.code for r in registry.list(scope="audit", include={"DATA002"})] == ["DATA002"]
    assert [r.code for r in registry.list(scope="audit", exclude={"DATA001"})] == ["DATA002"]


def test_run_rules_metadata_and_fail_fast() -> None:
    calls: list[str] = []

    def ok_rule(ctx: dict[str, str]) -> list[Finding]:
        calls.append(f"ok:{ctx['id']}")
        return [Finding(code="DATA001", severity=Severity.PASS, title="OK", summary="Clean")]

    def err_rule(_: dict[str, str]) -> list[Finding]:
        calls.append("err")
        return [Finding(code="DATA002", severity=Severity.ERROR, title="Fail", summary="Broken")]

    def skipped_rule(_: dict[str, str]) -> list[Finding]:
        calls.append("skipped")
        return [Finding(code="DATA004", severity=Severity.WARN, title="Warn", summary="Skew")]

    rules = [
        RuleSpec(code="DATA001", name="ok", scope="audit", description="", fn=ok_rule),
        RuleSpec(code="DATA002", name="err", scope="audit", description="", fn=err_rule),
        RuleSpec(code="DATA004", name="skip", scope="audit", description="", fn=skipped_rule),
    ]

    full_report = run_rules(
        rules, target="./ds", scope="audit", context={"id": "1"}, fail_fast=False
    )
    assert calls == ["ok:1", "err", "skipped"]
    assert full_report.metadata["rules_run"] == ["DATA001", "DATA002", "DATA004"]
    assert set(full_report.metadata["timings_ms"]) == {"DATA001", "DATA002", "DATA004"}
    assert full_report.passed is False

    calls.clear()
    fast_report = run_rules(
        rules, target="./ds", scope="audit", context={"id": "2"}, fail_fast=True
    )
    assert calls == ["ok:2", "err"]
    assert fast_report.metadata["rules_run"] == ["DATA001", "DATA002"]
    assert len(fast_report.findings) == 2
    assert fast_report.exit_code == 1


def test_cli_version_works_without_optional_deps(capsys: pytest.CaptureFixture[str]) -> None:
    code = cli_main(["--version"])
    captured = capsys.readouterr()
    assert code == 0
    assert __version__ in captured.out

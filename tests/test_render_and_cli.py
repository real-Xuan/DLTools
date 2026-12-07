from __future__ import annotations

import json
from io import StringIO
from pathlib import Path

import pytest

from dlpreflight.audit import audit_dataset, get_audit_registry
from dlpreflight.core import Finding, Report, Severity
from dlpreflight.core.render import render_html, render_terminal, write_html_report


def test_render_terminal_uses_report_scope_in_title() -> None:
    rich_console = pytest.importorskip("rich.console")
    output = StringIO()
    console = rich_console.Console(file=output)
    report = Report(target="MyModel", scope="preflight")

    render_terminal(report, console=console)

    assert "DLPreflight preflight: MyModel" in output.getvalue()


def test_cli_preflight_prints_python_api_guidance() -> None:
    try:
        from typer.testing import CliRunner
    except ImportError:
        pytest.skip("Typer is unavailable")

    from dlpreflight.cli import build_app

    result = CliRunner().invoke(build_app(), ["preflight"])

    assert result.exit_code == 0
    assert "dlpreflight.preflight" in result.output
    assert "M2 pending" not in result.output


def test_render_html_is_standalone_and_escapes_user_content() -> None:
    report = Report(target="<script>alert(1)</script>", scope="audit")
    report.add(
        Finding(
            code="DATA001",
            severity=Severity.ERROR,
            title="<script>title</script>",
            summary="<script>summary</script>",
            evidence={"path": "<script>evidence</script>"},
            fix_hint="<script>fix</script>",
        )
    )

    rendered = render_html(report)

    assert rendered.startswith("<!doctype html>")
    assert "https://" not in rendered
    assert "&lt;script&gt;" in rendered
    assert "<script>" not in rendered
    assert "DATA001" in rendered
    assert "Failed" in rendered
    assert "1 error(s)" in rendered


def test_write_html_report_creates_parent_directories(tmp_path: Path) -> None:
    report = Report(target="dataset", scope="audit")
    output = tmp_path / "nested" / "report.html"

    written = write_html_report(report, output)

    assert written == output
    assert output.read_text(encoding="utf-8").startswith("<!doctype html>")


def test_audit_dataset_runs_builtin_rules_and_records_timings(tmp_path: Path) -> None:
    (tmp_path / "train" / "cat").mkdir(parents=True)

    report = audit_dataset(tmp_path)

    expected_codes = {"DATA001", "DATA002", "DATA004"}
    assert {finding.code for finding in report.findings} == expected_codes
    assert set(report.metadata["timings_ms"]) == expected_codes
    assert report.metadata["rules_run"] == ["DATA001", "DATA002", "DATA004"]
    assert {rule.code for rule in get_audit_registry().list()} == expected_codes


def test_audit_dataset_applies_include_exclude_and_fail_fast(tmp_path: Path) -> None:
    (tmp_path / "empty.jpg").touch()

    included = audit_dataset(tmp_path, include={"DATA004"})
    assert [finding.code for finding in included.findings] == ["DATA004"]

    excluded = audit_dataset(tmp_path, exclude={"DATA001"})
    assert "DATA001" not in {finding.code for finding in excluded.findings}

    fast = audit_dataset(tmp_path, fail_fast=True)
    assert fast.metadata["rules_run"] == ["DATA001"]


def test_cli_audit_json_output(tmp_path: Path) -> None:
    try:
        from typer.testing import CliRunner
    except ImportError:
        pytest.skip("Typer is unavailable")

    from dlpreflight.cli import build_app

    result = CliRunner().invoke(build_app(), ["audit", str(tmp_path), "--format", "json"])

    assert result.exit_code == 1
    payload = json.loads(result.stdout)
    assert payload["scope"] == "audit"
    assert {finding["code"] for finding in payload["findings"]} == {
        "DATA001",
        "DATA002",
        "DATA004",
    }


def test_cli_nonexistent_dataset_has_clear_error(tmp_path: Path) -> None:
    try:
        from typer.testing import CliRunner
    except ImportError:
        pytest.skip("Typer is unavailable")

    from dlpreflight.cli import build_app

    missing = tmp_path / "missing"
    result = CliRunner().invoke(build_app(), ["audit", str(missing), "--format", "json"])

    assert result.exit_code != 0
    assert "cannot audit dataset" in result.output
    assert "Traceback" not in result.output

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
    assert "dlpreflight preflight file.py:factory" in result.output


def test_cli_preflight_runs_bundle_factory_as_json(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from typer.testing import CliRunner

    from dlpreflight.cli import build_app

    script = tmp_path / "target.py"
    script.write_text(
        "import torch\n"
        "from torch.utils.data import DataLoader, TensorDataset\n"
        "def make_bundle():\n"
        "    model = torch.nn.Linear(2, 2)\n"
        "    data = torch.randn(4, 2)\n"
        "    labels = torch.tensor([0, 1, 0, 1])\n"
        "    return model, DataLoader(TensorDataset(data, labels), batch_size=2), "
        "torch.nn.CrossEntropyLoss()\n",
        encoding="utf-8",
    )
    result = CliRunner().invoke(
        build_app(),
        ["preflight", f"{script}:make_bundle", "--device", "cpu", "--format", "json"],
    )

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["scope"] == "preflight"
    assert {finding["code"] for finding in payload["findings"]} == {
        "MODEL001",
        "MODEL002",
        "MODEL003",
        "MODEL004",
        "MODEL005",
        "MODEL006",
        "MODEL007",
    }


def test_cli_preflight_missing_factory_exits_cleanly(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from dlpreflight.cli import build_app

    result = CliRunner().invoke(
        build_app(), ["preflight", f"{tmp_path / 'missing.py'}:factory"]
    )

    assert result.exit_code == 2
    assert "cannot run preflight" in result.output
    assert "Traceback" not in result.output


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

    expected_codes = {
        "DATA001",
        "DATA002",
        "DATA003",
        "DATA004",
        "DATA005",
        "DATA006",
        "DATA007",
        "DATA008",
    }
    assert {finding.code for finding in report.findings} == expected_codes
    assert set(report.metadata["timings_ms"]) == expected_codes
    assert report.metadata["rules_run"] == [
        "DATA001",
        "DATA002",
        "DATA003",
        "DATA004",
        "DATA005",
        "DATA006",
        "DATA007",
        "DATA008",
    ]
    assert {rule.code for rule in get_audit_registry().list()} == expected_codes


def test_audit_dataset_accepts_jsonl_only_directory(tmp_path: Path) -> None:
    (tmp_path / "train.jsonl").write_text(
        '{"prompt":"train prompt","completion":"train answer"}\n',
        encoding="utf-8",
    )
    (tmp_path / "val.jsonl").write_text(
        '{"prompt":"validation prompt","completion":"validation answer"}\n',
        encoding="utf-8",
    )

    report = audit_dataset(tmp_path)

    findings = {finding.code: finding for finding in report.findings}
    assert report.passed is True
    assert findings["DATA001"].severity is Severity.INFO
    assert findings["DATA008"].severity is Severity.PASS


def test_audit_dataset_accepts_csv_only_directory(tmp_path: Path) -> None:
    contents = "feature,label\n1,cat\n2,dog\n"
    (tmp_path / "train.csv").write_text(contents, encoding="utf-8")
    (tmp_path / "val.csv").write_text(contents, encoding="utf-8")

    report = audit_dataset(tmp_path)

    findings = {finding.code: finding for finding in report.findings}
    assert report.passed is True
    assert findings["DATA001"].severity is Severity.INFO
    assert findings["DATA006"].severity is Severity.PASS


@pytest.mark.parametrize("hidden_only", [False, True])
def test_audit_dataset_keeps_empty_and_hidden_only_directories_as_errors(
    tmp_path: Path, hidden_only: bool
) -> None:
    if hidden_only:
        (tmp_path / ".hidden.csv").touch()
        (tmp_path / ".hidden").mkdir()
        (tmp_path / ".hidden" / "train.jsonl").touch()

    report = audit_dataset(tmp_path)

    data001 = next(finding for finding in report.findings if finding.code == "DATA001")
    assert report.passed is False
    assert data001.severity is Severity.ERROR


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
        "DATA003",
        "DATA004",
        "DATA005",
        "DATA006",
        "DATA007",
        "DATA008",
    }


def test_cli_audit_passes_configured_evidence_limit(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from dlpreflight.cli import build_app

    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "empty.jpg").touch()
    (tmp_path / "dlpreflight.toml").write_text(
        "include = ['DATA001']\nmax_evidence = 0\n", encoding="utf-8"
    )

    result = CliRunner().invoke(
        build_app(), ["audit", str(dataset), "--format", "json"]
    )

    assert result.exit_code == 1
    finding = json.loads(result.stdout)["findings"][0]
    assert finding["code"] == "DATA001"
    assert finding["evidence"]["sample_paths"] == []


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


def test_cli_audit_config_and_explicit_include_precedence(tmp_path: Path, monkeypatch) -> None:
    try:
        from typer.testing import CliRunner
    except ImportError:
        pytest.skip("Typer is unavailable")

    from dlpreflight.cli import build_app

    monkeypatch.chdir(tmp_path)
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (tmp_path / "dlpreflight.toml").write_text(
        'include = ["DATA004"]\n', encoding="utf-8"
    )
    runner = CliRunner()
    configured = runner.invoke(build_app(), ["audit", str(dataset), "--format", "json"])
    (tmp_path / "dlpreflight.toml").write_text(
        'exclude = ["DATA004"]\n', encoding="utf-8"
    )
    excluded = runner.invoke(build_app(), ["audit", str(dataset), "--format", "json"])
    (tmp_path / "dlpreflight.toml").write_text(
        'include = ["DATA004"]\n', encoding="utf-8"
    )
    overridden = runner.invoke(
        build_app(), ["audit", str(dataset), "--format", "json", "--include", "DATA001"]
    )

    assert configured.exit_code == 0
    assert [item["code"] for item in json.loads(configured.stdout)["findings"]] == ["DATA004"]
    assert excluded.exit_code == 1
    assert "DATA004" not in {
        item["code"] for item in json.loads(excluded.stdout)["findings"]
    }
    assert overridden.exit_code == 1
    assert [item["code"] for item in json.loads(overridden.stdout)["findings"]] == ["DATA001"]

from __future__ import annotations

import json

from dlpreflight.core import Finding, Report, Severity
from dlpreflight.core.ci_render import (
    render_github_annotations,
    render_markdown_summary,
    render_sarif,
)


def _report():
    report = Report(target="dataset", scope="audit")
    report.extend(
        [
            Finding(
                "DATA001",
                Severity.ERROR,
                "Corrupt file",
                "bad%\nrecord",
                {"path": "images/cat.png"},
                "repair file",
            ),
            Finding("DATA002", Severity.WARN, "Leakage", "duplicate sample", {}),
            Finding("DATA003", Severity.PASS, "Clean", "all good", {}),
        ]
    )
    return report


def test_sarif_21_excludes_pass_and_emits_file_location() -> None:
    payload = json.loads(render_sarif(_report()))
    assert payload["version"] == "2.1.0"
    run = payload["runs"][0]
    assert run["tool"]["driver"]["name"] == "DLPreflight"
    assert run["results"][0]["level"] == "error"
    assert (
        run["results"][0]["locations"][0]["physicalLocation"]["artifactLocation"]["uri"]
        == "images/cat.png"
    )
    assert len(run["results"]) == 2
    assert len(run["tool"]["driver"]["rules"]) == 3


def test_sarif_rejects_non_finite_evidence() -> None:
    report = Report(target="dataset", scope="audit")
    report.add(Finding("DATA009", Severity.WARN, "Bad value", "nan", {"value": float("nan")}))

    try:
        render_sarif(report)
    except ValueError:
        pass
    else:
        raise AssertionError("SARIF JSON must reject NaN")


def test_github_annotations_escape_commands_and_skip_pass() -> None:
    output = render_github_annotations(_report())

    assert "::error " in output
    assert "::warning " in output
    assert "file=images/cat.png" in output
    assert "bad%25%0Arecord" in output
    assert "all good" not in output
    assert "1 error(s)" in output


def test_sample_paths_populate_ci_file_locations() -> None:
    report = Report(target="dataset", scope="audit")
    report.add(
        Finding(
            "DATA001",
            Severity.ERROR,
            "Corrupt file",
            "Unreadable sample",
            {"sample_paths": ["images/broken.png"]},
        )
    )

    sarif = json.loads(render_sarif(report))
    assert (
        sarif["runs"][0]["results"][0]["locations"][0]["physicalLocation"]["artifactLocation"][
            "uri"
        ]
        == "images/broken.png"
    )
    assert "file=images/broken.png" in render_github_annotations(report)


def test_markdown_summary_contains_counts_and_recommendations() -> None:
    output = render_markdown_summary(_report())

    assert "**Status:** ❌ Failed" in output
    assert "| ERROR | 1 |" in output
    assert "| Rule | Severity | Summary | Recommendation |" in output
    assert "repair file" in output


def test_cli_sarif_github_and_summary_markdown(tmp_path) -> None:
    from typer.testing import CliRunner

    from dlpreflight.cli import build_app

    dataset = tmp_path / "dataset"
    (dataset / "train" / "cat").mkdir(parents=True)
    summary = tmp_path / "reports" / "step-summary.md"
    runner = CliRunner()

    sarif = runner.invoke(build_app(), ["audit", str(dataset), "--format", "sarif"])
    github = runner.invoke(
        build_app(),
        [
            "audit",
            str(dataset),
            "--format",
            "github",
            "--summary-md",
            str(summary),
        ],
    )

    assert sarif.exit_code == 1
    assert json.loads(sarif.stdout)["version"] == "2.1.0"
    assert github.exit_code == 1
    assert "DLPreflight audit:" in github.stdout
    assert summary.is_file()
    assert "# DLPreflight report" in summary.read_text(encoding="utf-8")

from __future__ import annotations

from dlpreflight.core import Finding, Report, Severity
from dlpreflight.core.render import render_html


def test_html_report_has_interactive_controls_timing_and_safe_json() -> None:
    report = Report(
        target="</script><img src=x onerror=alert(1)>",
        scope="audit",
        metadata={"timings_ms": {"DATA001": 12.5}},
    )
    report.add(
        Finding(
            "DATA001",
            Severity.ERROR,
            "<script>title</script>",
            "summary text",
            {"path": "</script><script>alert(1)</script>"},
            "fix",
        )
    )

    rendered = render_html(report)

    for severity in ("ALL", "ERROR", "WARN", "PASS", "INFO"):
        assert f">{severity} " in rendered
    assert 'type="search"' in rendered
    assert "<details><summary>Evidence</summary>" in rendered
    assert "12.5 ms" in rendered
    assert 'id="copy-json"' in rendered
    assert r"\u003c/script\u003e" in rendered
    assert "&lt;script&gt;title&lt;/script&gt;" in rendered
    assert "<script>alert(1)</script>" not in rendered
    assert "<script src=" not in rendered
    assert "<link" not in rendered
    assert "https://" not in rendered
    assert "http://" not in rendered

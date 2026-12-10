from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from dlpreflight.core.report import Report
from dlpreflight.utils import optional_import


def render_html(report: Report) -> str:
    """Render a report as a standalone HTML document."""
    status = "Passed" if report.passed else "Failed"
    findings: list[str] = []
    timings = report.metadata.get("timings_ms", {})
    for finding in report.findings:
        severity = finding.severity.value
        evidence = json.dumps(finding.evidence, ensure_ascii=False, indent=2, sort_keys=True)
        timing = timings.get(finding.code) if isinstance(timings, dict) else None
        timing_badge = (
            f'<span class="timing">{html.escape(str(timing))} ms</span>'
            if timing is not None
            else ""
        )
        findings.append(
            f'<article class="finding {html.escape(severity)}">'
            f'<div class="finding-heading"><span class="badge {html.escape(severity)}">'
            f"{html.escape(severity.upper())}</span>"
            f"<code>{html.escape(finding.code)}</code>"
            f"<h2>{html.escape(finding.title)}</h2>{timing_badge}</div>"
            f"<p>{html.escape(finding.summary)}</p>"
            f"<details><summary>Evidence</summary><pre>{html.escape(evidence)}</pre></details>"
            f"<h3>Fix hint</h3><p>{html.escape(finding.fix_hint or 'None')}</p>"
            "</article>"
        )
    payload = json.dumps(report.to_dict(), ensure_ascii=False).replace("&", "\\u0026")
    payload = payload.replace("<", "\\u003c").replace(">", "\\u003e")

    return (
        "<!doctype html>\n"
        '<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        "<title>DLPreflight report</title><style>"
        ":root{color-scheme:light dark;font-family:system-ui,sans-serif;"
        "background:#101820;color:#f5f7fa}"
        "body{max-width:960px;margin:2rem auto;padding:0 1rem}"
        ".summary,.finding{border:1px solid #536273;border-radius:.6rem;"
        "padding:1rem;margin:1rem 0;background:#1a2733}"
        ".finding-heading{display:flex;align-items:center;gap:.8rem;flex-wrap:wrap}"
        ".finding-heading h2{margin:.3rem 0}.badge{border-radius:1rem;padding:.2rem .7rem;"
        "font-weight:700}.pass{background:#176b45}.info{background:#315c86}"
        ".warn{background:#8c5a00}.error{background:#9e3434}"
        "pre{overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere}"
        ".filters{display:flex;gap:.5rem;flex-wrap:wrap}.filters button,.copy{padding:.45rem .8rem}"
        ".timing{margin-left:auto;font-size:.8rem;opacity:.8}"
        "input[type=search]{padding:.55rem;width:min(100%,32rem);margin:.5rem 0}"
        "code,pre{font-family:ui-monospace,monospace}"
        "</style></head><body>"
        "<header><h1>DLPreflight report</h1>"
        f"<p>Target: <code>{html.escape(report.target)}</code></p>"
        f"<p>Scope: {html.escape(report.scope)}</p></header>"
        f'<section class="summary"><h2>{status}</h2>'
        f"<p>{report.error_count} error(s), {report.warn_count} warning(s), "
        f"{len(report.findings)} finding(s).</p></section>"
        '<section class="summary"><div class="filters">'
        + "".join(
            f'<button type="button" data-filter="{severity}">{severity.upper()} '
            f'<span class="filter-count" data-count="{severity}">0</span></button>'
            for severity in ("all", "error", "warn", "pass", "info")
        )
        + '</div><label for="finding-search">Search findings</label>'
        '<input id="finding-search" type="search" '
        'placeholder="Search code, title, summary, evidence">'
        '<button class="copy" type="button" id="copy-json">Copy JSON</button></section>'
        f"{''.join(findings)}"
        f'<script type="application/json" id="report-json">{payload}</script>'
        '<script type="text/javascript">'
        "(()=>{const cards=[...document.querySelectorAll('.finding')],"
        "search=document.querySelector('#finding-search');"
        "let filter='all';const update=()=>{const q=search.value.toLowerCase();"
        "const matches=cards.filter(card=>card.textContent.toLowerCase().includes(q));"
        "cards.forEach(card=>{card.hidden=!((filter==='all'||card.classList.contains(filter))&&"
        "card.textContent.toLowerCase().includes(q))});"
        "document.querySelectorAll('[data-count]').forEach(node=>{const key=node.dataset.count;"
        "node.textContent=key==='all'?matches.length:matches.filter(card=>card.classList.contains(key)).length});};"
        "document.querySelectorAll('[data-filter]').forEach(button=>button.addEventListener('click',()=>{"
        "filter=button.dataset.filter;update()}));search.addEventListener('input',update);"
        "document.querySelector('#copy-json').addEventListener('click',async()=>{const text="
        "document.querySelector('#report-json').textContent;"
        "try{await navigator.clipboard.writeText(text)}"
        "catch(_){const area=document.createElement('textarea');"
        "area.value=text;document.body.append(area);"
        "area.select();document.execCommand('copy');area.remove()}});update()})();"
        "</script>"
        "</body></html>"
    )


def write_html_report(report: Report, output_path: str | Path) -> Path:
    """Write a UTF-8 HTML report, creating its parent directories if needed."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_html(report), encoding="utf-8")
    return path


def render_terminal(report: Report, *, console: Any | None = None) -> None:
    """Render a concise report summary with Rich."""
    optional_import("rich", "pip install dlpreflight")
    console_module = optional_import("rich.console", "pip install dlpreflight")
    table_module = optional_import("rich.table", "pip install dlpreflight")

    if console is None:
        console = console_module.Console()  # type: ignore[attr-defined]
    table = table_module.Table(title=f"DLPreflight {report.scope}: {report.target}")  # type: ignore[attr-defined]
    table.add_column("Code", style="cyan", no_wrap=True)
    table.add_column("Status", style="bold")
    table.add_column("Finding")
    table.add_column("Summary")
    for finding in report.findings:
        table.add_row(
            finding.code,
            finding.severity.value.upper(),
            finding.title,
            finding.summary,
        )
    console.print(table)
    console.print(
        f"[bold]{'PASSED' if report.passed else 'FAILED'}[/bold] — "
        f"{report.error_count} error(s), {report.warn_count} warning(s)"
    )

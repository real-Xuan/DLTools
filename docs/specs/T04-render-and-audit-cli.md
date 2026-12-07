# T04: Rich Terminal & Single-File HTML Renderer + `dltools audit` CLI

## Goal
Implement the high-contrast Rich terminal summary and standalone single-file HTML report exporter in `src/dltools/core/render.py`, and wire `dltools audit` + `dltools rules` in `src/dltools/cli.py`.

## Allowed Files
- `src/dltools/core/render.py`
- `src/dltools/audit/__init__.py`
- `src/dltools/cli.py`
- `tests/test_render_and_cli.py`

## Dependencies & Constraints
- Note on `src/dltools/core/render.py`: `render_html(report)` MUST use Python stdlib (`html.escape`) only so HTML generation works with zero external packages. `render_terminal(report)` imports `rich` lazily via `optional_import("rich", "pip install dltools")` (and falls back cleanly or raises clear ImportError if missing).
- Wire built-in audit rules (`DATA001`, `DATA002`, `DATA004`) into a default `RuleRegistry` helper in `dltools.audit`.
- Keep HTML self-contained (inline CSS, zero external CDN links, clean dark/light readable cards showing pass/warn/error badge, rule code, summary, evidence, and fix hint).

## Exact Public Interface

In `src/dltools/core/render.py`:
```python
def render_html(report: Report) -> str: ...
def write_html_report(report: Report, output_path: str | Path) -> Path: ...
def render_terminal(report: Report, *, console: Any | None = None) -> None: ...
```

In `src/dltools/audit/__init__.py`:
```python
def get_audit_registry() -> RuleRegistry: ...
def audit_dataset(
    path: str | Path,
    *,
    include: set[str] | None = None,
    exclude: set[str] | None = None,
    fail_fast: bool = False,
) -> Report: ...
```

In `src/dltools/cli.py`:
- `dltools audit <path> [--format terminal|json] [--html out.html] [--include CODE ...] [--exclude CODE ...] [--fail-fast]`
  - Exits with `report.exit_code` (`0` if passed, `1` if any `ERROR` finding).
- `dltools rules [--scope audit|preflight|doctor]`
  - Lists all registered rules with code, scope, name, and description.

## Behavior & Edge Cases
- `render_html(report)` must properly `html.escape` all user paths, titles, summaries, and serialized evidence to prevent HTML/XSS injection.
- `dltools audit <nonexistent_path>` must print a clear user-facing error message and exit with non-zero code (no raw traceback).
- `--format json` prints `report.to_json()` to stdout without Rich ANSI escape codes so CI pipelines can pipe output cleanly.

## Acceptance Criteria (`pytest`)
In `tests/test_render_and_cli.py`:
1. `render_html(report)` returns valid standalone HTML containing `report.target`, finding codes, escaped `<script>` strings, and status summary.
2. `write_html_report` creates parent directories if needed and writes UTF-8 HTML file.
3. `audit_dataset(tmp_path)` runs `DATA001`, `DATA002`, `DATA004` end-to-end and returns a `Report` with `timings_ms`.
4. `cli.main(["audit", str(tmp_path), "--format", "json"])` outputs valid JSON (using `typer.testing.CliRunner` when `typer` is available, or skipping CLI runner test cleanly if `typer` is absent).

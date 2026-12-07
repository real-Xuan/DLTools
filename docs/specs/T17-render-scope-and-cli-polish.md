# T17: Fix Terminal Renderer Scope Title & Replace Stale `dltools preflight` Stub

## Goal
Make `render_terminal()` display the actual `report.scope` instead of hardcoded `"audit"`, and replace the stale `[M2 pending]` message in `dltools preflight` with a clear Python API usage guide.

## Allowed Files
- `src/dltools/core/render.py`
- `src/dltools/cli.py`
- `tests/test_render_and_cli.py`

## Dependencies & Constraints
- Keep `render_html()` stdlib-only and `render_terminal()` lazily importing `rich` via `optional_import`.
- Keep `src/dltools/core/report.py`, `rule.py`, and `runner.py` untouched.

## Exact Public Interface
- In `src/dltools/core/render.py`: `render_terminal(report, *, console=None)` uses table title `f"DLTools {report.scope}: {report.target}"`.
- In `src/dltools/cli.py`: `dltools preflight` prints a concise message explaining that PyTorch preflight runs in Python via `dltools.preflight(model, train_loader, loss_fn)` (and `dltools rules --scope preflight` lists available rules), exiting with code `0`.

## Behavior & Edge Cases
- Rendering a `Report(target="MyModel", scope="preflight")` prints `"DLTools preflight: MyModel"` (not `"DLTools audit: MyModel"`).
- Running `dltools preflight` no longer prints `[M2 pending]` or exits with error code `2`.

## Acceptance Criteria (`pytest`)
In `tests/test_render_and_cli.py`:
1. `render_terminal(Report(target="MyModel", scope="preflight"), console=...)` captures `"DLTools preflight: MyModel"` in output (skipping cleanly if `rich` is unavailable).
2. `CliRunner().invoke(build_app(), ["preflight"])` exits with code `0`, mentions `dltools.preflight`, and does not contain `M2 pending`.

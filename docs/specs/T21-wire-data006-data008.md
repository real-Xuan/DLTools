# T21: Wire `DATA006` & `DATA008` into Audit Registry & Non-Image Directory Support

## Goal
Register `DATA006_RULE` and `DATA008_RULE` in `get_audit_registry()` so CLI (`dlpreflight audit`, `dlpreflight rules`) and MCP (`tool_audit_dataset`, `tool_list_rules`) automatically run tabular and LLM JSONL checks, and ensure `DATA001` returns `Severity.INFO` (not `ERROR`) when a directory contains tabular/JSONL files without images.

## Allowed Files
- `src/dlpreflight/audit/__init__.py`
- `src/dlpreflight/audit/image_rules.py`
- `tests/test_render_and_cli.py`
- `tests/test_mcp_server.py`

## Dependencies & Constraints
- Keep `src/dlpreflight/core/` untouched (stdlib-only).
- Keep `import dlpreflight` free of eager `torch` imports.
- Do not break existing empty-directory behavior: a completely empty directory (0 images AND 0 tabular/JSONL files) must still return `Severity.ERROR` from `DATA001`.

## Exact Public Interface

In `src/dlpreflight/audit/__init__.py`:
- Import and export `DATA006_RULE` (from `.tabular_rules`) and `DATA008_RULE` (from `.jsonl_rules`) in `__all__`.
- Register all 5 built-in audit rules in `get_audit_registry()`:
  `DATA001_RULE`, `DATA002_RULE`, `DATA004_RULE`, `DATA006_RULE`, `DATA008_RULE`.

In `src/dlpreflight/audit/image_rules.py`:
- When `scanned_count == 0`, check if any non-hidden file with extension in `{".csv", ".npy", ".npz", ".jsonl"}` exists under `ctx.root`:
  - If present: return 1 `Finding(code="DATA001", severity=Severity.INFO, title="No image files found", summary="No image files were found; non-image dataset files are audited by other rules.", evidence=evidence, fix_hint="")`.
  - If absent (truly empty dataset directory): keep existing `Severity.ERROR` finding (`title="No dataset files found"`).

## Behavior & Edge Cases
- Running `audit_dataset(tmp_path)` on a directory containing only clean `train.jsonl` and `val.jsonl` returns `report.passed is True` (`DATA001`=`INFO`, `DATA008`=`PASS`).
- Running `audit_dataset(tmp_path)` on a directory containing only clean `train.csv` and `val.csv` returns `report.passed is True` (`DATA001`=`INFO`, `DATA006`=`PASS`).
- Running `audit_dataset(tmp_path)` on a truly empty directory still returns `report.passed is False` (`DATA001`=`ERROR`).
- `tool_list_rules(scope="audit")` returns sorted codes `["DATA001", "DATA002", "DATA004", "DATA006", "DATA008"]`.

## Acceptance Criteria (`pytest`)
In `tests/test_render_and_cli.py` and `tests/test_mcp_server.py`:
1. Update expected audit rule codes from `{"DATA001", "DATA002", "DATA004"}` to `{"DATA001", "DATA002", "DATA004", "DATA006", "DATA008"}` (and sorted `rules_run`).
2. Add an end-to-end test verifying `audit_dataset(tmp_path)` on a JSONL-only directory (`train.jsonl` + `val.jsonl`) returns `report.passed is True` with `DATA001` as `Severity.INFO` and `DATA008` as `Severity.PASS`.
3. Add a test verifying `tool_list_rules(scope="audit")` includes `DATA006` and `DATA008`.
4. `ruff check .` and `pytest` pass with 0 errors.

# AGENTS.md — Instructions for AI Coding Agents

This repository provides **DLPreflight 0.5.0**, a zero-lock-in preflight linter and runtime diagnostic toolkit for PyTorch and deep learning datasets.

## How Agents Should Use DLPreflight in User Projects

1. **Before running any training script**, run dataset audit in JSON mode so findings are machine-readable:
   ```bash
   dlpreflight audit <dataset_dir> --format json
   ```
   Check `report["passed"]` and inspect `findings` (`code`, `severity`, `title`, `summary`, `evidence`). Fix `ERROR`-level issues (corrupt files `DATA001`, train/val leakage `DATA002`, unseen evaluation classes `DATA005`, tabular quality `DATA006`, feature drift `DATA007`, and JSONL quality `DATA008`) before training. CSV/NumPy/Parquet checks are available in `DATA006`; Parquet requires `pip install dlpreflight[parquet]`.

2. **Before long GPU runs**, insert a non-invasive preflight check in Python:
   ```python
   import dlpreflight
   report = dlpreflight.preflight(model, train_loader, loss_fn)
   assert report.passed, report.to_dict()
   ```
   `dlpreflight.preflight()` restores model weights, `.grad`, `training`/`eval` mode, and RNG states automatically, including the `MODEL006` AMP stability and `MODEL007` architecture probes.
   A factory can also be run with `dlpreflight preflight file.py:factory`.

3. **When training diverges or produces NaN loss**, wrap the step with `dlpreflight.watch(model)` (`DOCTOR002`) or run `dlpreflight.find_lr(...)` (`DOCTOR001`) instead of guessing hyperparameters.

4. **Via MCP**: If connected to `dlpreflight mcp`, call `tool_list_rules` to discover active checks, `tool_audit_dataset` to inspect local datasets, `tool_run_preflight` to run model checks, and `tool_find_lr` / `tool_doctor` for learning-rate diagnostics.

Project-wide defaults belong in `[tool.dlpreflight]` in `pyproject.toml`, or
in a standalone `dlpreflight.toml`. Common options include `include`, `exclude`,
`plugins`, `fail_fast`, and `max_evidence`.

CI output is available with `--format sarif`, `--format github`, and
`--summary-md path.md`. HTML reports are interactive, offline single-file reports.

## Repository Architecture Guardrails (For Contributors & Agents Editing This Repo)

- `src/dlpreflight/core/` (`report.py`, `rule.py`, `runner.py`) MUST stay pure Python stdlib with zero third-party dependencies.
- `preflight` and `doctor` rules MUST NOT mutate user model weights, `.grad`, `training` mode, or RNG state.
- `audit` rules MUST stream files and cap `evidence` payloads to avoid memory spikes on large datasets.
- Run verification before finishing any change:
  ```bash
  ruff check src tests
  pytest -q
  ```

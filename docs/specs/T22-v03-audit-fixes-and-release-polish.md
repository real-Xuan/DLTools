# T22: v0.3.0 Audit Edge-Case Hardening, Docs/AISEO Sync & Release Polish

## Goal
Fix all post-T21 edge cases in `DATA006`, `DATA008`, and `DATA001`, resolve P0 packaging/documentation inaccuracies (`dockerfile`, `llms.txt`, `AGENTS.md`, `README*.md`, `docs/architecture.md`), and bump the package version consistently to `0.3.0` in a single release-ready PR.

## Allowed Files
- `src/dlpreflight/audit/tabular_rules.py`
- `src/dlpreflight/audit/jsonl_rules.py`
- `src/dlpreflight/audit/image_rules.py`
- `src/dlpreflight/__init__.py`
- `tests/test_audit_data001.py`
- `tests/test_audit_data006.py`
- `tests/test_audit_data008.py`
- `dockerfile`
- `.gitignore`
- `llms.txt`
- `AGENTS.md`
- `README.md`
- `README_zh.md`
- `docs/architecture.md`
- `pyproject.toml`
- `server.json`

## Dependencies & Constraints
- Keep `src/dlpreflight/core/` (`report.py`, `rule.py`, `runner.py`) completely untouched and pure Python stdlib.
- Keep `import dlpreflight` free of eager `torch`, `PIL`, or `mcp` imports.
- Keep each rule module flat, readable, and `<= 200` lines.
- All tests must remain deterministic, offline, and CPU-only.

## Part 1: Audit Rule Edge-Case Fixes

### 1.1 `src/dlpreflight/audit/tabular_rules.py` (`DATA006`)
1. **Do not flag 1-row / 1-non-missing-value CSV columns as constant**:
   - Only count a CSV column as constant when `distinct is not None and len(distinct) == 1 and (count - missing) >= 2` (matching the NumPy branch's `rows >= 2` behavior).
2. **Exclude non-finite values from `distinct`**:
   - When `not finite` (`NaN`, `Inf`, `-inf`), increment `non_finite` and `continue` so an all-`NaN` column is not also misclassified as a constant column.
3. **Unify `_split_for(path, root)` filename prefix parsing**:
   - Check `relative.parts[0].lower()` first (when `len(relative.parts) > 1`), then normalize `path.stem.lower().replace("-", "_").replace(".", "_").split("_", 1)[0]` so `train_features.csv` vs `val_features.csv` are properly recognized as `"train"` and `"val"` for cross-split schema drift detection.
4. **Prune hidden directories & deterministic ordering**:
   - Replace `ctx.root.rglob("*")` with `os.walk(ctx.root)` pruning `subdirs[:] = [d for d in subdirs if not d.startswith(".")]` and sorting discovered files deterministically.

### 1.2 `src/dlpreflight/audit/jsonl_rules.py` (`DATA008`)
1. **Support nested split directories in `_split_for(path, root)`**:
   - Inspect `path.relative_to(root).parts[:-1]` (checking top-level/ancestor folder names under `root` in `_SPLITS`) before falling back to filename stem prefix (`path.stem.lower().replace("-", "_").replace(".", "_").split("_", 1)[0]`). This ensures layouts like `train/shard_0/part.jsonl` vs `val/shard_0/part.jsonl` detect cross-split prompt leakage.
2. **Reject whitespace-only `"text"` records**:
   - In `_extract_text(record)`, require `isinstance(text, str) and bool(text.strip())` so `{"text": "   "}` is counted as `malformed_record_count`.
3. **Avoid false cross-split leakage on empty prompts**:
   - Compute `normalized_prompt = " ".join(prompt.split())` and only hash/check cross-split leakage when `normalized_prompt` is non-empty (so assistant-only chat records with empty prompt do not collide on `sha256("")`).
4. **Do not emit `PASS` on empty / blank `.jsonl` files**:
   - When `len(files) > 0` and `records_scanned == 0` (e.g., 0-byte or whitespace-only `.jsonl` file), return `Severity.WARN` with a clear summary and `fix_hint` noting that JSONL files contained zero records.

### 1.3 `src/dlpreflight/audit/image_rules.py` (`DATA001`)
- In the `scanned_count == 0` branch, replace `ctx.root.rglob("*")` with `os.walk(ctx.root)` pruning hidden directories (`subdirs[:] = [d for d in subdirs if not d.startswith(".")]`) so large `.git/` or `.venv/` directories are never traversed.

## Part 2: Packaging, Docs & AISEO Fixes + v0.3.0 Version Bump

1. **`dockerfile`**:
   - Change `CMD ["dltools", "--version"]` to `CMD ["dlpreflight", "--version"]`.
2. **`.gitignore`**:
   - Add `dlpreflight-report*.html` under `# Generated reports`.
3. **`llms.txt`**:
   - Fix `MODEL001`–`MODEL005` descriptions to match the real rules:
     - `MODEL001`: 1-batch overfit smoke test.
     - `MODEL002`: Initial loss finiteness and sanity vs. theoretical random baseline `ln(C)`.
     - `MODEL003`: Gradient flow check (`NaN`/`Inf`, disconnected `grad is None`, dead, and exploding gradients).
     - `MODEL004`: Binary search for maximum OOM-safe `batch_size` with safety margin.
     - `MODEL005`: DataLoader IO latency vs. forward/backward compute time ratio.
   - Add `DATA006` (tabular CSV/NumPy `NaN`/`Inf`, constant columns, high missingness, CSV schema drift) and `DATA008` (LLM SFT/JSONL corrupt lines, empty responses, cross-split prompt leakage, overlong records).
   - Fix Python API examples: use `report.passed` (not `report.ok`), `dlpreflight.preflight(model, train_loader, loss_fn)` (not `sample_batch`), and `dlpreflight.find_lr(model, train_loader, loss_fn)` (no `optimizer` argument).
4. **`AGENTS.md`**:
   - Fix `report["passed"]` / `report.passed` (instead of `report["ok"]` / `report.ok`) and `dlpreflight.preflight(model, train_loader, loss_fn)`.
   - Mention `DATA006`, `DATA008`, and MCP tool `tool_run_preflight`.
5. **`README.md` & `README_zh.md`**:
   - Fix Development section: `cd DLTools` (matching `git clone https://github.com/real-Xuan/DLTools.git`).
   - Update Installation wording to reflect PyPI (`pip install dlpreflight`) instead of "Install directly from GitHub".
   - Update version badge to `0.3.0` (including badge alt text `Version 0.3.0`).
   - Update Built-in Rule Catalog: mark `DATA006` as Implemented, add `DATA008` as Implemented, and mention `tool_run_preflight` in the MCP section.
6. **`docs/architecture.md`**:
   - Update `Audit` summary and Rule Taxonomy table to include `DATA006` and `DATA008`.
7. **Version Bump to `0.3.0`**:
   - Update version from `0.2.2` to `0.3.0` in `pyproject.toml`, `server.json` (both top-level `version` and `packages[0].version`), and `src/dlpreflight/__init__.py` (`__version__`).

## Acceptance Criteria (`pytest`)
1. In `tests/test_audit_data006.py`:
   - 1-row CSV (`a,b\n1,2\n`) passes with `constant_column_count == 0`.
   - All-`NaN` CSV column reports `non_finite_count >= 1` and `constant_column_count == 0`.
   - `train_features.csv` (`a,b`) vs `val_features.csv` (`a,c`) reports `Severity.ERROR` and `schema_mismatch is True`.
2. In `tests/test_audit_data008.py`:
   - Nested `train/shard_0/part.jsonl` vs `val/shard_0/part.jsonl` with identical prompt reports `Severity.ERROR` and `cross_split_leak_count >= 1`.
   - `{"text": "   "}` is flagged as `Severity.ERROR` with `malformed_record_count == 1`.
   - Empty / whitespace-only `train.jsonl` returns `Severity.WARN` with `records_scanned == 0`.
   - Assistant-only chat records across splits (empty prompt) do not trigger false `cross_split_leak_count`.
3. In `tests/test_audit_data001.py`:
   - Directory containing only hidden `.git/data.csv` still returns `Severity.ERROR` (truly empty visible dataset).
   - Directory containing visible `train.jsonl` returns `Severity.INFO`.
4. `ruff check .` and `pytest` pass with 0 errors, and `python -c "import sys, dlpreflight; assert dlpreflight.__version__ == '0.3.0'; assert 'torch' not in sys.modules"` succeeds.

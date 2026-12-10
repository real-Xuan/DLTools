# T24: v0.4.0 Mega-Package B — Parquet Support, `DATA007` Drift, `MODEL006` AMP Preflight & v0.4.0 Release

## Goal
Complete the v0.4.0 release in one cohesive PR:
1. Add optional streaming `.parquet` support to `DATA006` (lazy `pyarrow` extra, zero impact when absent) and recognize `.parquet` in `DATA001`.
2. Implement `DATA007` (`feature-drift`) for streaming cross-split (`train` vs `val`/`test`) numeric distribution drift detection and wire it into `get_audit_registry()`.
3. Implement `MODEL006` (`amp-stability`) for non-invasive PyTorch AMP (`bf16`/`fp16`) numerical overflow detection and wire it into `get_preflight_registry()`.
4. Fold two small T23 follow-up polish items (`max_evidence` pass-through in `audit_dataset`/`cli.py`, and Python 3.10 fallback TOML skipping unrelated section bodies).
5. Sync all user/agent docs (`README.md`, `README_zh.md`, `llms.txt`, `AGENTS.md`, `docs/architecture.md`) and bump the package version consistently to `0.4.0`.

## Allowed Files
- `pyproject.toml`
- `server.json`
- `src/dlpreflight/__init__.py`
- `src/dlpreflight/config.py`
- `src/dlpreflight/cli.py`
- `src/dlpreflight/audit/__init__.py`
- `src/dlpreflight/audit/image_rules.py`
- `src/dlpreflight/audit/tabular_io.py`
- `src/dlpreflight/audit/tabular_rules.py`
- `src/dlpreflight/audit/drift_rules.py`
- `src/dlpreflight/preflight/__init__.py`
- `src/dlpreflight/preflight/amp_rules.py`
- `tests/test_config.py`
- `tests/test_audit_data001.py`
- `tests/test_audit_data006.py`
- `tests/test_audit_data007.py`
- `tests/test_preflight_api.py`
- `tests/test_preflight_model006.py`
- `tests/test_render_and_cli.py`
- `tests/test_mcp_server.py`
- `README.md`
- `README_zh.md`
- `llms.txt`
- `AGENTS.md`
- `docs/architecture.md`

## Dependencies & Constraints
- Keep `src/dlpreflight/core/` (`report.py`, `rule.py`, `runner.py`, `render.py`) completely untouched and pure Python stdlib.
- Keep `import dlpreflight` free of eager `torch`, `PIL`, `mcp`, or `pyarrow` imports.
- Keep every new/modified module flat, readable, and `<= 200` lines.
- CI installs `pip install -e ".[dev,vision]"` (without `pyarrow`): any test that writes real `.parquet` files MUST use `pytest.importorskip("pyarrow")`, while missing-`pyarrow` fallback tests MUST run unconditionally via `monkeypatch`.
- All `pytest` tests must remain deterministic, offline, and CPU-only (`pytest.importorskip("torch")` where PyTorch is required).

## Part 1: Shared Tabular I/O Helper (`src/dlpreflight/audit/tabular_io.py`) & Optional Parquet in `DATA006` / `DATA001`

### 1.1 `pyproject.toml`
- Add optional extra: `parquet = ["pyarrow>=14.0"]`.
- Update `all` extra to `["dlpreflight[vision,torch,mcp,parquet]"]`.

### 1.2 `src/dlpreflight/audit/tabular_io.py`
Create a small shared helper (`<= 120` lines) used by both `DATA006` and `DATA007`:
- `SPLITS = {"train": "train", "val": "val", "valid": "val", "test": "test"}`
- `MISSING_TOKENS = {"", "na", "null", "none"}`
- `split_for_tabular(path: Path, root: Path) -> str`: check ancestor/top-level folder names under `root` in `SPLITS`, then fallback to normalized filename stem prefix (`path.stem.lower().replace("-", "_").replace(".", "_").split("_", 1)[0]`), defaulting to `"default"`.
- `iter_tabular_files(root: Path, extensions: set[str]) -> list[Path]`: `os.walk(root)` pruning hidden directories (`not name.startswith(".")`) and hidden files, returning sorted paths.
- `load_pyarrow_parquet() -> Any | None`: lazily import `pyarrow.parquet` via `optional_import("pyarrow.parquet", "pip install dlpreflight[parquet]")`, returning `None` on `ImportError`.
- `scan_parquet_stats(path: Path, pq_module: Any) -> tuple[tuple[str, ...], list[tuple[str, int, int, int, set[str] | None]]]`: stream via `pq_module.ParquetFile(path)` and `iter_batches(batch_size=8192)`, computing `(column, count, missing, non_finite, distinct)` per column without loading the full table into RAM.

### 1.3 `src/dlpreflight/audit/tabular_rules.py` (`DATA006`) & `src/dlpreflight/audit/image_rules.py` (`DATA001`)
- In `image_rules.py` (`DATA001`): include `".parquet"` in `non_image_extensions` so Parquet-only dataset directories emit `Severity.INFO` instead of `Severity.ERROR`.
- In `tabular_rules.py` (`DATA006`):
  - Discover `{".csv", ".npy", ".npz", ".parquet"}` via `iter_tabular_files`.
  - When `.parquet` files are present:
    - Call `load_pyarrow_parquet()` once lazily.
    - If `pyarrow` is unavailable: count skipped files in `parquet_skipped_count`. If there are no CSV/NumPy files (`files_scanned == 0` and `parquet_skipped_count > 0`), return `Finding("DATA006", Severity.INFO, "Parquet inspection skipped", "pyarrow is required to inspect Parquet files.", {"files_scanned": 0, "parquet_available": False, "parquet_skipped_count": parquet_skipped_count}, "Install with: pip install dlpreflight[parquet]")`. If CSV/NumPy files were also scanned, include `"parquet_available": False` and `"parquet_skipped_count"` in `evidence`.
    - If `pyarrow` is available: stream each `.parquet` file via `scan_parquet_stats`, feed its `(split, columns)` into cross-split `schema_mismatch` detection, and apply the exact same `non_finite`, `constant_column` (`count - missing >= 2`), and `high_missing` logic as CSV. Catch read/corrupt errors into `unreadable_count`.

## Part 2: `DATA007` — Cross-Split Numeric Feature Drift (`src/dlpreflight/audit/drift_rules.py`)

### Exact Public Interface
```python
def check_feature_drift(
    ctx: AuditContext,
    *,
    warn_zscore: float = 0.5,
    error_zscore: float = 1.5,
    min_samples_per_split: int = 10,
) -> list[Finding]: ...

DATA007_RULE = RuleSpec(
    code="DATA007",
    name="feature-drift",
    scope="audit",
    description="Detect numeric feature distribution drift between train and val/test splits.",
    fn=check_feature_drift,
)
```

### Behavior & Edge Cases
- Validate once at entrypoint:
  - `warn_zscore` and `error_zscore`: finite numbers (not `bool`), `0.0 < warn_zscore <= error_zscore`.
  - `min_samples_per_split`: `int >= 2` (not `bool`).
  - Raise `ValueError` on invalid arguments.
- Discover `{".csv", ".npy", ".npz", ".parquet"}` via `iter_tabular_files` and group by `split_for_tabular(path, ctx.root)`.
- Skip cleanly with `Severity.INFO` (title `"Feature drift check skipped"`) if no tabular files exist, or if `"train"` is missing, or if neither `"val"` nor `"test"` is present.
- **Strict Split Isolation & Streaming Memory**:
  - Maintain per-split, per-column online Welford moments `(n, mean, m2)` independently for `"train"`, `"val"`, and `"test"`. Never mix split statistics.
  - Stream CSV rows one-by-one (ignoring missing tokens, non-numeric strings, and non-finite floats).
  - For `.npy` / `.npz` 2D numeric arrays, update each column `f"{name}[{idx}]"` using finite values only via parallel Welford / Chan variance merge.
  - For `.parquet`, stream via `iter_batches(batch_size=8192)` when `pyarrow` is installed (skip gracefully if absent).
- For each eval split in `("val", "test")` and each column present in both `"train"` and that eval split with `n_train >= min_samples_per_split` and `n_eval >= min_samples_per_split`:
  - Compute sample variance `var = m2 / (n - 1)` for each split and `pooled_std = math.sqrt((var_train + var_eval) / 2.0)`.
  - Compute standardized mean shift (Cohen's d):
    - If `pooled_std > 1e-12`: `drift_score = abs(mean_eval - mean_train) / pooled_std`.
    - Else if `abs(mean_eval - mean_train) <= 1e-12`: `drift_score = 0.0`.
    - Else (constant train shifted to different constant eval): `drift_score = 999999.0` (strictly finite JSON-safe float).
- If `columns_compared == 0`: return `Severity.INFO` (`"No comparable numeric columns found"`).
- Severity:
  - `max_drift_score >= error_zscore` -> `Severity.ERROR`
  - `max_drift_score >= warn_zscore` -> `Severity.WARN`
  - Otherwise -> `Severity.PASS`
- `evidence` (strictly JSON-safe & bounded by `ctx.max_evidence`):
  - `files_scanned`, `splits`, `columns_compared`, `drifted_feature_count`, `max_drift_score` (rounded to 4 decimals), `drifted_features` (sorted descending by `drift_score`, capped at `ctx.max_evidence`, each entry `{"split", "feature", "train_mean", "eval_mean", "drift_score"}`).
- Wire `DATA007_RULE` and `check_feature_drift` into `src/dlpreflight/audit/__init__.py` (`get_audit_registry()` now has 7 rules: `DATA001`, `DATA002`, `DATA003`, `DATA004`, `DATA006`, `DATA007`, `DATA008`).

## Part 3: `MODEL006` — PyTorch AMP Numerical Stability Preflight (`src/dlpreflight/preflight/amp_rules.py`)

### Exact Public Interface
```python
def check_amp_stability(
    ctx: PreflightContext,
    *,
    dtype: str | None = None,
) -> list[Finding]: ...

MODEL006_RULE = RuleSpec(
    code="MODEL006",
    name="amp-stability",
    scope="preflight",
    description="Probe forward outputs and gradients under PyTorch AMP (bf16/fp16) for numerical overflow.",
    fn=check_amp_stability,
)
```

### Behavior & Edge Cases
- Validate `dtype` once at entrypoint: must be `None` or one of `{"bf16", "bfloat16", "fp16", "float16"}` (case-insensitive); otherwise raise `ValueError`.
- Lazily import `torch` via `optional_import("torch", "pip install dlpreflight[torch]")`.
- Resolve `device = ctx.resolve_device()`.
  - Default dtype when `dtype is None`: `"float16"` on `"cuda"`, `"bfloat16"` on `"cpu"` (and `"bfloat16"` otherwise).
  - Map to `torch.bfloat16` or `torch.float16`.
- Run completely inside `with preserve_state(ctx.model):` (strictly zero weight/grad/mode/RNG mutation):
  - `inputs, targets = ctx.move_to_device(ctx.sample_batch())`
  - `ctx.model.zero_grad(set_to_none=True)`
  - Execute forward + loss inside `with torch.amp.autocast(device_type=device.type, dtype=torch_dtype):`.
  - If `torch.amp.autocast` raises `RuntimeError` due to unsupported device/dtype on the host backend, return `Severity.INFO` (`"AMP stability check skipped"`).
  - Check recursively whether any tensor in `outputs` has non-finite values (`output_non_finite`), whether `loss` is non-finite (`loss_non_finite`), and if `loss` is finite and `loss.requires_grad`, run `loss.backward()` and check all `requires_grad` parameters for non-finite `.grad` (`non_finite_grad_count` and `non_finite_grad_params` capped at `ctx.max_evidence`).
- Severity:
  - If `output_non_finite` or `loss_non_finite` or `non_finite_grad_count > 0` -> `Severity.ERROR` with actionable `fix_hint` (suggest `bfloat16`, checking `exp`/`softmax`/large logit scales, or keeping sensitive ops in FP32).
  - Else -> `Severity.PASS`.
- Evidence: `device_type`, `amp_dtype`, `output_non_finite`, `loss_non_finite`, `non_finite_grad_count`, `non_finite_grad_params`.
- Wire `MODEL006_RULE` into `src/dlpreflight/preflight/__init__.py` (`get_preflight_registry()` now has 6 rules: `MODEL001`–`MODEL006`).

## Part 4: T23 Polish Follow-Ups
1. `src/dlpreflight/audit/__init__.py` & `src/dlpreflight/cli.py`:
   - Add `max_evidence: int = 20` keyword parameter to `audit_dataset(...)` and pass it to `AuditContext(root, max_evidence=max_evidence)`.
   - In `cli.py` `audit` command, pass `max_evidence=config.max_evidence` to `audit_dataset(...)`.
2. `src/dlpreflight/config.py`:
   - In `_parse_toml` (Python 3.10 fallback), when `section not in {(), ("dlpreflight",), ("tool", "dlpreflight")}` and the line is not a `[...]` section header, skip the line immediately (`continue`) so unrelated sections containing multiline strings or complex TOML syntax in a user's `pyproject.toml` never cause false parse errors.

## Part 5: v0.4.0 Docs / AISEO Sync & Version Bump
1. Bump version from `0.3.0` to `0.4.0` in:
   - `pyproject.toml`
   - `server.json` (both top-level `version` and `packages[0].version`)
   - `src/dlpreflight/__init__.py` (`__version__`)
2. Sync `README.md`, `README_zh.md`, `llms.txt`, `AGENTS.md`, and `docs/architecture.md`:
   - Update version badge to `0.4.0`.
   - Document `[tool.dlpreflight]` / `dlpreflight.toml` configuration, executable `dlpreflight preflight file.py:factory`, MCP `tool_find_lr`, and `dlpreflight[parquet]` extra.
   - Update rule catalogs to mark all 15 built-in rules as implemented: `DATA001`, `DATA002`, `DATA003`, `DATA004`, `DATA006` (CSV/NumPy/Parquet), `DATA007`, `DATA008`, `MODEL001`–`MODEL006`, `DOCTOR001`, `DOCTOR002`.

## Acceptance Criteria (`pytest`)
1. `tests/test_audit_data006.py`:
   - Missing `pyarrow` (monkeypatched) on Parquet-only directory returns `Severity.INFO` with `parquet_available is False` and `parquet_skipped_count == 1`.
   - With `pytest.importorskip("pyarrow")`, real `.parquet` files test PASS, `NaN` ERROR, constant/high-missing WARN, and cross-split schema mismatch ERROR.
2. `tests/test_audit_data001.py`:
   - Visible `train.parquet` returns `Severity.INFO`.
3. `tests/test_audit_data007.py`:
   - Clean `train.csv` vs `val.csv` from similar distribution -> `Severity.PASS`.
   - Shifted `val.csv` mean (`drift_score >= 1.5`) -> `Severity.ERROR`, bounded `drifted_features`.
   - Moderate shift (`0.5 <= drift_score < 1.5`) -> `Severity.WARN`.
   - Zero-variance shift (train all `0.0`, val all `5.0`) -> `Severity.ERROR` with finite `drift_score`.
   - Single split (`train.csv` only) or insufficient rows (`< min_samples_per_split`) -> `Severity.INFO`.
   - NumPy `.npy` / `.npz` cross-split drift detected cleanly; invalid thresholds raise `ValueError`.
4. `tests/test_preflight_model006.py`:
   - Healthy small MLP on CPU (`bfloat16`) -> `Severity.PASS`, and verifies `preserve_state` (weights, `.grad`, modes, RNG untouched).
   - Model producing overflow (`torch.exp(x * 100.0)` or explicit `inf`/`nan` under autocast) -> `Severity.ERROR` with `output_non_finite` or `loss_non_finite` or `non_finite_grad_count > 0`.
   - Invalid `dtype` raises `ValueError`.
5. `tests/test_config.py`:
   - Python 3.10 fallback parser skips multiline `"""..."""` strings in unrelated `[project]` sections and still parses `[tool.dlpreflight]`.
6. Update expected rule lists in `tests/test_render_and_cli.py`, `tests/test_mcp_server.py`, and `tests/test_preflight_api.py` to include `DATA007` and `MODEL006`.
7. `ruff check .` and `pytest` pass with 0 errors, and `python -c "import sys, dlpreflight; assert dlpreflight.__version__ == '0.4.0'; assert not ({'torch', 'PIL', 'mcp', 'pyarrow'} & set(sys.modules))"` succeeds.

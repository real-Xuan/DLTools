# T19: `DATA006` — Tabular CSV & NumPy Numeric Quality Checker

## Goal
Implement rule `DATA006` to detect `NaN`/`Inf` values, constant (zero-variance) columns, high missing-value columns, and cross-split CSV schema mismatches in `.csv`, `.npy`, and `.npz` datasets.

## Allowed Files
- `src/dlpreflight/audit/tabular_rules.py`
- `tests/test_audit_data006.py`

## Dependencies & Constraints
- Import `Finding`, `RuleSpec`, `Severity` from `dlpreflight.core`; `AuditContext` from `dlpreflight.audit.context`.
- Use Python stdlib (`csv`, `math`, `pathlib`) + `numpy` only (no `pandas` or `torch`).
- Keep `src/dlpreflight/core/` untouched and keep `tabular_rules.py` concise (`<= 200` lines).
- Stream CSV rows line-by-line (never load entire CSV into RAM as a full list of rows); load `.npy`/`.npz` with `allow_pickle=False`.
- Cap all list fields in `evidence` to `ctx.max_evidence` and always include exact counts.
- Validate thresholds once at entrypoint (`0.0 < warn_missing_ratio <= 1.0`, finite).

## Exact Public Interface

In `src/dlpreflight/audit/tabular_rules.py`:
```python
def check_tabular_quality(
    ctx: AuditContext,
    *,
    warn_missing_ratio: float = 0.3,
) -> list[Finding]: ...

DATA006_RULE = RuleSpec(
    code="DATA006",
    name="tabular-quality",
    scope="audit",
    description="Detect NaN/Inf values, constant columns, high missingness, and CSV schema drift.",
    fn=check_tabular_quality,
)
```

## Behavior & Edge Cases
- Discover `.csv`, `.npy`, `.npz` files recursively under `ctx.root` (ignoring hidden files/directories starting with `.`). Infer split from top-level dir (`train`, `val`, `valid` -> `val`, `test`) or filename stem (`train.*`, `val.*`, `valid.*`, `test.*`), defaulting to `"default"`.
- **No tabular files found**: return 1 `Finding(code="DATA006", severity=Severity.INFO, title="No tabular files found", ...)` with `evidence={"files_scanned": 0}`.
- **CSV files** (streamed via `csv.DictReader`):
  - Track per-column `missing_count` (empty/whitespace/`na`/`null`/`none`), `non_finite_count` (`nan`/`inf`/`-inf` when parsed as float), and distinct non-missing values (stop tracking distinct set once `len > 2` to keep memory O(1) per column!).
  - Track header column tuple per file to detect **cross-split schema mismatch** (when `>= 2` CSV files across different splits have differing column names/order).
- **NumPy `.npy` / `.npz` files**:
  - Load with `np.load(path, allow_pickle=False)` (catch `ValueError`/`OSError` as unreadable error).
  - For numeric dtypes, check `np.isnan` / `np.isinf`; for 2D numeric arrays with `rows >= 2`, check zero-variance columns (`np.nanmin == np.nanmax`).
- **Severity aggregation**:
  - Any `non_finite_count > 0`, `unreadable_count > 0`, or `schema_mismatch` -> `Severity.ERROR`.
  - Else any `constant_columns` or `high_missing_columns` (`missing_ratio >= warn_missing_ratio`) -> `Severity.WARN`.
  - Else -> `Severity.PASS`.
- `evidence` keys: `files_scanned`, `non_finite_count`, `schema_mismatch`, `unreadable_count`, `constant_columns`, `high_missing_columns`, `sample_issues` (capped at `ctx.max_evidence`).

## Acceptance Criteria (`pytest`)
In `tests/test_audit_data006.py`:
1. Clean `train.csv` + `val.csv` with identical headers -> `Severity.PASS`.
2. CSV containing `NaN` or `Inf` -> `Severity.ERROR`, `non_finite_count >= 1`.
3. CSV with a constant column (all `"1"` across 5 rows) or >= 30% missing values -> `Severity.WARN`.
4. `train.csv` (`a,b`) vs `val.csv` (`a,c`) -> `Severity.ERROR`, `schema_mismatch is True`.
5. `.npy` array containing `float("nan")` -> `Severity.ERROR`; clean `.npz` -> `Severity.PASS`.
6. Empty directory or image-only directory -> `Severity.INFO`, `files_scanned == 0`.
7. Invalid `warn_missing_ratio` (`0.0`, `1.5`, `nan`) raises `ValueError`.

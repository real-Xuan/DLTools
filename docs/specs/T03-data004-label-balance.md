# T03: `DATA004` — Class Imbalance, Empty Class, and Singleton Class Detector

## Goal
Implement rule `DATA004` to surface severe class imbalance, empty class folders, and classes with too few samples to stratify across splits.

## Allowed Files
- `src/dltools/audit/label_rules.py`
- `tests/test_audit_data004.py`

## Dependencies & Constraints
- Import `Finding`, `RuleSpec`, `Severity` from `dltools.core`.
- Import `AuditContext` from `dltools.audit.context`.
- Pure Python stdlib + `AuditContext` only (no PyTorch or Pillow required).
- Validate threshold parameters once (`warn_ratio >= 1.0`, `error_ratio >= warn_ratio`).

## Exact Public Interface

In `src/dltools/audit/label_rules.py`:
```python
def check_label_balance(
    ctx: AuditContext,
    *,
    warn_ratio: float = 10.0,
    error_ratio: float = 50.0,
) -> list[Finding]: ...

DATA004_RULE = RuleSpec(
    code="DATA004",
    name="label-balance",
    scope="audit",
    description="Detect empty classes, singleton classes, and severe class imbalance.",
    fn=check_label_balance,
)
```

## Behavior & Edge Cases
- Inspect class counts per split (`split -> {label: count}`) and globally across labeled records (`label != "unlabeled"`).
- Also detect **empty class directories** under `<root>/<split>/<class>/` (or `<root>/<class>/` when no splits) that contain 0 matching dataset files:
  - Any empty class directory -> include in `evidence["empty_classes"]` and raise severity to at least `Severity.WARN`.
- **Unlabeled dataset** (no labeled class folders found): return 1 `Finding` with `Severity.INFO` stating label balance check was skipped for unlabeled layout.
- **Singleton class** (a class with `count == 1`): include in `evidence["singleton_classes"]` and raise severity to at least `Severity.WARN` (cannot split cleanly into train/val).
- **Imbalance ratio** (`max_count / min_count` among non-empty classes):
  - `ratio >= error_ratio` -> `Severity.ERROR`
  - `ratio >= warn_ratio` -> `Severity.WARN`
  - Otherwise (and no empty/singleton classes) -> `Severity.PASS`
- `evidence` must include: `class_counts`, `num_classes`, `imbalance_ratio` (rounded to 2 decimals), `empty_classes`, `singleton_classes`.

## Acceptance Criteria (`pytest`)
In `tests/test_audit_data004.py`:
1. Balanced classes (`10` vs `10`) -> `Severity.PASS`, `imbalance_ratio == 1.0`.
2. Moderate imbalance (`12` vs `1` or ratio `>= 10.0` and `< 50.0`) -> `Severity.WARN`.
3. Extreme imbalance (`60` vs `1`) -> `Severity.ERROR`.
4. Empty class folder present -> `Severity.WARN` with folder name in `evidence["empty_classes"]`.
5. Flat unlabeled directory -> `Severity.INFO`.

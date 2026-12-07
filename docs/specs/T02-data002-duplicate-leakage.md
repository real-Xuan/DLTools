# T02: `DATA002` — Cross-Split Exact & Perceptual Duplicate Leakage Detector

## Goal
Implement rule `DATA002` to catch data leakage where identical (SHA-256) or near-duplicate (64-bit dHash) files appear across different dataset splits (`train` vs `val` vs `test`).

## Allowed Files
- `src/dltools/audit/leakage_rules.py`
- `tests/test_audit_data002.py`

## Dependencies & Constraints
- Import `Finding`, `RuleSpec`, `Severity` from `dltools.core`.
- Import `AuditContext` from `dltools.audit.context`.
- Stream file bytes in `64 KiB` chunks when computing SHA-256 (never `path.read_bytes()` on large files).
- For perceptual dHash (`9x8` grayscale horizontal gradient -> 64-bit integer), import `PIL.Image` lazily via `optional_import`; if `Pillow` is missing, still run exact SHA-256 detection and record `"perceptual_enabled": False` in `evidence`.
- Cap `evidence["sample_pairs"]` to `ctx.max_evidence` items.

## Exact Public Interface

In `src/dltools/audit/leakage_rules.py`:
```python
def compute_sha256(path: Path, chunk_size: int = 65536) -> str: ...
def compute_dhash(path: Path, hash_size: int = 8) -> int | None: ...
def hamming_distance(a: int, b: int) -> int: ...

def check_cross_split_leakage(
    ctx: AuditContext,
    *,
    max_hamming_distance: int = 4,
) -> list[Finding]: ...

DATA002_RULE = RuleSpec(
    code="DATA002",
    name="cross-split-leakage",
    scope="audit",
    description="Detect exact and near-duplicate files shared across train/val/test splits.",
    fn=check_cross_split_leakage,
)
```

## Behavior & Edge Cases
- **Single-split dataset** (all records have the same `split`, e.g. `"default"`): return 1 `Finding` with `Severity.INFO` noting cross-split leakage check requires >= 2 splits.
- **Exact cross-split duplicates** (same SHA-256 in >= 2 splits, e.g. `train` and `val`): emit `Finding` with `Severity.ERROR`, `code="DATA002"`.
- **Near-duplicate cross-split matches** (different SHA-256, `hamming_distance <= max_hamming_distance` across splits): emit `Finding` with `Severity.WARN` (or combine counts clearly in `evidence`: `exact_leak_count`, `near_leak_count`, `sample_pairs`). If `exact_leak_count > 0`, overall finding severity MUST be `Severity.ERROR`.
- **Same-split duplicates**: do NOT flag as cross-split leakage (keep noise low); optionally record `within_split_exact_dups` count in `evidence`.
- **No leakage across >= 2 splits**: return 1 `Finding` with `Severity.PASS`, `code="DATA002"`.
- Unreadable/corrupt images during `compute_dhash` should return `None` cleanly (handled by `DATA001`), without crashing `DATA002`.

## Acceptance Criteria (`pytest`)
In `tests/test_audit_data002.py`:
1. Identical image copied into `train/a/` and `val/a/` -> `Severity.ERROR`, `exact_leak_count >= 1`.
2. Re-saved / slightly brightness-adjusted copy across `train/` and `test/` (with Pillow) -> flagged as near-duplicate (`WARN` or `ERROR`).
3. Duplicate inside `train/` only -> `Severity.PASS` (no false cross-split alarm).
4. Single-split directory -> `Severity.INFO`.
5. Distinct images across `train/` and `val/` -> `Severity.PASS`.

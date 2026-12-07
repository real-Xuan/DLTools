# T15: Top-Level Exports (`find_lr`, `watch`) & v0.2 Bilingual README Sync

## Goal
Expose `find_lr` and `watch` cleanly from top-level `dltools` without eagerly importing PyTorch, and update `README.md` and `README_zh.md` to accurately document the shipped M1 (`audit`), M2 (`preflight`), and M3 (`doctor` + `mcp`) features.

## Allowed Files
- `src/dltools/__init__.py`
- `README.md`
- `README_zh.md`

## Dependencies & Constraints
- Top-level `import dltools` MUST remain PyTorch-free (use thin lazy wrapper functions or `__getattr__` so importing `dltools` never triggers `import torch`).
- Keep `src/dltools/core/` untouched.
- Update the Rule Catalog status table in both `README.md` and `README_zh.md` so `DATA001`/`DATA002`/`DATA004`, `MODEL001`–`MODEL005`, `DOCTOR001`/`DOCTOR002`, and `dltools mcp` reflect real implemented status rather than `M0` / `Spec ready`.

## Exact Public Interface
In `src/dltools/__init__.py`:
- Keep existing core exports (`Finding`, `Report`, `RuleRegistry`, `RuleSpec`, `Severity`, `run_rules`, `preflight`) and add `audit_dataset`, `find_lr`, `watch` to `__all__` (all optional-dependency entrypoints loaded lazily).

## Behavior & Edge Cases
- `python -c "import sys, dltools; assert 'torch' not in sys.modules"` passes cleanly.
- `dltools.audit_dataset`, `dltools.preflight`, `dltools.find_lr`, and `dltools.watch` are all directly accessible from `import dltools`.

## Acceptance Criteria (`pytest`)
- Existing `pytest` suite and `ruff check .` pass with 0 errors.
- Top-level `import dltools` does not import `torch`.

## Spec Reference

- Task Spec: `docs/specs/Txx-...md`

## Summary of Changes

- What rule or capability was added/changed?
- Which files were modified?

## Verification

- [ ] `ruff check .` passes with 0 issues
- [ ] `pytest` passes on CPU without network access
- [ ] `src/dlpreflight/core/` remains Python stdlib-only (no unintended contract changes)
- [ ] ML safety verified (no model/RNG mutation in `preflight`; streaming/bounded memory in `audit`; bounded `evidence` payloads)

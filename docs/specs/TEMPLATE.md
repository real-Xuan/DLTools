# Task Spec Template (`Txx`)

## Goal
One-sentence summary of the rule or component to implement.

## Allowed Files
List the exact files the implementer may create or modify (keep to 1–3 files):
- `src/dltools/...`
- `tests/test_...py`

## Dependencies & Constraints
- Existing contracts to import (e.g. `dltools.core.Finding`, `Severity`, `RuleSpec`).
- Optional imports policy (`optional_import` if outside core).
- Memory/runtime constraints (e.g. streaming I/O, bounded `evidence` sample size).

## Exact Public Interface
Specify exact dataclasses, types, function names, and signatures.

## Behavior & Edge Cases
List expected `Finding` severity rules (`PASS` / `INFO` / `WARN` / `ERROR`), boundary conditions, and error handling.

## Acceptance Criteria (`pytest`)
Concrete test cases that must pass offline on CPU via `pytest` and `ruff check .`.

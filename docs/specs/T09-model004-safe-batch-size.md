# T09: `MODEL004` — Binary Search for Max OOM-Safe `batch_size`

## Goal
Implement rule `MODEL004` to find the maximum OOM-safe `batch_size` via exponential growth + binary search with a configurable safety margin, without polluting model state or leaking GPU cache.

## Allowed Files
- `src/dltools/preflight/memory_rules.py`
- `tests/test_preflight_model004.py`

## Dependencies & Constraints
- Import `Finding`, `RuleSpec`, `Severity` from `dltools.core`; `PreflightContext`, `preserve_state` from `dltools.preflight.context`; lazy `torch` via `optional_import`.
- Validate parameters once (`start_batch_size >= 1`, `max_batch_size >= start_batch_size`, `0.0 < safety_factor <= 1.0`).
- Wrap default probes in `with preserve_state(ctx.model):` and call `torch.cuda.empty_cache()` after OOM on CUDA.
- Support optional `probe_fn: Callable[[int], None] | None = None` for deterministic CPU-only unit tests.

## Exact Public Interface
```python
def check_max_safe_batch_size(
    ctx: PreflightContext,
    *,
    start_batch_size: int = 1,
    max_batch_size: int = 256,
    safety_factor: float = 0.85,
    probe_fn: Callable[[int], None] | None = None,
) -> list[Finding]: ...

MODEL004_RULE = RuleSpec(
    code="MODEL004",
    name="safe-batch-size",
    scope="preflight",
    description="Binary search for the maximum OOM-safe batch size with a safety margin.",
    fn=check_max_safe_batch_size,
)
```

## Behavior & Edge Cases
- Exponential doubling up to `max_batch_size`, then binary search `(low, high)` on OOM (`torch.cuda.OutOfMemoryError` or `RuntimeError` containing `"out of memory"`).
- `recommended_batch_size = max(1, int(math.floor(max_passing_batch_size * safety_factor)))`.
- `start_batch_size` OOMs -> `ERROR`; sample batch size > `recommended_batch_size` -> `WARN`; else `PASS`.
- `evidence`: `max_passing_batch_size`, `recommended_batch_size`, `oom_batch_size`, `safety_factor`, `probes_run`.

## Acceptance Criteria (`pytest`)
In `tests/test_preflight_model004.py` (`torch = pytest.importorskip("torch")`):
1. Simulated OOM for `bs > 37` -> `max_passing_batch_size == 37`, `recommended_batch_size == 31`.
2. Simulated OOM at `bs == 1` -> `ERROR`, `recommended_batch_size == 0`.
3. Sample batch `16` with OOM for `bs > 10` -> `WARN`.
4. Real CPU model probe (`max_batch_size=8`) -> `PASS`, weights/RNG untouched.
5. Invalid parameters raise `ValueError`.

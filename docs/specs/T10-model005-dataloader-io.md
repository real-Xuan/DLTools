# T10: `MODEL005` — DataLoader IO Throughput vs. Model Step Latency

## Goal
Implement rule `MODEL005` to measure DataLoader fetch/transfer latency against model forward+backward compute latency and flag GPU/compute starvation caused by slow data loading.

## Allowed Files
- `src/dltools/preflight/io_rules.py`
- `tests/test_preflight_model005.py`

## Dependencies & Constraints
- Import `Finding`, `RuleSpec`, `Severity` from `dltools.core`; `PreflightContext`, `preserve_state` from `dltools.preflight.context`; lazy `torch` via `optional_import`.
- Validate parameters once (`num_batches >= 1`, `0.0 < warn_ratio < 1.0`, `warn_ratio <= error_ratio <= 1.0`).
- Wrap in `with preserve_state(ctx.model):` and sync CUDA when on GPU. Keep module `<= 200` lines.

## Exact Public Interface
```python
def check_dataloader_io(
    ctx: PreflightContext,
    *,
    num_batches: int = 5,
    warn_ratio: float = 0.4,
    error_ratio: float = 0.7,
) -> list[Finding]: ...

MODEL005_RULE = RuleSpec(
    code="MODEL005",
    name="dataloader-io",
    scope="preflight",
    description="Compare DataLoader IO latency against model forward/backward step time.",
    fn=check_dataloader_io,
)
```

## Behavior & Edge Cases
- Consume 1 warmup batch, then time up to `num_batches` batches separating `io_s` (fetch + `move_to_device`) vs `compute_s` (forward + backward).
- `io_ratio = io_s_total / (io_s_total + compute_s_total)`.
- `io_ratio >= error_ratio` -> `ERROR`; `io_ratio >= warn_ratio` -> `WARN`; else `PASS` (or `INFO` if 0 batches).
- `evidence`: `batches_timed`, `mean_io_ms`, `mean_compute_ms`, `io_ratio`.

## Acceptance Criteria (`pytest`)
In `tests/test_preflight_model005.py` (`torch = pytest.importorskip("torch")`):
1. Fast in-memory dataloader -> valid timing fields in `evidence`.
2. Slow dataloader (`time.sleep(0.02)` per batch) -> `ERROR` (or `>= WARN`) with `io_ratio >= 0.7`.
3. Single-batch dataloader does not crash.
4. Model weights, mode, `.grad`, and RNG restored.
5. Invalid thresholds raise `ValueError`.

# T06: `MODEL001` — 1-Batch Overfit Smoke Test

## Goal
Implement rule `MODEL001` to verify that a PyTorch model can meaningfully decrease loss on a single batch before launching a full training run, without mutating the user's model or RNG state.

## Allowed Files
- `src/dltools/preflight/overfit_rules.py`
- `tests/test_preflight_model001.py`

## Dependencies & Constraints
- Import `Finding`, `RuleSpec`, `Severity` from `dltools.core`; `PreflightContext`, `preserve_state` from `dltools.preflight.context`; lazy `torch` via `optional_import`.
- Validate parameters once (`steps >= 1`, `lr > 0`, `0.0 < min_drop_ratio <= 1.0`, finite).
- Wrap all training steps inside `with preserve_state(ctx.model):`. Keep module `<= 200` lines.

## Exact Public Interface
```python
def check_overfit_one_batch(
    ctx: PreflightContext,
    *,
    steps: int = 20,
    lr: float = 1e-2,
    min_drop_ratio: float = 0.5,
) -> list[Finding]: ...

MODEL001_RULE = RuleSpec(
    code="MODEL001",
    name="overfit-one-batch",
    scope="preflight",
    description="Verify the model can overfit a single batch without state mutation.",
    fn=check_overfit_one_batch,
)
```

## Behavior & Edge Cases
- Inside `preserve_state(ctx.model)`: set `model.train()`, run `steps` of `AdamW(trainable_params, lr=lr)` on `ctx.sample_batch()`, stop early on non-finite loss.
- `drop_ratio = (initial_loss - final_loss) / max(abs(initial_loss), 1e-12)`.
- No trainable params / non-finite loss / backward failure / `final_loss >= initial_loss` -> `ERROR`; `0 < drop_ratio < min_drop_ratio` -> `WARN`; else `PASS`.
- `evidence`: `steps_run`, `initial_loss`, `final_loss`, `drop_ratio`.

## Acceptance Criteria (`pytest`)
In `tests/test_preflight_model001.py` (`torch = pytest.importorskip("torch")`):
1. Simple MLP on synthetic batch -> `PASS`, `final_loss < initial_loss`.
2. Frozen model (`requires_grad=False`) -> `ERROR`.
3. Detached / `NaN` loss -> `ERROR`.
4. Weights, `eval()` mode, and RNG state remain identical after call.
5. Invalid hyperparameters raise `ValueError`.

# T08: `MODEL003` — Gradient Flow & Dead/Disconnected Parameter Check

## Goal
Implement rule `MODEL003` to inspect parameter gradients after a single forward/backward pass and catch `NaN`/`Inf`, disconnected (`grad is None`), vanishing/dead, or exploding gradients.

## Allowed Files
- `src/dltools/preflight/grad_rules.py`
- `tests/test_preflight_model003.py`

## Dependencies & Constraints
- Import `Finding`, `RuleSpec`, `Severity` from `dltools.core`; `PreflightContext`, `preserve_state` from `dltools.preflight.context`; lazy `torch` via `optional_import`.
- Validate thresholds once (`zero_tol >= 0.0`, `explode_tol > zero_tol`, finite).
- Wrap in `with preserve_state(ctx.model):`. Cap all parameter name lists in `evidence` to `ctx.max_evidence` and include exact total counts.

## Exact Public Interface
```python
def check_gradient_flow(
    ctx: PreflightContext,
    *,
    zero_tol: float = 1e-12,
    explode_tol: float = 1e4,
) -> list[Finding]: ...

MODEL003_RULE = RuleSpec(
    code="MODEL003",
    name="gradient-flow",
    scope="preflight",
    description="Detect NaN/Inf, disconnected, vanishing, or exploding parameter gradients.",
    fn=check_gradient_flow,
)
```

## Behavior & Edge Cases
- Zero trainable params -> `WARN`.
- `non_finite_count > 0` or `missing_grad_count > 0` -> `ERROR`.
- `dead_grad_count > 0` (`norm <= zero_tol`) or `exploding_grad_count > 0` (`norm >= explode_tol`) -> `WARN`.
- Else -> `PASS`.

## Acceptance Criteria (`pytest`)
In `tests/test_preflight_model003.py` (`torch = pytest.importorskip("torch")`):
1. Healthy MLP -> `PASS`.
2. Unused `nn.Linear` branch -> `ERROR` with names in `missing_grad_params`.
3. Zero-gradient layer -> `WARN`, `dead_grad_count >= 1`.
4. Exploding loss scale (`loss * 1e6`) -> `WARN`, `exploding_grad_count >= 1`.
5. Evidence lists capped at `ctx.max_evidence`; original `.grad`/weights/RNG restored.

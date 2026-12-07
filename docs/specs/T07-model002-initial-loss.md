# T07: `MODEL002` — Initial Loss Sanity vs. Random Baseline ($\ln C$)

## Goal
Implement rule `MODEL002` to verify that the initial forward loss is finite and reasonably close to the theoretical random-chance baseline $\ln C$ for classification tasks.

## Allowed Files
- `src/dltools/preflight/loss_rules.py`
- `tests/test_preflight_model002.py`

## Dependencies & Constraints
- Import `Finding`, `RuleSpec`, `Severity` from `dltools.core`; `PreflightContext`, `preserve_state` from `dltools.preflight.context`; lazy `torch` via `optional_import`.
- Validate parameters once (`num_classes is None` or `int >= 2`; `max_ratio > 1.0` finite).
- Run under `with preserve_state(ctx.model):` and `with torch.no_grad():`. Keep module `<= 200` lines.

## Exact Public Interface
```python
def check_initial_loss(
    ctx: PreflightContext,
    *,
    num_classes: int | None = None,
    max_ratio: float = 3.0,
) -> list[Finding]: ...

MODEL002_RULE = RuleSpec(
    code="MODEL002",
    name="initial-loss-sanity",
    scope="preflight",
    description="Check initial loss finiteness and deviation from theoretical random baseline ln(C).",
    fn=check_initial_loss,
)
```

## Behavior & Edge Cases
- Non-finite loss -> `ERROR`.
- Infer `num_classes` from `outputs.shape[-1]` when `outputs.ndim >= 2` and `targets` is integer tensor (`outputs.shape[-1] >= 2`); if unknown -> `INFO`.
- Compare `initial_loss` vs `math.log(num_classes)`: `deviation_ratio > max_ratio` -> `WARN`, else `PASS`.
- `evidence`: `initial_loss`, `expected_loss`, `num_classes`, `deviation_ratio`.

## Acceptance Criteria (`pytest`)
In `tests/test_preflight_model002.py` (`torch = pytest.importorskip("torch")`):
1. 10-class linear layer + `CrossEntropyLoss` -> `PASS`.
2. Badly scaled weights (`weight * 100`) -> `WARN`.
3. `NaN`/`Inf` loss -> `ERROR`.
4. Regression (`MSELoss`, float targets) -> `INFO`.
5. Model weights, mode, and RNG untouched.

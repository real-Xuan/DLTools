# T12: `DOCTOR001` — Non-Invasive Learning Rate Range Test (`find_lr`)

## Goal
Implement a zero-pollution PyTorch learning rate range test (`find_lr`) that sweeps learning rates exponentially inside `preserve_state(model)`, computes a smoothed loss curve, and suggests an optimal learning rate without mutating the user's model or RNG state.

## Allowed Files
- `src/dltools/doctor/__init__.py`
- `src/dltools/doctor/lr_finder.py`
- `tests/test_doctor_lr_finder.py`

## Dependencies & Constraints
- Import `Finding`, `RuleSpec`, `Severity` from `dltools.core`.
- Reuse `PreflightContext` and `preserve_state` from `dltools.preflight.context`.
- Import `torch` lazily via `dltools.utils.optional_import("torch", "pip install dltools[torch]")`.
- Keep `src/dltools/core/` untouched (stdlib-only) and keep `lr_finder.py` concise (`<= 200` lines).
- Validate parameters once at entrypoint (`0 < min_lr < max_lr`, `num_steps >= 5`, `0.0 <= smooth_beta < 1.0`, `diverge_factor > 1.0`, all finite).

## Exact Public Interface

In `src/dltools/doctor/lr_finder.py`:
```python
@dataclass(frozen=True, slots=True)
class LRFinderResult:
    suggested_lr: float | None
    min_loss_lr: float | None
    min_loss: float | None
    lrs: tuple[float, ...]
    losses: tuple[float, ...]
    finding: Finding


def find_lr(
    model: Any,
    dataloader: Iterable[Any],
    loss_fn: Callable[[Any, Any], Any],
    *,
    min_lr: float = 1e-6,
    max_lr: float = 1.0,
    num_steps: int = 30,
    smooth_beta: float = 0.05,
    diverge_factor: float = 4.0,
    device: str | None = None,
    batch_unpacker: Callable[[Any], tuple[Any, Any]] | None = None,
) -> LRFinderResult: ...


def check_lr_range(ctx: PreflightContext) -> list[Finding]: ...

DOCTOR001_RULE = RuleSpec(
    code="DOCTOR001",
    name="lr-range-test",
    scope="doctor",
    description="Run a non-invasive learning rate range test and suggest an initial LR.",
    fn=check_lr_range,
)
```

In `src/dltools/doctor/__init__.py`:
```python
from .lr_finder import DOCTOR001_RULE, LRFinderResult, check_lr_range, find_lr

__all__ = ["DOCTOR001_RULE", "LRFinderResult", "check_lr_range", "find_lr"]
```

## Behavior & Edge Cases
- Wrap the entire sweep inside `with preserve_state(model):` so weights, `.training` flags, `.grad`, and RNG state are restored identically on exit.
- Use a local `torch.optim.AdamW(trainable_params, lr=min_lr)` and multiply LR exponentially from `min_lr` to `max_lr` over `num_steps` batches (cycling `dataloader` if it has fewer than `num_steps` batches).
- Track exponentially smoothed loss (`smooth = beta * raw + (1 - beta) * prev`, or `raw` at step 0) and stop early if loss becomes non-finite or exceeds `best_loss * diverge_factor`.
- Compute `suggested_lr`: LR at the steepest negative log-LR gradient `(losses[i] - losses[i-1])` before `min_loss` (or `min_loss_lr / 10` fallback if curve is monotonic).
- Severity rules:
  - No trainable parameters or zero finite steps -> `Severity.ERROR`, `suggested_lr = None`.
  - Valid sweep with decreasing loss -> `Severity.PASS`, `evidence` includes `suggested_lr`, `min_loss_lr`, `min_loss`, `steps_run`, `stopped_early`.
  - Loss never decreased across sweep -> `Severity.WARN`.

## Acceptance Criteria (`pytest`)
In `tests/test_doctor_lr_finder.py` (`torch = pytest.importorskip("torch")`):
1. Synthetic linear/MLP model on CPU returns `Severity.PASS` with `min_lr <= result.suggested_lr <= max_lr` and `len(result.lrs) == len(result.losses) >= 1`.
2. After `find_lr(...)`, model weights, `eval()` mode, `.grad`, and RNG state are byte-for-byte unchanged.
3. Frozen model (`requires_grad=False`) or `NaN` loss returns `Severity.ERROR` with `suggested_lr is None`.
4. Invalid parameters (`min_lr >= max_lr`, `num_steps < 5`, `smooth_beta >= 1.0`, `diverge_factor <= 1.0`) raise `ValueError`.
5. `DOCTOR001_RULE.scope == "doctor"` and `check_lr_range(ctx)` returns `[Finding(code="DOCTOR001", ...)]`.

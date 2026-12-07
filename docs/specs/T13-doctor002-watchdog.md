# T13: `DOCTOR002` — Real-Time Layer NaN & Explosion Watchdog (`watch`)

## Goal
Implement a non-invasive PyTorch context manager `watch(model)` that attaches forward and backward hooks to pinpoint the exact failing layer on the first `NaN`/`Inf` or activation/gradient explosion, and always removes all hooks on exit.

## Allowed Files
- `src/dltools/doctor/watchdog.py`
- `src/dltools/doctor/__init__.py`
- `tests/test_doctor_watchdog.py`

## Dependencies & Constraints
- Import `Finding`, `Report`, `RuleSpec`, `Severity` from `dltools.core`.
- Import `torch` lazily via `dltools.utils.optional_import("torch", "pip install dltools[torch]")`.
- Keep `src/dltools/core/` untouched and keep `watchdog.py` flat and concise (`<= 200` lines).
- Validate inputs once (`model` is `torch.nn.Module`, `max_abs > 0` finite, `max_events >= 1`).
- Guarantee every registered hook handle is removed in `__exit__` even when an exception is raised inside the `with` block.

## Exact Public Interface

In `src/dltools/doctor/watchdog.py`:
```python
@dataclass(frozen=True, slots=True)
class WatchEvent:
    step: int
    phase: str          # "forward" or "backward"
    layer: str          # named_modules() path
    kind: str           # "nan", "inf", or "explode"
    max_abs: float


class ModelWatchdog:
    events: list[WatchEvent]

    def __enter__(self) -> ModelWatchdog: ...
    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Literal[False]: ...
    def to_findings(self) -> list[Finding]: ...
    def to_report(self) -> Report: ...


def watch(
    model: Any,
    *,
    max_abs: float = 1e6,
    max_events: int = 20,
    raise_on_error: bool = False,
) -> ModelWatchdog: ...
```

In `src/dltools/doctor/__init__.py`:
- Export `ModelWatchdog`, `WatchEvent`, `watch` alongside existing `DOCTOR001` exports.

## Behavior & Edge Cases
- Register `register_forward_hook` and `register_full_backward_hook` on leaf modules (`len(list(m.children())) == 0`) with their qualified names from `model.named_modules()`.
- Recursively inspect tensor outputs (forward) and tensor grad outputs (backward) inside `tuple`/`list`/`dict`; ignore non-tensors and `None`.
- Detect `NaN` (`torch.isnan(t).any()`), `Inf` (`torch.isinf(t).any()`), and explosion (`max_val >= max_abs`).
- Cap stored `self.events` to `max_events` (still tracking total anomaly count).
- If `raise_on_error=True`, raise `RuntimeError` with the exact layer name, phase, and kind immediately on the first anomaly.
- `to_findings()`: returns `[Finding(code="DOCTOR002", severity=Severity.ERROR, ...)]` if any `nan`/`inf` event occurred, `Severity.WARN` if only `explode` events occurred, or `Severity.PASS` if clean.

## Acceptance Criteria (`pytest`)
In `tests/test_doctor_watchdog.py` (`torch = pytest.importorskip("torch")`):
1. Healthy forward + backward pass inside `with watch(model) as wd:` -> `wd.events == []`, `wd.to_report().passed is True`.
2. Layer injecting `NaN` in forward pass -> records `WatchEvent(phase="forward", kind="nan", layer=...)`, `Severity.ERROR`.
3. Backward pass with `Inf`/exploding gradient -> records `phase="backward"` event.
4. `raise_on_error=True` raises `RuntimeError` mentioning the offending layer name, and all hooks are still removed (`_forward_hooks` and `_backward_hooks` empty after exit).
5. `max_events` caps stored events cleanly even when anomalies repeat across steps.

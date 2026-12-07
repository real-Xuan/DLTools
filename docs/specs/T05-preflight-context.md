# T05: `PreflightContext` & Non-Invasive State Preservation Guard

## Goal
Implement the shared `PreflightContext` and `preserve_state()` context manager so all M2 PyTorch preflight rules (`MODEL001`–`MODEL005`) validate inputs once and never pollute user model weights, training modes, gradients, or RNG state.

## Allowed Files
- `src/dltools/preflight/__init__.py`
- `src/dltools/preflight/context.py`
- `tests/test_preflight_context.py`

## Dependencies & Constraints
- Import `torch` lazily via `dltools.utils.optional_import("torch", "pip install dltools[torch]")` inside functions/`__post_init__` so `dltools.preflight` imports cleanly even without PyTorch installed.
- Keep `src/dltools/core/` untouched (stdlib-only).
- Single-point validation in `PreflightContext.__post_init__`: verify `model` is a `torch.nn.Module`, `loss_fn` is callable, `dataloader` is iterable, and `max_evidence` is a non-negative `int` (not `bool`).
- Keep `context.py` flat and concise (`<= 200` lines); no speculative wrapper hierarchies.
- Memory hygiene: snapshot `model.state_dict()` tensors onto CPU (`detach().cpu().clone()`) inside `preserve_state()` so GPU probes do not double VRAM usage.

## Exact Public Interface

In `src/dltools/preflight/context.py`:
```python
@dataclass(slots=True)
class PreflightContext:
    model: Any
    dataloader: Iterable[Any]
    loss_fn: Callable[[Any, Any], Any]
    device: str | None = None
    max_evidence: int = 20
    batch_unpacker: Callable[[Any], tuple[Any, Any]] | None = None
    _cached_batch: tuple[Any, Any] | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None: ...
    def resolve_device(self) -> Any: ...
    def move_to_device(self, obj: Any) -> Any: ...
    def sample_batch(self) -> tuple[Any, Any]: ...


@contextmanager
def preserve_state(model: Any) -> Iterator[None]: ...
```

In `src/dltools/preflight/__init__.py`:
```python
from .context import PreflightContext, preserve_state

__all__ = ["PreflightContext", "preserve_state"]
```

## Behavior & Edge Cases
- `resolve_device()`: return `torch.device(self.device)` if set; else infer from first parameter/buffer, defaulting to `cpu`.
- `move_to_device(obj)`: recursively move `torch.Tensor` inside `tuple`/`list`/`dict` to `resolve_device()`, leaving non-tensor leaves unchanged.
- `sample_batch()`: fetch and cache the first batch once; default supports 2-tuple/list `(inputs, targets)` or `batch_unpacker`. Raise `ValueError` on empty dataloader or invalid batch.
- `preserve_state(model)`: restore in `finally` (1) per-submodule `.training` mode, (2) CPU-cloned `state_dict` via `load_state_dict(..., strict=True)`, (3) per-parameter `.grad` (`clone` or `None`), (4) `random`, `torch` CPU, `numpy.random` (if imported), and `torch.cuda` RNG states (if CUDA available).

## Acceptance Criteria (`pytest`)
In `tests/test_preflight_context.py` (`torch = pytest.importorskip("torch")`):
1. Invalid `model`, `loss_fn`, `dataloader`, or `max_evidence` raises `TypeError`/`ValueError`.
2. `sample_batch()` caches first batch from a single-use generator and raises `ValueError` on empty dataloader.
3. `preserve_state(model)` restores modified weights, mixed submodule modes, pre-existing `.grad`, and RNG states after a training step.
4. `preserve_state(model)` still restores all state when an exception occurs inside the `with` block.
5. `move_to_device()` preserves nested `dict`/`list`/`tuple` structures and non-tensor leaves on CPU.

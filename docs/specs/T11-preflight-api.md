# T11: `dltools.preflight()` Public Facade & Preflight Rule Registry

## Goal
Wire built-in M2 rules (`MODEL001`–`MODEL005`) into `get_preflight_registry()` and expose the 1-line `dltools.preflight(model, dataloader, loss_fn)` public API while keeping top-level `import dltools` PyTorch-free.

## Allowed Files
- `src/dltools/preflight/__init__.py`
- `src/dltools/__init__.py`
- `tests/test_preflight_api.py`

## Dependencies & Constraints
- Import `Report`, `RuleRegistry`, `run_rules` from `dltools.core`. Keep `src/dltools/core/` untouched.
- Top-level `import dltools` MUST NOT import `torch` eagerly.

## Exact Public Interface
In `src/dltools/preflight/__init__.py`:
```python
def get_preflight_registry() -> RuleRegistry: ...

def preflight(
    model: Any,
    dataloader: Iterable[Any],
    loss_fn: Callable[[Any, Any], Any],
    *,
    device: str | None = None,
    include: set[str] | None = None,
    exclude: set[str] | None = None,
    fail_fast: bool = False,
    max_evidence: int = 20,
    batch_unpacker: Callable[[Any], tuple[Any, Any]] | None = None,
) -> Report: ...
```
In `src/dltools/__init__.py`: export `preflight` in `__all__`.

## Acceptance Criteria (`pytest`)
In `tests/test_preflight_api.py`:
1. `get_preflight_registry().list()` returns `MODEL001`–`MODEL005` sorted.
2. `dltools.preflight(model, loader, loss_fn)` runs all 5 rules end-to-end (`pytest.importorskip("torch")`).
3. `include` / `exclude` / `fail_fast=True` behave as specified.
4. Original model weights, `eval()` mode, and RNG state remain unchanged.

# T18: Add MCP Preflight Tool (`tool_run_preflight`)

## Goal
Expose PyTorch preflight checks (`MODEL001`–`MODEL005`) through the MCP server via a JSON-friendly `target` factory loader (`"path/to/file.py:factory"` or `"pkg.module:factory"`), so AI coding agents can trigger `dltools.preflight()` and inspect structured JSON findings directly over MCP.

## Allowed Files
- `src/dltools/mcp_server.py`
- `tests/test_mcp_server.py`

## Dependencies & Constraints
- Keep `src/dltools/core/` untouched (stdlib-only).
- Keep `import dltools.mcp_server` free of eager `torch` and `mcp` imports (import `dltools.preflight.preflight` lazily inside `tool_run_preflight`).
- Keep `src/dltools/mcp_server.py` flat and concise (`<= 180` lines); validate `target` once at the entrypoint.
- Do not permanently mutate `sys.path` when loading a `.py` file target.

## Exact Public Interface

In `src/dltools/mcp_server.py`:
```python
def tool_run_preflight(
    target: str,
    *,
    device: str | None = None,
    include: list[str] | None = None,
    exclude: list[str] | None = None,
    fail_fast: bool = False,
    max_evidence: int = 20,
) -> dict[str, Any]: ...
```

Register `tool_run_preflight` in `build_mcp_server()` alongside `tool_audit_dataset` and `tool_list_rules`:
```python
server.tool()(tool_audit_dataset)
server.tool()(tool_run_preflight)
server.tool()(tool_list_rules)
```

## Behavior & Edge Cases
- `target` parsing:
  - Must be a non-empty string with `":"` separating `module_or_path` and `attr_name` (use `rsplit(":", 1)` so Windows drive letters like `C:\...\entry.py:fn` still parse cleanly). Raise `ValueError` if missing `:` or either side is empty.
  - If `module_or_path` ends with `.py` or resolves to an existing file on disk:
    - Verify the file exists (else raise `FileNotFoundError`).
    - Load via `importlib.util.spec_from_file_location` + `module_from_spec` + `spec.loader.exec_module`.
  - Otherwise load via `importlib.import_module(module_or_path)`.
  - Resolve `factory = getattr(module, attr_name)` and verify `callable(factory)` (raise `TypeError` if not callable).
- Factory return contract (`bundle = factory()`):
  - Accept either a 3-element `tuple`/`list` `(model, dataloader, loss_fn)` OR a `dict` containing required keys `"model"`, `"dataloader"`, `"loss_fn"` and optional `"device"`, `"batch_unpacker"`, `"max_evidence"`.
  - Explicit arguments passed to `tool_run_preflight` (`device` when not `None`, `max_evidence` when overridden or dict fallback) take precedence cleanly.
  - Any other return type or missing required dict keys raises `ValueError`.
- Execution:
  - Delegate to `dltools.preflight.preflight(...)` passing `include=set(include) if include else None`, `exclude=set(exclude) if exclude else None`, `fail_fast=fail_fast`, `device=...`, `max_evidence=...`, `batch_unpacker=...`.
  - Return `report.to_dict()` (JSON-serializable dict with `scope == "preflight"`).

## Acceptance Criteria (`pytest`)
In `tests/test_mcp_server.py`:
1. `tool_run_preflight` with a temporary `.py` file (`f"{script_path}:make_bundle"`) returning `(model, loader, loss_fn)` runs `MODEL001`–`MODEL005` on CPU (`pytest.importorskip("torch")`) and returns a dict with `scope == "preflight"` and all 5 rule codes.
2. `tool_run_preflight` supports a factory returning a `dict` (including custom `batch_unpacker`) as well as `include`, `exclude`, and `fail_fast=True`.
3. `tool_run_preflight` supports dotted module import targets (e.g., via `monkeypatch.syspath_prepend(tmp_path)`).
4. Invalid `target` (missing `:`, empty side), nonexistent `.py` path (`FileNotFoundError`), non-callable attribute (`TypeError`), and malformed factory return (`ValueError`) raise the expected exceptions.
5. `test_build_mcp_server_registers_tools` verifies `server.tools == [tool_audit_dataset, tool_run_preflight, tool_list_rules]`.
6. `ruff check .` and `pytest` pass with 0 errors.

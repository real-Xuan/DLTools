# T14: Native MCP Server (`dltools mcp`) & Unified CLI Rule Registry

## Goal
Implement the optional MCP server bridge in `src/dltools/mcp_server.py` exposing DLTools dataset audit and rule-inspection tools for AI coding agents, wire `dltools mcp` in `src/dltools/cli.py`, and unify `dltools rules` across all scopes (`audit`, `preflight`, `doctor`).

## Allowed Files
- `src/dltools/mcp_server.py`
- `src/dltools/cli.py`
- `tests/test_mcp_server.py`

## Dependencies & Constraints
- Import `mcp.server.fastmcp` lazily via `dltools.utils.optional_import("mcp.server.fastmcp", "pip install dltools[mcp]")` so `dltools` and `dltools.mcp_server` import cleanly even when `mcp` is not installed.
- Keep `src/dltools/core/` untouched (stdlib-only).
- Keep `mcp_server.py` flat and concise (`<= 180` lines); expose plain pure-Python tool handler functions so unit tests can verify all MCP tool logic offline without requiring the `mcp` package.

## Exact Public Interface

In `src/dltools/mcp_server.py`:
```python
def tool_audit_dataset(
    path: str,
    *,
    include: list[str] | None = None,
    exclude: list[str] | None = None,
    fail_fast: bool = False,
) -> dict[str, Any]: ...


def tool_list_rules(scope: str | None = None) -> list[dict[str, str]]: ...


def build_mcp_server(name: str = "dltools") -> Any: ...


def serve_mcp(transport: str = "stdio") -> None: ...
```

In `src/dltools/cli.py`:
- Add `@app.command() def mcp(transport: str = typer.Option("stdio", "--transport", ...))` calling `serve_mcp(transport=transport)` (printing a clean install hint and exiting with code `2` if `mcp` is not installed).
- Update `dltools rules [--scope audit|preflight|doctor]` to list built-in rules from `audit` (`DATA001`/`DATA002`/`DATA004`), `preflight` (`MODEL001`–`MODEL005`), and `doctor` (if available) without eagerly importing `torch`.

## Behavior & Edge Cases
- `tool_audit_dataset(...)` delegates to `audit_dataset(...)` and returns `report.to_dict()` (JSON-serializable dict).
- `tool_list_rules(scope=None)` validates `scope` (`None` or in `{"audit", "preflight", "doctor"}`), collects registered rule metadata `{"code", "scope", "name", "description"}` sorted by code.
- `build_mcp_server()` creates a `FastMCP(name)` instance and registers `tool_audit_dataset` and `tool_list_rules` as MCP tools.
- `dltools mcp` exits cleanly with code `2` and actionable `pip install dltools[mcp]` message when `mcp` is absent (no raw traceback).

## Acceptance Criteria (`pytest`)
In `tests/test_mcp_server.py`:
1. `tool_audit_dataset(str(tmp_path))` returns a valid `Report.to_dict()` payload with `scope == "audit"` and `DATA001`/`DATA002`/`DATA004`.
2. `tool_list_rules()` returns sorted rule dicts covering both `audit` and `preflight` scopes; `tool_list_rules(scope="preflight")` returns `MODEL001`–`MODEL005`.
3. Invalid `scope="unknown"` raises `ValueError`.
4. `build_mcp_server()` raises clear `ImportError` mentioning `dltools[mcp]` when `mcp` is mocked unavailable, and registers tools when a fake `FastMCP` is injected via `monkeypatch`.
5. `dltools rules --scope preflight` via Typer `CliRunner` prints `MODEL001`–`MODEL005` cleanly.

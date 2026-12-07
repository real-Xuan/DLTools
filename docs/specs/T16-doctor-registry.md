# T16: Expose `get_doctor_registry()` for Unified CLI & MCP Rule Listing

## Goal
Add `get_doctor_registry()` in `src/dltools/doctor/__init__.py` so `dltools rules --scope doctor` and MCP `tool_list_rules(scope="doctor")` discover built-in doctor rules (`DOCTOR001`) without importing PyTorch eagerly.

## Allowed Files
- `src/dltools/doctor/__init__.py`
- `tests/test_mcp_server.py`

## Dependencies & Constraints
- Import `RuleRegistry` from `dltools.core`.
- Keep `src/dltools/core/` untouched and ensure importing `dltools.doctor` still does not import `torch`.
- Update existing `tests/test_mcp_server.py` assertions so combined scopes include `"doctor"`.

## Exact Public Interface
In `src/dltools/doctor/__init__.py`:
```python
def get_doctor_registry() -> RuleRegistry: ...
```
Add `"get_doctor_registry"` to `__all__`.

## Behavior & Edge Cases
- `get_doctor_registry()` returns a `RuleRegistry` with `DOCTOR001_RULE` registered.
- `tool_list_rules(scope="doctor")` returns `[{"code": "DOCTOR001", "scope": "doctor", ...}]`.
- `tool_list_rules()` returns sorted rules covering all three scopes: `{"audit", "preflight", "doctor"}`.

## Acceptance Criteria (`pytest`)
In `tests/test_mcp_server.py`:
1. `tool_list_rules()` returns sorted rules with scopes `{"audit", "preflight", "doctor"}`.
2. `tool_list_rules(scope="doctor")` returns `["DOCTOR001"]`.
3. `dltools rules --scope doctor` via Typer `CliRunner` exits 0 and prints `DOCTOR001`.

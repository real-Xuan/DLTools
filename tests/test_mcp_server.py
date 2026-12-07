from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from dltools.mcp_server import (
    build_mcp_server,
    tool_audit_dataset,
    tool_list_rules,
)


def test_tool_audit_dataset_returns_report_payload(tmp_path) -> None:
    payload = tool_audit_dataset(str(tmp_path))

    assert payload["scope"] == "audit"
    assert {finding["code"] for finding in payload["findings"]} == {
        "DATA001",
        "DATA002",
        "DATA004",
    }


def test_tool_list_rules_combines_sorted_scopes() -> None:
    rules = tool_list_rules()

    assert [rule["code"] for rule in rules] == sorted(rule["code"] for rule in rules)
    assert {rule["scope"] for rule in rules} == {"audit", "preflight", "doctor"}
    assert [rule["code"] for rule in tool_list_rules(scope="preflight")] == [
        "MODEL001",
        "MODEL002",
        "MODEL003",
        "MODEL004",
        "MODEL005",
    ]
    assert [rule["code"] for rule in tool_list_rules(scope="doctor")] == ["DOCTOR001"]


def test_tool_list_rules_rejects_unknown_scope() -> None:
    with pytest.raises(ValueError, match="scope must be one of"):
        tool_list_rules(scope="unknown")


def test_build_mcp_server_reports_missing_dependency(monkeypatch) -> None:
    import dltools.mcp_server as mcp_server

    def unavailable(module_name: str, install_hint: str) -> object:
        raise ImportError(f"Install with: {install_hint}")

    monkeypatch.setattr(mcp_server, "optional_import", unavailable)

    with pytest.raises(ImportError, match=r"dltools\[mcp\]"):
        build_mcp_server()


def test_build_mcp_server_registers_tools(monkeypatch) -> None:
    import dltools.mcp_server as mcp_server

    class FakeFastMCP:
        def __init__(self, name: str) -> None:
            self.name = name
            self.tools: list[Any] = []

        def tool(self):
            def register(function):
                self.tools.append(function)
                return function

            return register

    monkeypatch.setattr(
        mcp_server,
        "optional_import",
        lambda module_name, install_hint: SimpleNamespace(FastMCP=FakeFastMCP),
    )

    server = build_mcp_server()

    assert server.name == "dltools"
    assert server.tools == [tool_audit_dataset, tool_list_rules]


def test_cli_rules_lists_preflight_rules() -> None:
    from typer.testing import CliRunner

    from dltools.cli import build_app

    result = CliRunner().invoke(build_app(), ["rules", "--scope", "preflight"])

    assert result.exit_code == 0
    assert all(f"MODEL00{number}" in result.stdout for number in range(1, 6))


def test_cli_rules_lists_doctor_rules() -> None:
    from typer.testing import CliRunner

    from dltools.cli import build_app

    result = CliRunner().invoke(build_app(), ["rules", "--scope", "doctor"])

    assert result.exit_code == 0
    assert "DOCTOR001" in result.stdout


def test_cli_mcp_missing_dependency_exits_cleanly(monkeypatch) -> None:
    from typer.testing import CliRunner

    import dltools.mcp_server as mcp_server
    from dltools.cli import build_app

    def unavailable(module_name: str, install_hint: str) -> object:
        raise ImportError(f"Optional dependency is required. Install with: {install_hint}")

    monkeypatch.setattr(mcp_server, "optional_import", unavailable)
    result = CliRunner().invoke(build_app(), ["mcp"])

    assert result.exit_code == 2
    assert "pip install dltools[mcp]" in result.output
    assert "Traceback" not in result.output

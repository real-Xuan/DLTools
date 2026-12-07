from __future__ import annotations

from importlib import import_module
from importlib.util import find_spec
from typing import Any

from dltools.utils import optional_import

_MCP_INSTALL_HINT = "pip install dltools[mcp]"
_VALID_SCOPES = {"audit", "preflight", "doctor"}


def tool_audit_dataset(
    path: str,
    *,
    include: list[str] | None = None,
    exclude: list[str] | None = None,
    fail_fast: bool = False,
) -> dict[str, Any]:
    from dltools.audit import audit_dataset

    report = audit_dataset(
        path,
        include=set(include) if include else None,
        exclude=set(exclude) if exclude else None,
        fail_fast=fail_fast,
    )
    return report.to_dict()


def tool_list_rules(scope: str | None = None) -> list[dict[str, str]]:
    if scope is not None and scope not in _VALID_SCOPES:
        valid = ", ".join(sorted(_VALID_SCOPES))
        raise ValueError(f"scope must be one of: {valid}")

    from dltools.audit import get_audit_registry
    from dltools.preflight import get_preflight_registry

    registries = [get_audit_registry(), get_preflight_registry()]
    if scope in (None, "doctor") and find_spec("dltools.doctor") is not None:
        doctor = import_module("dltools.doctor")
        get_doctor_registry = getattr(doctor, "get_doctor_registry", None)
        if get_doctor_registry is not None:
            registries.append(get_doctor_registry())

    return [
        {
            "code": rule.code,
            "scope": rule.scope,
            "name": rule.name,
            "description": rule.description,
        }
        for rule in sorted(
            (
                rule
                for registry in registries
                for rule in registry.list(scope=scope)
            ),
            key=lambda rule: rule.code,
        )
    ]


def build_mcp_server(name: str = "dltools") -> Any:
    fastmcp = optional_import("mcp.server.fastmcp", _MCP_INSTALL_HINT)
    server = fastmcp.FastMCP(name)
    server.tool()(tool_audit_dataset)
    server.tool()(tool_list_rules)
    return server


def serve_mcp(transport: str = "stdio") -> None:
    build_mcp_server().run(transport=transport)

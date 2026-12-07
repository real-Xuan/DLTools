from __future__ import annotations

import importlib.util
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from dlpreflight.utils import optional_import

_MCP_INSTALL_HINT = "pip install dlpreflight[mcp]"
_VALID_SCOPES = {"audit", "preflight", "doctor"}


def tool_audit_dataset(
    path: str,
    *,
    include: list[str] | None = None,
    exclude: list[str] | None = None,
    fail_fast: bool = False,
) -> dict[str, Any]:
    from dlpreflight.audit import audit_dataset

    report = audit_dataset(
        path,
        include=set(include) if include else None,
        exclude=set(exclude) if exclude else None,
        fail_fast=fail_fast,
    )
    return report.to_dict()


def tool_run_preflight(
    target: str,
    *,
    device: str | None = None,
    include: list[str] | None = None,
    exclude: list[str] | None = None,
    fail_fast: bool = False,
    max_evidence: int = 20,
) -> dict[str, Any]:
    if not isinstance(target, str) or not target or ":" not in target:
        raise ValueError("target must be a non-empty 'module_or_path:attribute' string")
    module_or_path, attr_name = target.rsplit(":", 1)
    if not module_or_path or not attr_name:
        raise ValueError("target must include both module_or_path and attribute")

    path = Path(module_or_path)
    if module_or_path.endswith(".py") or path.is_file():
        if not path.is_file():
            raise FileNotFoundError(module_or_path)
        spec = importlib.util.spec_from_file_location(
            f"_dlpreflight_mcp_target_{abs(hash(path.resolve()))}",
            path,
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"Unable to load target file: {module_or_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    else:
        module = import_module(module_or_path)

    factory = getattr(module, attr_name, None)
    if not callable(factory):
        raise TypeError(f"Target attribute is not callable: {attr_name}")

    bundle = factory()
    batch_unpacker = None
    bundle_device = None
    bundle_max_evidence = None
    if isinstance(bundle, (tuple, list)) and len(bundle) == 3:
        model, dataloader, loss_fn = bundle
    elif isinstance(bundle, dict):
        required = {"model", "dataloader", "loss_fn"}
        missing = required - bundle.keys()
        if missing:
            missing_keys = ", ".join(sorted(missing))
            raise ValueError(f"Factory result is missing required keys: {missing_keys}")
        model, dataloader, loss_fn = (bundle[key] for key in ("model", "dataloader", "loss_fn"))
        bundle_device = bundle.get("device")
        bundle_max_evidence = bundle.get("max_evidence")
        batch_unpacker = bundle.get("batch_unpacker")
    else:
        raise ValueError("Factory must return a 3-item tuple/list or a bundle dictionary")

    from dlpreflight.preflight import preflight

    effective_max_evidence = max_evidence
    if max_evidence == 20 and bundle_max_evidence is not None:
        effective_max_evidence = bundle_max_evidence
    report = preflight(
        model,
        dataloader,
        loss_fn,
        include=set(include) if include else None,
        exclude=set(exclude) if exclude else None,
        fail_fast=fail_fast,
        device=device if device is not None else bundle_device,
        max_evidence=effective_max_evidence,
        batch_unpacker=batch_unpacker,
    )
    return report.to_dict()


def tool_list_rules(scope: str | None = None) -> list[dict[str, str]]:
    if scope is not None and scope not in _VALID_SCOPES:
        valid = ", ".join(sorted(_VALID_SCOPES))
        raise ValueError(f"scope must be one of: {valid}")

    from dlpreflight.audit import get_audit_registry
    from dlpreflight.preflight import get_preflight_registry

    registries = [get_audit_registry(), get_preflight_registry()]
    if scope in (None, "doctor") and find_spec("dlpreflight.doctor") is not None:
        doctor = import_module("dlpreflight.doctor")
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


def build_mcp_server(name: str = "dlpreflight") -> Any:
    try:
        server_cls = optional_import("mcp.server.mcpserver", _MCP_INSTALL_HINT).MCPServer
    except (ImportError, AttributeError):
        server_cls = optional_import("mcp.server.fastmcp", _MCP_INSTALL_HINT).FastMCP
    server = server_cls(name)
    server.tool()(tool_audit_dataset)
    server.tool()(tool_run_preflight)
    server.tool()(tool_list_rules)
    return server


def serve_mcp(transport: str = "stdio") -> None:
    build_mcp_server().run(transport=transport)

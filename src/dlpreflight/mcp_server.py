from __future__ import annotations

from importlib import import_module
from importlib.util import find_spec
from typing import Any

from dlpreflight.preflight.loader import load_preflight_bundle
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
    bundle = load_preflight_bundle(target)

    from dlpreflight.preflight import preflight

    effective_max_evidence = max_evidence
    if max_evidence == 20 and bundle.max_evidence is not None:
        effective_max_evidence = bundle.max_evidence
    report = preflight(
        bundle.model,
        bundle.dataloader,
        bundle.loss_fn,
        include=set(include) if include else None,
        exclude=set(exclude) if exclude else None,
        fail_fast=fail_fast,
        device=device if device is not None else bundle.device,
        max_evidence=effective_max_evidence,
        batch_unpacker=bundle.batch_unpacker,
    )
    return report.to_dict()


def tool_find_lr(
    target: str,
    *,
    min_lr: float = 1e-6,
    max_lr: float = 1.0,
    num_steps: int = 30,
    smooth_beta: float = 0.05,
    diverge_factor: float = 4.0,
    device: str | None = None,
) -> dict[str, Any]:
    bundle = load_preflight_bundle(target)
    from dlpreflight.doctor import find_lr

    result = find_lr(
        bundle.model,
        bundle.dataloader,
        bundle.loss_fn,
        min_lr=min_lr,
        max_lr=max_lr,
        num_steps=num_steps,
        smooth_beta=smooth_beta,
        diverge_factor=diverge_factor,
        device=device if device is not None else bundle.device,
        batch_unpacker=bundle.batch_unpacker,
    )
    return {
        "scope": "doctor",
        "suggested_lr": result.suggested_lr,
        "min_loss_lr": result.min_loss_lr,
        "min_loss": result.min_loss,
        "lrs": list(result.lrs),
        "losses": list(result.losses),
        "finding": result.finding.to_dict(),
    }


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
    server.tool()(tool_find_lr)
    server.tool()(tool_list_rules)
    return server


def serve_mcp(transport: str = "stdio") -> None:
    build_mcp_server().run(transport=transport)

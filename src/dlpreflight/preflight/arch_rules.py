from __future__ import annotations

from typing import Any

from dlpreflight.core import Finding, RuleSpec, Severity
from dlpreflight.preflight.context import PreflightContext, preserve_state
from dlpreflight.utils import optional_import


def _first_tensor(value: Any, torch: Any) -> Any | None:
    if torch.is_tensor(value):
        return value
    if isinstance(value, dict):
        values = value.values()
    elif isinstance(value, (tuple, list)):
        values = value
    else:
        return None
    for item in values:
        found = _first_tensor(item, torch)
        if found is not None:
            return found
    return None


def check_architecture_traps(ctx: PreflightContext) -> list[Finding]:
    """Detect batch-size-one BatchNorm, degenerate weights, and DDP unused parameters."""
    torch = optional_import("torch", "pip install dlpreflight[torch]")
    evidence_limit = min(ctx.max_evidence, 20)
    batchnorm_batch_one = False
    degenerate: list[str] = []
    unused: list[str] = []
    batch_size: int | None = None

    with preserve_state(ctx.model):
        inputs, targets = ctx.sample_batch()
        inputs = ctx.move_to_device(inputs)
        targets = ctx.move_to_device(targets)
        tensor = _first_tensor(inputs, torch)
        if tensor is not None and tensor.dim() >= 2:
            batch_size = int(tensor.shape[0])
        batchnorm_layers = [
            module
            for module in ctx.model.modules()
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)
        ]
        batchnorm_batch_one = bool(batchnorm_layers) and batch_size == 1

        modules = dict(ctx.model.named_modules())
        norm_types = (
            torch.nn.modules.batchnorm._BatchNorm,
            torch.nn.GroupNorm,
            torch.nn.LayerNorm,
            torch.nn.modules.instancenorm._InstanceNorm,
        )
        for name, parameter in ctx.model.named_parameters():
            if not parameter.requires_grad or parameter.ndim < 2 or parameter.numel() <= 1:
                continue
            parent_name, _, _ = name.rpartition(".")
            parent = modules.get(parent_name)
            if isinstance(parent, norm_types):
                continue
            values = parameter.detach()
            if bool((values == values.reshape(-1)[0]).all().item()):
                degenerate.append(name)

        if not batchnorm_batch_one:
            ctx.model.zero_grad(set_to_none=True)
            outputs = ctx.model(inputs)
            loss = ctx.loss_fn(outputs, targets)
            if torch.is_tensor(loss) and loss.ndim == 0 and loss.requires_grad:
                loss.backward()
                unused = [
                    name
                    for name, parameter in ctx.model.named_parameters()
                    if parameter.requires_grad and parameter.grad is None
                ]

    if batchnorm_batch_one:
        severity = Severity.ERROR
    elif degenerate or unused:
        severity = Severity.WARN
    else:
        severity = Severity.PASS

    evidence = {
        "batch_size": batch_size,
        "batchnorm_batch_size_one": batchnorm_batch_one,
        "degenerate_weight_count": len(degenerate),
        "degenerate_weights": degenerate[:evidence_limit],
        "unused_parameter_count": len(unused),
        "unused_parameters": unused[:evidence_limit],
    }
    if batchnorm_batch_one:
        summary = "BatchNorm layers can fail on a single-sample training batch."
        fix_hint = (
            "Use batch_size >= 2, switch to eval mode, or replace BatchNorm with "
            "GroupNorm/LayerNorm."
        )
    elif degenerate or unused:
        summary = (
            f"Found {len(degenerate)} constant trainable weight tensor(s) and "
            f"{len(unused)} parameter(s) unused by the sample loss."
        )
        fix_hint = (
            "Use symmetry-breaking initialization and remove unused branches or set "
            "DistributedDataParallel(find_unused_parameters=True)."
        )
    else:
        summary = (
            "No BatchNorm batch-size-one, degenerate-weight, or DDP unused-parameter "
            "traps were found."
        )
        fix_hint = ""
    return [
        Finding(
            code="MODEL007",
            severity=severity,
            title="Architecture and DDP readiness",
            summary=summary,
            evidence=evidence,
            fix_hint=fix_hint,
        )
    ]


MODEL007_RULE = RuleSpec(
    code="MODEL007",
    name="architecture-traps",
    scope="preflight",
    description=(
        "Detect BatchNorm batch-size-one failures, degenerate weights, and DDP unused parameters."
    ),
    fn=check_architecture_traps,
)


__all__ = ["MODEL007_RULE", "check_architecture_traps"]

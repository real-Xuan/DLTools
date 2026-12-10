from __future__ import annotations

from typing import Any

from dlpreflight.core import Finding, RuleSpec, Severity
from dlpreflight.utils import optional_import

from .context import PreflightContext, preserve_state


def _has_non_finite(torch: Any, value: Any) -> bool:
    if torch.is_tensor(value):
        return not bool(torch.isfinite(value).all().item())
    if isinstance(value, dict):
        return any(_has_non_finite(torch, item) for item in value.values())
    if isinstance(value, (tuple, list)):
        return any(_has_non_finite(torch, item) for item in value)
    return False


def _unsupported_autocast(error: RuntimeError) -> bool:
    message = str(error).lower()
    unsupported = any(
        word in message
        for word in (
            "unsupported", "not support", "only support", "not available", "not implemented"
        )
    )
    backend_context = any(
        word in message
        for word in ("autocast", "device", "dtype", "bfloat16", "float16", "half")
    )
    return unsupported and backend_context


def check_amp_stability(ctx: PreflightContext, *, dtype: str | None = None) -> list[Finding]:
    if dtype is not None and (
        not isinstance(dtype, str)
        or dtype.lower() not in {"bf16", "bfloat16", "fp16", "float16"}
    ):
        raise ValueError("dtype must be one of bf16, bfloat16, fp16, or float16")
    torch = optional_import("torch", "pip install dlpreflight[torch]")
    device = ctx.resolve_device()
    amp_dtype = dtype.lower() if dtype is not None else (
        "float16" if device.type == "cuda" else "bfloat16"
    )
    torch_dtype = torch.float16 if amp_dtype in {"fp16", "float16"} else torch.bfloat16
    amp_name = "float16" if torch_dtype is torch.float16 else "bfloat16"

    with preserve_state(ctx.model):
        inputs, targets = ctx.move_to_device(ctx.sample_batch())
        ctx.model.zero_grad(set_to_none=True)
        try:
            with torch.amp.autocast(device_type=device.type, dtype=torch_dtype):
                outputs = ctx.model(inputs)
                loss = ctx.loss_fn(outputs, targets)
        except RuntimeError as exc:
            if not _unsupported_autocast(exc):
                raise
            return [Finding(
                "MODEL006", Severity.INFO, "AMP stability check skipped",
                f"AMP with {amp_name} is unsupported on device type {device.type}.",
                {"device_type": device.type, "amp_dtype": amp_name},
                "Use an AMP dtype supported by this device.",
            )]
        output_non_finite = _has_non_finite(torch, outputs)
        loss_non_finite = not bool(torch.isfinite(loss).all().item())
        non_finite_grad_count = 0
        non_finite_grad_params: list[str] = []
        if not loss_non_finite and loss.requires_grad:
            loss.backward()
            for name, parameter in ctx.model.named_parameters():
                if parameter.requires_grad and parameter.grad is not None:
                    if not bool(torch.isfinite(parameter.grad).all().item()):
                        non_finite_grad_count += 1
                        if len(non_finite_grad_params) < ctx.max_evidence:
                            non_finite_grad_params.append(name)

    evidence = {
        "device_type": device.type,
        "amp_dtype": amp_name,
        "output_non_finite": output_non_finite,
        "loss_non_finite": loss_non_finite,
        "non_finite_grad_count": non_finite_grad_count,
        "non_finite_grad_params": non_finite_grad_params[:ctx.max_evidence],
    }
    severity = (
        Severity.ERROR
        if output_non_finite or loss_non_finite or non_finite_grad_count
        else Severity.PASS
    )
    return [Finding(
        "MODEL006", severity, "AMP numerical stability",
        "Non-finite values were found under AMP."
        if severity is Severity.ERROR
        else "Forward outputs, loss, and gradients remained finite under AMP.",
        evidence,
        "Try bfloat16, check exp/softmax and large logit scales, "
        "or keep sensitive operations in FP32."
        if severity is Severity.ERROR else "",
    )]


MODEL006_RULE = RuleSpec(
    code="MODEL006",
    name="amp-stability",
    scope="preflight",
    description=(
        "Probe forward outputs and gradients under PyTorch AMP (bf16/fp16) for numerical overflow."
    ),
    fn=check_amp_stability,
)

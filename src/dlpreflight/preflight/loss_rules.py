from __future__ import annotations

import math

from dlpreflight.core import Finding, RuleSpec, Severity
from dlpreflight.preflight.context import PreflightContext, preserve_state
from dlpreflight.utils import optional_import


def check_initial_loss(
    ctx: PreflightContext,
    *,
    num_classes: int | None = None,
    max_ratio: float = 3.0,
) -> list[Finding]:
    if num_classes is not None:
        if isinstance(num_classes, bool) or not isinstance(num_classes, int):
            raise TypeError("num_classes must be an integer or None")
        if num_classes < 2:
            raise ValueError("num_classes must be at least 2")
    if isinstance(max_ratio, bool) or not isinstance(max_ratio, (int, float)):
        raise TypeError("max_ratio must be a finite number")
    if not math.isfinite(max_ratio) or max_ratio <= 1.0:
        raise ValueError("max_ratio must be finite and greater than 1.0")

    torch = optional_import("torch", "pip install dlpreflight[torch]")
    with preserve_state(ctx.model):
        with torch.no_grad():
            ctx.model.eval()
            inputs, targets = ctx.sample_batch()
            inputs = ctx.move_to_device(inputs)
            targets = ctx.move_to_device(targets)
            outputs = ctx.model(inputs)
            loss = ctx.loss_fn(outputs, targets)
            initial_loss = float(loss.detach().mean().item())

            if num_classes is None and torch.is_tensor(targets):
                integer_dtypes = (
                    torch.uint8,
                    torch.int8,
                    torch.int16,
                    torch.int32,
                    torch.int64,
                )
                if (
                    outputs.ndim >= 2
                    and outputs.shape[-1] >= 2
                    and targets.dtype in integer_dtypes
                ):
                    num_classes = outputs.shape[-1]

    expected_loss = math.log(num_classes) if num_classes is not None else None
    if not math.isfinite(initial_loss):
        return [
            Finding(
                code="MODEL002",
                severity=Severity.ERROR,
                title="Initial loss is non-finite",
                summary="The initial forward loss is NaN or infinite.",
                evidence={
                    "initial_loss": initial_loss,
                    "expected_loss": expected_loss,
                    "num_classes": num_classes,
                    "deviation_ratio": None,
                },
                fix_hint=(
                    "Check the inputs, model outputs, and loss function for non-finite values."
                ),
            )
        ]
    if expected_loss is None:
        return [
            Finding(
                code="MODEL002",
                severity=Severity.INFO,
                title="Initial loss baseline is unavailable",
                summary="Could not determine the class count needed for a random-loss baseline.",
                evidence={
                    "initial_loss": initial_loss,
                    "expected_loss": None,
                    "num_classes": None,
                    "deviation_ratio": None,
                },
                fix_hint="Provide num_classes for a classification task with integer targets.",
            )
        ]

    deviation_ratio = (
        max(initial_loss / expected_loss, expected_loss / initial_loss)
        if initial_loss > 0
        else math.inf
    )
    severity = Severity.WARN if deviation_ratio > max_ratio else Severity.PASS
    summary = (
        f"Initial loss {initial_loss:.4g} is "
        f"{deviation_ratio:.4g}x the random baseline {expected_loss:.4g}."
    )
    return [
        Finding(
            code="MODEL002",
            severity=severity,
            title="Initial loss is far from random baseline"
            if severity is Severity.WARN
            else "Initial loss is near random baseline",
            summary=summary,
            evidence={
                "initial_loss": initial_loss,
                "expected_loss": expected_loss,
                "num_classes": num_classes,
                "deviation_ratio": deviation_ratio,
            },
            fix_hint=(
                "Check the model's output scale, target encoding, and loss configuration."
                if severity is Severity.WARN
                else ""
            ),
        )
    ]


MODEL002_RULE = RuleSpec(
    code="MODEL002",
    name="initial-loss-sanity",
    scope="preflight",
    description=(
        "Check initial loss finiteness and deviation from theoretical random baseline ln(C)."
    ),
    fn=check_initial_loss,
)

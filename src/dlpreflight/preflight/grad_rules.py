from __future__ import annotations

import math

from dlpreflight.core import Finding, RuleSpec, Severity
from dlpreflight.preflight.context import PreflightContext, preserve_state
from dlpreflight.utils import optional_import


def check_gradient_flow(
    ctx: PreflightContext,
    *,
    zero_tol: float = 1e-12,
    explode_tol: float = 1e4,
) -> list[Finding]:
    if (
        not math.isfinite(zero_tol)
        or not math.isfinite(explode_tol)
        or zero_tol < 0.0
        or explode_tol <= zero_tol
    ):
        raise ValueError("Thresholds must be finite and satisfy 0 <= zero_tol < explode_tol")

    torch = optional_import("torch", "pip install dlpreflight[torch]")
    with preserve_state(ctx.model):
        parameters = [
            (name, parameter)
            for name, parameter in ctx.model.named_parameters()
            if parameter.requires_grad
        ]
        if not parameters:
            return [
                Finding(
                    code="MODEL003",
                    severity=Severity.WARN,
                    title="No trainable parameters",
                    summary="The model has no trainable parameters to check for gradient flow.",
                    evidence={"trainable_param_count": 0},
                    fix_hint="Ensure the model has parameters with requires_grad=True.",
                )
            ]

        inputs, targets = ctx.sample_batch()
        inputs = ctx.move_to_device(inputs)
        targets = ctx.move_to_device(targets)
        ctx.model.zero_grad(set_to_none=True)
        outputs = ctx.model(inputs)
        loss = ctx.loss_fn(outputs, targets)
        loss.backward()

        counts = {
            "non_finite": 0,
            "missing_grad": 0,
            "dead_grad": 0,
            "exploding_grad": 0,
        }
        examples = {key: [] for key in counts}
        for name, parameter in parameters:
            gradient = parameter.grad
            if gradient is None:
                category = "missing_grad"
            else:
                values = gradient.coalesce().values() if gradient.is_sparse else gradient
                if not bool(torch.isfinite(values).all().item()):
                    category = "non_finite"
                else:
                    norm = float(torch.linalg.vector_norm(values).item())
                    if norm <= zero_tol:
                        category = "dead_grad"
                    elif norm >= explode_tol:
                        category = "exploding_grad"
                    else:
                        continue

            counts[category] += 1
            if len(examples[category]) < ctx.max_evidence:
                examples[category].append(name)

    evidence = {
        "trainable_param_count": len(parameters),
        "non_finite_count": counts["non_finite"],
        "non_finite_params": examples["non_finite"],
        "missing_grad_count": counts["missing_grad"],
        "missing_grad_params": examples["missing_grad"],
        "dead_grad_count": counts["dead_grad"],
        "dead_grad_params": examples["dead_grad"],
        "exploding_grad_count": counts["exploding_grad"],
        "exploding_grad_params": examples["exploding_grad"],
    }

    if counts["non_finite"] or counts["missing_grad"]:
        severity = Severity.ERROR
        summary = (
            f"Found {counts['non_finite']} non-finite and "
            f"{counts['missing_grad']} missing parameter gradients."
        )
        fix_hint = (
            "Check the loss and model graph; ensure every trainable parameter "
            "contributes to the loss."
        )
    elif counts["dead_grad"] or counts["exploding_grad"]:
        severity = Severity.WARN
        summary = (
            f"Found {counts['dead_grad']} dead and "
            f"{counts['exploding_grad']} exploding parameter gradients."
        )
        fix_hint = (
            "Review activation saturation, initialization, loss scaling, "
            "and learning-rate settings."
        )
    else:
        severity = Severity.PASS
        summary = f"All {len(parameters)} trainable parameters have finite, healthy gradients."
        fix_hint = "No action needed."

    return [
        Finding(
            code="MODEL003",
            severity=severity,
            title="Gradient flow check",
            summary=summary,
            evidence=evidence,
            fix_hint=fix_hint,
        )
    ]


MODEL003_RULE = RuleSpec(
    code="MODEL003",
    name="gradient-flow",
    scope="preflight",
    description="Detect NaN/Inf, disconnected, vanishing, or exploding parameter gradients.",
    fn=check_gradient_flow,
)

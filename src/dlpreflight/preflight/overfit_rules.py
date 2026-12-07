from __future__ import annotations

import math
from numbers import Real
from typing import Any

from dlpreflight.core import Finding, RuleSpec, Severity
from dlpreflight.preflight.context import PreflightContext, preserve_state
from dlpreflight.utils import optional_import


def _torch() -> Any:
    return optional_import("torch", "pip install dlpreflight[torch]")


def _loss_value(loss: Any) -> float | None:
    if loss.numel() != 1:
        return None
    value = float(loss.detach().item())
    return value if math.isfinite(value) else None


def check_overfit_one_batch(
    ctx: PreflightContext,
    *,
    steps: int = 20,
    lr: float = 1e-2,
    min_drop_ratio: float = 0.5,
) -> list[Finding]:
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be an integer greater than or equal to 1")
    if (
        isinstance(lr, bool)
        or not isinstance(lr, Real)
        or not math.isfinite(lr)
        or lr <= 0
    ):
        raise ValueError("lr must be finite and greater than 0")
    if (
        isinstance(min_drop_ratio, bool)
        or not isinstance(min_drop_ratio, Real)
        or not math.isfinite(min_drop_ratio)
        or not 0 < min_drop_ratio <= 1
    ):
        raise ValueError("min_drop_ratio must be finite and in (0, 1]")

    torch = _torch()
    initial_loss = None
    final_loss = None
    steps_run = 0
    failure = None

    with preserve_state(ctx.model):
        ctx.model.train()
        trainable_params = [
            parameter for parameter in ctx.model.parameters() if parameter.requires_grad
        ]
        if not trainable_params:
            failure = "The model has no trainable parameters."
        else:
            inputs, targets = ctx.move_to_device(ctx.sample_batch())
            optimizer = torch.optim.AdamW(trainable_params, lr=lr)

            with torch.no_grad():
                initial_loss = _loss_value(ctx.loss_fn(ctx.model(inputs), targets))
            if initial_loss is None:
                failure = "The initial loss is non-finite or not a scalar."
            else:
                for _ in range(steps):
                    optimizer.zero_grad(set_to_none=True)
                    loss = ctx.loss_fn(ctx.model(inputs), targets)
                    if _loss_value(loss) is None:
                        failure = "The training loss became non-finite or not a scalar."
                        break
                    try:
                        loss.backward()
                    except Exception:
                        failure = "Backward failed during the probe."
                        break
                    optimizer.step()
                    steps_run += 1

                if failure is None:
                    with torch.no_grad():
                        final_loss = _loss_value(ctx.loss_fn(ctx.model(inputs), targets))
                    if final_loss is None:
                        failure = "The final loss is non-finite or not a scalar."

    drop_ratio = None
    if initial_loss is not None and final_loss is not None:
        drop_ratio = (initial_loss - final_loss) / max(abs(initial_loss), 1e-12)
        if failure is None and final_loss >= initial_loss:
            failure = "The final loss did not decrease."

    if failure is not None:
        severity = Severity.ERROR
        summary = failure
        fix_hint = "Check the model, loss function, and batch before training."
    elif drop_ratio > 0 and drop_ratio < min_drop_ratio:
        severity = Severity.WARN
        summary = "The model learned from the batch, but the loss drop was below the target."
        fix_hint = "Review the learning rate, model capacity, and loss setup."
    else:
        severity = Severity.PASS
        summary = "The model meaningfully decreased loss on a single batch."
        fix_hint = ""

    return [
        Finding(
            code="MODEL001",
            severity=severity,
            title="Overfit one batch",
            summary=summary,
            evidence={
                "steps_run": steps_run,
                "initial_loss": initial_loss,
                "final_loss": final_loss,
                "drop_ratio": drop_ratio,
            },
            fix_hint=fix_hint,
        )
    ]


MODEL001_RULE = RuleSpec(
    code="MODEL001",
    name="overfit-one-batch",
    scope="preflight",
    description="Verify the model can overfit a single batch without state mutation.",
    fn=check_overfit_one_batch,
)

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from dltools.core import Finding, RuleSpec, Severity
from dltools.preflight.context import PreflightContext, preserve_state
from dltools.utils import optional_import


@dataclass(frozen=True, slots=True)
class LRFinderResult:
    suggested_lr: float | None
    min_loss_lr: float | None
    min_loss: float | None
    lrs: tuple[float, ...]
    losses: tuple[float, ...]
    finding: Finding


def find_lr(
    model: Any,
    dataloader: Iterable[Any],
    loss_fn: Callable[[Any, Any], Any],
    *,
    min_lr: float = 1e-6,
    max_lr: float = 1.0,
    num_steps: int = 30,
    smooth_beta: float = 0.05,
    diverge_factor: float = 4.0,
    device: str | None = None,
    batch_unpacker: Callable[[Any], tuple[Any, Any]] | None = None,
) -> LRFinderResult:
    values = (min_lr, max_lr, smooth_beta, diverge_factor)
    if (
        any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in values
        )
        or min_lr <= 0.0
        or min_lr >= max_lr
        or isinstance(num_steps, bool)
        or not isinstance(num_steps, int)
        or num_steps < 5
        or not 0.0 <= smooth_beta < 1.0
        or diverge_factor <= 1.0
    ):
        raise ValueError(
            "Parameters must be finite and satisfy 0 < min_lr < max_lr, "
            "num_steps >= 5, 0 <= smooth_beta < 1, and diverge_factor > 1"
        )

    torch = optional_import("torch", "pip install dltools[torch]")
    ctx = PreflightContext(
        model=model,
        dataloader=dataloader,
        loss_fn=loss_fn,
        device=device,
        batch_unpacker=batch_unpacker,
    )
    lrs: list[float] = []
    losses: list[float] = []
    stopped_early = False

    with preserve_state(model):
        parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        if not parameters:
            return _error_result("The model has no trainable parameters.", lrs, losses)

        optimizer = torch.optim.AdamW(parameters, lr=min_lr)
        iterator = iter(dataloader)
        one_shot = iterator is dataloader
        cached_batches: list[Any] = []
        model.train()
        best_loss: float | None = None

        for step in range(num_steps):
            try:
                batch = next(iterator)
            except StopIteration:
                if one_shot:
                    if not cached_batches:
                        break
                    batch = cached_batches[step % len(cached_batches)]
                else:
                    iterator = iter(dataloader)
                    try:
                        batch = next(iterator)
                    except StopIteration:
                        break
            else:
                if one_shot:
                    cached_batches.append(batch)

            if batch_unpacker is not None:
                batch = batch_unpacker(batch)
            if not isinstance(batch, (tuple, list)) or len(batch) != 2:
                raise ValueError("A batch must contain exactly (inputs, targets)")

            lr = min_lr * (max_lr / min_lr) ** (step / (num_steps - 1))
            for group in optimizer.param_groups:
                group["lr"] = lr
            inputs = ctx.move_to_device(batch[0])
            targets = ctx.move_to_device(batch[1])
            optimizer.zero_grad(set_to_none=True)
            raw_loss = loss_fn(model(inputs), targets)
            if not bool(torch.isfinite(raw_loss).all().item()):
                stopped_early = True
                break

            raw_value = float(raw_loss.detach().item())
            smooth = (
                raw_value
                if not losses
                else smooth_beta * raw_value + (1.0 - smooth_beta) * losses[-1]
            )
            if best_loss is not None and smooth > best_loss * diverge_factor:
                stopped_early = True
                break

            lrs.append(lr)
            losses.append(smooth)
            best_loss = smooth if best_loss is None else min(best_loss, smooth)
            raw_loss.backward()
            optimizer.step()

    if not losses:
        return _error_result("No finite loss steps were completed.", lrs, losses, stopped_early)

    min_index = min(range(len(losses)), key=losses.__getitem__)
    min_loss = losses[min_index]
    min_loss_lr = lrs[min_index]
    decreased = min_loss < losses[0]
    if not decreased:
        suggested_lr = None
        severity = Severity.WARN
        summary = "Loss did not decrease during the learning rate sweep."
        fix_hint = "Review the model, loss function, data, and learning-rate range."
    else:
        is_monotonic = all(right <= left for left, right in zip(losses, losses[1:]))
        if is_monotonic:
            suggested_lr = min_loss_lr / 10.0
        else:
            steepest = min(
                range(1, min_index + 1),
                key=lambda index: losses[index] - losses[index - 1],
            )
            suggested_lr = lrs[steepest]
        severity = Severity.PASS
        summary = "The learning rate sweep found a decreasing-loss range."
        fix_hint = "Use the suggested learning rate as a starting point for training."

    finding = Finding(
        code="DOCTOR001",
        severity=severity,
        title="Learning rate range test",
        summary=summary,
        evidence={
            "suggested_lr": suggested_lr,
            "min_loss_lr": min_loss_lr,
            "min_loss": min_loss,
            "steps_run": len(losses),
            "stopped_early": stopped_early,
        },
        fix_hint=fix_hint,
    )
    return LRFinderResult(suggested_lr, min_loss_lr, min_loss, tuple(lrs), tuple(losses), finding)


def _error_result(
    summary: str,
    lrs: list[float],
    losses: list[float],
    stopped_early: bool = False,
) -> LRFinderResult:
    finding = Finding(
        code="DOCTOR001",
        severity=Severity.ERROR,
        title="Learning rate range test",
        summary=summary,
        evidence={
            "suggested_lr": None,
            "min_loss_lr": None,
            "min_loss": None,
            "steps_run": len(losses),
            "stopped_early": stopped_early,
        },
        fix_hint="Ensure the model has trainable parameters and the loss is finite.",
    )
    return LRFinderResult(None, None, None, tuple(lrs), tuple(losses), finding)


def check_lr_range(ctx: PreflightContext) -> list[Finding]:
    result = find_lr(
        ctx.model,
        ctx.dataloader,
        ctx.loss_fn,
        device=ctx.device,
        batch_unpacker=ctx.batch_unpacker,
    )
    return [result.finding]


DOCTOR001_RULE = RuleSpec(
    code="DOCTOR001",
    name="lr-range-test",
    scope="doctor",
    description="Run a non-invasive learning rate range test and suggest an initial LR.",
    fn=check_lr_range,
)

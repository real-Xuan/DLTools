from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

from dlpreflight.core import Finding, RuleSpec, Severity
from dlpreflight.utils import optional_import

from .context import PreflightContext, preserve_state


def _batch_size(value: Any, torch: Any) -> int:
    if torch.is_tensor(value):
        if value.ndim == 0:
            raise ValueError("The sample inputs must have a batch dimension")
        return value.shape[0]
    if isinstance(value, (tuple, list)):
        for item in value:
            try:
                return _batch_size(item, torch)
            except ValueError:
                continue
    if isinstance(value, dict):
        for item in value.values():
            try:
                return _batch_size(item, torch)
            except ValueError:
                continue
    raise ValueError("The sample inputs must contain a batched tensor")


def _repeat_batch(value: Any, batch_size: int, torch: Any) -> Any:
    if torch.is_tensor(value):
        if value.ndim == 0:
            return value
        repeats = math.ceil(batch_size / value.shape[0])
        return value.repeat((repeats,) + (1,) * (value.ndim - 1))[:batch_size]
    if isinstance(value, tuple):
        return tuple(_repeat_batch(item, batch_size, torch) for item in value)
    if isinstance(value, list):
        return [_repeat_batch(item, batch_size, torch) for item in value]
    if isinstance(value, dict):
        return {key: _repeat_batch(item, batch_size, torch) for key, item in value.items()}
    return value


def _default_probe(ctx: PreflightContext, batch_size: int, torch: Any) -> None:
    inputs, targets = ctx.sample_batch()
    inputs = _repeat_batch(ctx.move_to_device(inputs), batch_size, torch)
    targets = _repeat_batch(ctx.move_to_device(targets), batch_size, torch)
    ctx.model.zero_grad(set_to_none=True)
    outputs = ctx.model(inputs)
    loss = ctx.loss_fn(outputs, targets)
    loss.backward()


def _is_oom(error: RuntimeError, torch: Any) -> bool:
    return "out of memory" in str(error).lower() or (
        isinstance(error, torch.cuda.OutOfMemoryError)
    )


def check_max_safe_batch_size(
    ctx: PreflightContext,
    *,
    start_batch_size: int = 1,
    max_batch_size: int = 256,
    safety_factor: float = 0.85,
    probe_fn: Callable[[int], None] | None = None,
) -> list[Finding]:
    if isinstance(start_batch_size, bool) or not isinstance(start_batch_size, int):
        raise ValueError("start_batch_size must be an integer >= 1")
    if start_batch_size < 1:
        raise ValueError("start_batch_size must be >= 1")
    if isinstance(max_batch_size, bool) or not isinstance(max_batch_size, int):
        raise ValueError("max_batch_size must be an integer >= start_batch_size")
    if max_batch_size < start_batch_size:
        raise ValueError("max_batch_size must be >= start_batch_size")
    if (
        isinstance(safety_factor, bool)
        or not isinstance(safety_factor, (int, float))
        or not math.isfinite(safety_factor)
        or not 0.0 < safety_factor <= 1.0
    ):
        raise ValueError("safety_factor must be a finite number in (0.0, 1.0]")

    torch = optional_import("torch", "pip install dlpreflight[torch]")
    with preserve_state(ctx.model):
        inputs, _ = ctx.sample_batch()
        sample_size = _batch_size(inputs, torch)
    if sample_size < 1:
        raise ValueError("The sample inputs must contain at least one item")
    probes_run = 0

    def probe(batch_size: int) -> bool:
        nonlocal probes_run
        probes_run += 1
        try:
            with preserve_state(ctx.model):
                if probe_fn is None:
                    _default_probe(ctx, batch_size, torch)
                else:
                    probe_fn(batch_size)
        except RuntimeError as error:
            if not _is_oom(error, torch):
                raise
            if ctx.resolve_device().type == "cuda":
                torch.cuda.empty_cache()
            return False
        return True

    if not probe(start_batch_size):
        evidence = {
            "max_passing_batch_size": 0,
            "recommended_batch_size": 0,
            "oom_batch_size": start_batch_size,
            "safety_factor": safety_factor,
            "probes_run": probes_run,
        }
        return [
            Finding(
                code="MODEL004",
                severity=Severity.ERROR,
                title="No safe batch size found",
                summary=f"The model ran out of memory at batch size {start_batch_size}.",
                evidence=evidence,
                fix_hint="Reduce the model's memory use or run it on a device with more memory.",
            )
        ]

    low = start_batch_size
    high: int | None = None
    while low < max_batch_size:
        candidate = min(low * 2, max_batch_size)
        if probe(candidate):
            low = candidate
        else:
            high = candidate
            break

    if high is not None:
        while high - low > 1:
            candidate = (low + high) // 2
            if probe(candidate):
                low = candidate
            else:
                high = candidate

    recommended = max(1, math.floor(low * safety_factor))
    severity = Severity.WARN if sample_size > recommended else Severity.PASS
    evidence = {
        "max_passing_batch_size": low,
        "recommended_batch_size": recommended,
        "oom_batch_size": high,
        "safety_factor": safety_factor,
        "probes_run": probes_run,
    }
    return [
        Finding(
            code="MODEL004",
            severity=severity,
            title="Maximum safe batch size",
            summary=(
                f"The maximum passing batch size is {low}; "
                f"the recommended batch size is {recommended}."
            ),
            evidence=evidence,
            fix_hint=(
                "Reduce the configured batch size to the recommendation."
                if severity is Severity.WARN
                else ""
            ),
        )
    ]


MODEL004_RULE = RuleSpec(
    code="MODEL004",
    name="safe-batch-size",
    scope="preflight",
    description="Binary search for the maximum OOM-safe batch size with a safety margin.",
    fn=check_max_safe_batch_size,
)

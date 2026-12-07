from __future__ import annotations

import math
import time
from numbers import Real
from typing import Any

from dlpreflight.core import Finding, RuleSpec, Severity
from dlpreflight.preflight.context import PreflightContext, preserve_state
from dlpreflight.utils import optional_import


def _unpack_batch(ctx: PreflightContext, batch: Any) -> tuple[Any, Any]:
    unpacked = batch if ctx.batch_unpacker is None else ctx.batch_unpacker(batch)
    if not isinstance(unpacked, (tuple, list)) or len(unpacked) != 2:
        raise ValueError("A batch must contain exactly (inputs, targets)")
    return unpacked[0], unpacked[1]


def check_dataloader_io(
    ctx: PreflightContext,
    *,
    num_batches: int = 5,
    warn_ratio: float = 0.4,
    error_ratio: float = 0.7,
) -> list[Finding]:
    if isinstance(num_batches, bool) or not isinstance(num_batches, int) or num_batches < 1:
        raise ValueError("num_batches must be an integer >= 1")
    ratios = (warn_ratio, error_ratio)
    if any(
        isinstance(ratio, bool) or not isinstance(ratio, Real) or not math.isfinite(ratio)
        for ratio in ratios
    ):
        raise ValueError("warn_ratio and error_ratio must be finite numbers")
    if not 0.0 < warn_ratio < 1.0 or not warn_ratio <= error_ratio <= 1.0:
        raise ValueError("Expected 0 < warn_ratio < 1 and warn_ratio <= error_ratio <= 1")

    torch = optional_import("torch", "pip install dlpreflight[torch]")
    device = ctx.resolve_device()
    synchronize = (
        (lambda: torch.cuda.synchronize(device)) if device.type == "cuda" else (lambda: None)
    )
    iterator = iter(ctx.dataloader)
    io_s_total = 0.0
    compute_s_total = 0.0
    batches_timed = 0

    with preserve_state(ctx.model):
        try:
            warmup = _unpack_batch(ctx, next(iterator))
        except StopIteration:
            warmup = None

        if warmup is not None:
            inputs, targets = ctx.move_to_device(warmup)
            ctx.model.zero_grad(set_to_none=True)
            ctx.loss_fn(ctx.model(inputs), targets).backward()
            synchronize()

            for _ in range(num_batches):
                synchronize()
                io_start = time.perf_counter()
                try:
                    inputs, targets = _unpack_batch(ctx, next(iterator))
                except StopIteration:
                    break
                inputs, targets = ctx.move_to_device((inputs, targets))
                synchronize()
                io_s_total += time.perf_counter() - io_start

                compute_start = time.perf_counter()
                ctx.model.zero_grad(set_to_none=True)
                ctx.loss_fn(ctx.model(inputs), targets).backward()
                synchronize()
                compute_s_total += time.perf_counter() - compute_start
                batches_timed += 1

    if batches_timed == 0:
        return [
            Finding(
                code="MODEL005",
                severity=Severity.INFO,
                title="DataLoader IO throughput",
                summary="No batches were available to time after the warmup batch.",
                evidence={
                    "batches_timed": 0,
                    "mean_io_ms": None,
                    "mean_compute_ms": None,
                    "io_ratio": 0.0,
                },
                fix_hint="Provide a DataLoader with at least two batches to measure IO latency.",
            )
        ]

    total_s = io_s_total + compute_s_total
    io_ratio = io_s_total / total_s if total_s else 0.0
    severity = (
        Severity.ERROR
        if io_ratio >= error_ratio
        else Severity.WARN
        if io_ratio >= warn_ratio
        else Severity.PASS
    )
    return [
        Finding(
            code="MODEL005",
            severity=severity,
            title="DataLoader IO throughput",
            summary=f"Data loading used {io_ratio:.1%} of measured IO plus compute time.",
            evidence={
                "batches_timed": batches_timed,
                "mean_io_ms": io_s_total * 1000 / batches_timed,
                "mean_compute_ms": compute_s_total * 1000 / batches_timed,
                "io_ratio": io_ratio,
            },
            fix_hint=(
                "Increase DataLoader workers or optimize storage, preprocessing, and "
                "host-to-device transfer."
                if severity is not Severity.PASS
                else ""
            ),
        )
    ]


MODEL005_RULE = RuleSpec(
    code="MODEL005",
    name="dataloader-io",
    scope="preflight",
    description="Compare DataLoader IO latency against model forward/backward step time.",
    fn=check_dataloader_io,
)

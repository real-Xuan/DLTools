from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal

from dlpreflight.core import Finding, Report, Severity
from dlpreflight.utils import optional_import


@dataclass(frozen=True, slots=True)
class WatchEvent:
    step: int
    phase: str
    layer: str
    kind: str
    max_abs: float


class ModelWatchdog:
    def __init__(
        self,
        model: Any,
        torch: Any,
        *,
        max_abs: float,
        max_events: int,
        raise_on_error: bool,
    ) -> None:
        self.model = model
        self._torch = torch
        self._max_abs, self._max_events, self._raise_on_error = max_abs, max_events, raise_on_error
        self.events: list[WatchEvent] = []
        self._counts = {"nan": 0, "inf": 0, "explode": 0}
        self._handles: list[Any] = []
        self._step = 0
        self._active = False

    def __enter__(self) -> ModelWatchdog:
        if self._active:
            raise RuntimeError("The watchdog is already active")
        self._active = True
        try:
            self._handles.append(self.model.register_forward_pre_hook(self._start_step))
            for name, module in self.model.named_modules():
                if not list(module.children()):
                    self._handles.append(module.register_forward_hook(self._forward_hook(name)))
                    self._handles.append(module.register_full_backward_hook(self._backward_hook(name)))
        except Exception:
            self._remove_hooks()
            raise
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Literal[False]:
        self._remove_hooks()
        return False

    def _remove_hooks(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._active = False

    def _start_step(self, module: Any, inputs: Any) -> None:
        self._step += 1

    def _forward_hook(self, name: str):
        def hook(module: Any, inputs: Any, output: Any) -> None:
            self._inspect(output, "forward", name)
            if not self._uses_supported_backward_output(output):
                self._watch_nested_gradients(output, name)

        return hook

    def _backward_hook(self, name: str):
        def hook(module: Any, grad_input: Any, grad_output: Any) -> None:
            self._inspect(grad_output, "backward", name)

        return hook

    def _uses_supported_backward_output(self, value: Any) -> bool:
        return self._torch.is_tensor(value) or (
            isinstance(value, tuple) and all(self._torch.is_tensor(item) for item in value)
        )

    def _watch_nested_gradients(self, value: Any, layer: str) -> None:
        if self._torch.is_tensor(value):
            if value.requires_grad:
                holder: dict[str, Any] = {}

                def hook(gradient: Any) -> Any:
                    self._inspect(gradient, "backward", layer)
                    handle = holder["handle"]
                    handle.remove()
                    self._handles.remove(handle)
                    return gradient

                handle = value.register_hook(hook)
                holder["handle"] = handle
                self._handles.append(handle)
        elif isinstance(value, dict):
            for item in value.values():
                self._watch_nested_gradients(item, layer)
        elif isinstance(value, (tuple, list)):
            for item in value:
                self._watch_nested_gradients(item, layer)

    def _inspect(self, value: Any, phase: str, layer: str) -> None:
        if self._torch.is_tensor(value):
            if value.numel() == 0:
                return
            kind = None
            if bool(self._torch.isnan(value).any().item()):
                kind = "nan"
            elif bool(self._torch.isinf(value).any().item()):
                kind = "inf"
            magnitude = float(self._torch.abs(value).max().item())
            if kind is None and magnitude >= self._max_abs:
                kind = "explode"
            if kind is not None:
                self._record(phase, layer, kind, magnitude)
        elif isinstance(value, dict):
            for item in value.values():
                self._inspect(item, phase, layer)
        elif isinstance(value, (tuple, list)):
            for item in value:
                self._inspect(item, phase, layer)

    def _record(self, phase: str, layer: str, kind: str, magnitude: float) -> None:
        self._counts[kind] += 1
        if len(self.events) < self._max_events:
            self.events.append(WatchEvent(self._step, phase, layer, kind, magnitude))
        if self._raise_on_error:
            raise RuntimeError(f"DOCTOR002 detected {kind} in {phase} at layer {layer!r}")

    def to_findings(self) -> list[Finding]:
        total = sum(self._counts.values())
        if self._counts["nan"] or self._counts["inf"]:
            severity = Severity.ERROR
            summary = "Non-finite tensor values were detected during model execution."
        elif self._counts["explode"]:
            severity = Severity.WARN
            summary = "Tensor magnitudes exceeded the configured watchdog threshold."
        else:
            severity = Severity.PASS
            summary = "No NaN, Inf, or exploding tensors were detected."
        return [
            Finding(
                code="DOCTOR002",
                severity=severity,
                title="Runtime layer watchdog",
                summary=summary,
                evidence={
                    "total_anomalies": total,
                    "stored_events": len(self.events),
                    "counts": dict(self._counts),
                    "events": [asdict(event) for event in self.events],
                },
                fix_hint=(
                    "Inspect the first reported layer and its inputs, initialization, "
                    "and learning rate."
                    if total
                    else "Continue monitoring training for non-finite or exploding tensors."
                ),
            )
        ]

    def to_report(self) -> Report:
        return Report(
            target=type(self.model).__name__, scope="doctor", findings=self.to_findings()
        )


def watch(
    model: Any,
    *,
    max_abs: float = 1e6,
    max_events: int = 20,
    raise_on_error: bool = False,
) -> ModelWatchdog:
    torch = optional_import("torch", "pip install dlpreflight[torch]")
    if not isinstance(model, torch.nn.Module):
        raise TypeError("model must be a torch.nn.Module")
    if (
        isinstance(max_abs, bool)
        or not isinstance(max_abs, (int, float))
        or not math.isfinite(max_abs)
        or max_abs <= 0
    ):
        raise ValueError("max_abs must be a finite number greater than zero")
    if isinstance(max_events, bool) or not isinstance(max_events, int) or max_events < 1:
        raise ValueError("max_events must be an integer greater than or equal to one")
    return ModelWatchdog(
        model,
        torch,
        max_abs=float(max_abs),
        max_events=max_events,
        raise_on_error=raise_on_error,
    )

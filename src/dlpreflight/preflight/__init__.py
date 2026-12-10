from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

from dlpreflight.core import Report, RuleRegistry, run_rules

from .amp_rules import MODEL006_RULE
from .context import PreflightContext, preserve_state
from .grad_rules import MODEL003_RULE
from .io_rules import MODEL005_RULE
from .loss_rules import MODEL002_RULE
from .memory_rules import MODEL004_RULE
from .overfit_rules import MODEL001_RULE


def get_preflight_registry() -> RuleRegistry:
    """Return a registry containing the built-in preflight rules."""
    registry = RuleRegistry()
    for rule in (
        MODEL001_RULE,
        MODEL002_RULE,
        MODEL003_RULE,
        MODEL004_RULE,
        MODEL005_RULE,
        MODEL006_RULE,
    ):
        registry.register(rule)
    return registry


def preflight(
    model: Any,
    dataloader: Iterable[Any],
    loss_fn: Callable[[Any, Any], Any],
    *,
    device: str | None = None,
    include: set[str] | None = None,
    exclude: set[str] | None = None,
    fail_fast: bool = False,
    max_evidence: int = 20,
    batch_unpacker: Callable[[Any], tuple[Any, Any]] | None = None,
) -> Report:
    """Run selected built-in preflight rules against a model and dataloader."""
    context = PreflightContext(
        model=model,
        dataloader=dataloader,
        loss_fn=loss_fn,
        device=device,
        max_evidence=max_evidence,
        batch_unpacker=batch_unpacker,
    )
    rules = get_preflight_registry().list(
        scope="preflight",
        include=include,
        exclude=exclude,
    )
    return run_rules(
        rules,
        target=type(model).__name__,
        scope="preflight",
        context=context,
        fail_fast=fail_fast,
    )

__all__ = [
    "PreflightContext",
    "preserve_state",
    "get_preflight_registry",
    "preflight",
]

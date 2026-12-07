from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .report import Finding

VALID_SCOPES = frozenset({"audit", "preflight", "doctor"})


@dataclass(frozen=True, slots=True)
class RuleSpec:
    """Metadata and callable contract for a single diagnostic rule."""

    code: str
    name: str
    scope: str
    description: str
    fn: Callable[[Any], list[Finding]]

    def __post_init__(self) -> None:
        if not self.code.strip():
            raise ValueError("RuleSpec.code must be a non-empty string")
        if not self.name.strip():
            raise ValueError("RuleSpec.name must be a non-empty string")
        if self.scope not in VALID_SCOPES:
            valid = ", ".join(sorted(VALID_SCOPES))
            raise ValueError(f"RuleSpec.scope must be one of [{valid}], got: {self.scope!r}")


class RuleRegistry:
    """In-memory registry for diagnostic rules indexed by rule code."""

    def __init__(self) -> None:
        self._rules: dict[str, RuleSpec] = {}

    def register(self, spec: RuleSpec) -> RuleSpec:
        """Register a rule spec, rejecting duplicate rule codes."""
        if spec.code in self._rules:
            raise ValueError(f"Rule code already registered: {spec.code}")
        self._rules[spec.code] = spec
        return spec

    def get(self, code: str) -> RuleSpec:
        """Return a registered rule spec by exact code."""
        if code not in self._rules:
            raise KeyError(f"Unknown rule code: {code}")
        return self._rules[code]

    def list(
        self,
        *,
        scope: str | None = None,
        include: set[str] | None = None,
        exclude: set[str] | None = None,
    ) -> list[RuleSpec]:
        """Return registered rules sorted by code and filtered by scope/include/exclude."""
        selected: list[RuleSpec] = []
        for code in sorted(self._rules):
            spec = self._rules[code]
            if scope is not None and spec.scope != scope:
                continue
            if include is not None and spec.code not in include:
                continue
            if exclude is not None and spec.code in exclude:
                continue
            selected.append(spec)
        return selected

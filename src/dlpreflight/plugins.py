from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import sys
import warnings
from collections.abc import Iterable
from pathlib import Path
from types import ModuleType
from typing import Any

from dlpreflight.core import RuleSpec
from dlpreflight.core.rule import VALID_SCOPES

BUILTIN_RULE_CODES = frozenset(
    {
        *(f"DATA{number:03}" for number in range(1, 9)),
        *(f"MODEL{number:03}" for number in range(1, 8)),
        "DOCTOR001",
        "DOCTOR002",
    }
)


def _file_module(path: Path) -> ModuleType:
    module_name = f"_dlpreflight_plugin_{abs(hash(path.resolve())):x}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load plugin file {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    return module


def _resolve(spec: str, base_dir: Path | None) -> Any:
    if ":" not in spec:
        raise ValueError("expected 'module:attribute' or 'path.py:attribute'")
    module_name, attribute = spec.rsplit(":", 1)
    if not module_name or not attribute:
        raise ValueError("expected 'module:attribute' or 'path.py:attribute'")
    path = Path(module_name)
    if path.suffix == ".py" or path.is_absolute():
        if not path.is_absolute():
            path = (base_dir or Path.cwd()) / path
        module = _file_module(path.resolve())
    else:
        module = importlib.import_module(module_name)
    value = module
    for part in attribute.split("."):
        value = getattr(value, part)
    return value


def _as_rules(value: Any) -> list[RuleSpec]:
    if callable(value) and not isinstance(value, RuleSpec):
        value = value()
    if isinstance(value, RuleSpec):
        rules = [value]
    elif isinstance(value, Iterable) and not isinstance(value, (str, bytes, dict)):
        rules = list(value)
    else:
        raise TypeError("plugin must provide a RuleSpec or an iterable of RuleSpec objects")
    for rule in rules:
        if (
            not isinstance(rule, RuleSpec)
            or rule.scope not in VALID_SCOPES
            or not isinstance(rule.code, str)
            or not rule.code.strip()
            or not isinstance(rule.name, str)
            or not rule.name.strip()
            or not callable(rule.fn)
        ):
            raise TypeError("plugin entries must be valid RuleSpec objects")
    return rules


def load_plugin_rules(
    plugins: Iterable[str] | None = None,
    *,
    base_dir: str | Path | None = None,
    builtin_codes: Iterable[str] = (),
) -> list[RuleSpec]:
    """Load entry-point and explicitly configured rules, isolating entry-point failures."""
    known_codes = set(BUILTIN_RULE_CODES) | set(builtin_codes)
    loaded: list[RuleSpec] = []
    configured = list(plugins or ())
    root = Path(base_dir) if base_dir is not None else None

    def add(value: Any, source: str, *, explicit: bool) -> None:
        try:
            rules = _as_rules(value)
            for rule in rules:
                if rule.code in known_codes:
                    raise ValueError(f"duplicate rule code: {rule.code}")
                known_codes.add(rule.code)
                loaded.append(rule)
        except Exception as exc:
            if explicit:
                raise ValueError(f"Invalid plugin {source!r}: {exc}") from exc
            warnings.warn(
                f"Skipping DLPreflight entry point {source!r}: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )

    try:
        entry_points = importlib.metadata.entry_points(group="dlpreflight.rules")
    except TypeError:
        entry_points = importlib.metadata.entry_points().select(group="dlpreflight.rules")
    except Exception as exc:
        warnings.warn(
            f"Unable to discover DLPreflight entry points: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        entry_points = ()

    for entry_point in entry_points:
        try:
            add(entry_point.load(), getattr(entry_point, "name", str(entry_point)), explicit=False)
        except Exception as exc:
            warnings.warn(
                f"Skipping DLPreflight entry point {getattr(entry_point, 'name', entry_point)!r}: "
                f"{exc}",
                RuntimeWarning,
                stacklevel=2,
            )

    for plugin in configured:
        if not isinstance(plugin, str) or not plugin.strip():
            raise ValueError(f"Invalid plugin {plugin!r}: expected a non-empty spec string")
        try:
            add(_resolve(plugin, root), plugin, explicit=True)
        except ValueError as exc:
            if str(exc).startswith("Invalid plugin"):
                raise
            raise ValueError(f"Invalid plugin {plugin!r}: {exc}") from exc
        except Exception as exc:
            raise ValueError(f"Invalid plugin {plugin!r}: {exc}") from exc
    return loaded


__all__ = ["load_plugin_rules"]

from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    tomllib = None


@dataclass(frozen=True, slots=True)
class DLPreflightConfig:
    include: tuple[str, ...] | None = None
    exclude: tuple[str, ...] | None = None
    fail_fast: bool = False
    max_evidence: int = 20
    source: Path | None = None
    plugins: list[str] = field(default_factory=list)


def _strip_comment(line: str) -> str:
    quote: str | None = None
    escaped = False
    for index, character in enumerate(line):
        if escaped:
            escaped = False
        elif character == "\\" and quote == '"':
            escaped = True
        elif character in {"'", '"'}:
            quote = None if quote == character else character if quote is None else quote
        elif character == "#" and quote is None:
            return line[:index].strip()
    return line.strip()


def _value(text: str) -> Any:
    text = text.strip()
    if text in {"true", "false"}:
        return text == "true"
    if text.startswith(("[", '"', "'")):
        try:
            return ast.literal_eval(text)
        except (SyntaxError, ValueError) as exc:
            raise ValueError(f"Invalid TOML value: {text}") from exc
    if re.fullmatch(r"[+-]?\d+", text):
        return int(text)
    if re.fullmatch(r"[+-]?(?:\d+\.\d*|\d*\.\d+)(?:[eE][+-]?\d+)?", text):
        number = float(text)
        if math.isfinite(number):
            return number
    raise ValueError(f"Invalid TOML value: {text}")


def _parse_toml(text: str) -> dict[str, Any]:
    """Parse the TOML subset needed by DLPreflight on Python 3.10."""
    data: dict[str, Any] = {}
    section: tuple[str, ...] = ()
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        line = _strip_comment(lines[index])
        index += 1
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            raw_section = line.strip("[]").strip()
            if not raw_section or not re.fullmatch(r"[A-Za-z0-9_.-]+", raw_section):
                raise ValueError(f"Invalid TOML section: {line}")
            section = tuple(raw_section.split("."))
            node = data
            for part in section:
                node = node.setdefault(part, {})
                if not isinstance(node, dict):
                    raise ValueError(f"Invalid TOML section: {line}")
            continue
        if section not in {(), ("dlpreflight",), ("tool", "dlpreflight")}:
            continue
        if "=" not in line:
            raise ValueError(f"Invalid TOML assignment: {line}")
        key, raw_value = (part.strip() for part in line.split("=", 1))
        if not re.fullmatch(r"[A-Za-z0-9_-]+", key):
            raise ValueError(f"Invalid TOML key: {key}")
        while raw_value.count("[") > raw_value.count("]") and index < len(lines):
            raw_value += "\n" + _strip_comment(lines[index])
            index += 1
        if section == () and key not in {
            "include",
            "exclude",
            "plugins",
            "fail_fast",
            "max_evidence",
        }:
            continue
        node = data
        for part in section:
            node = node[part]
        node[key] = _value(raw_value)
    return data


def _load_toml(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    try:
        if tomllib is None:
            return _parse_toml(text)
        return tomllib.loads(text)
    except (ValueError, SyntaxError) as exc:
        raise ValueError(f"Invalid TOML configuration in {path}: {exc}") from exc


def _validated(values: Any, source: Path) -> DLPreflightConfig:
    if not isinstance(values, dict):
        raise ValueError(f"Configuration in {source} must be a table")
    include = values.get("include")
    exclude = values.get("exclude")
    for name, items in (("include", include), ("exclude", exclude)):
        if items is not None and (
            not isinstance(items, (list, tuple))
            or any(not isinstance(item, str) or not item.strip() for item in items)
        ):
            raise ValueError(f"{name} must be a list of non-empty strings")
    plugins = values.get("plugins", [])
    if not isinstance(plugins, (list, tuple)) or any(
        not isinstance(item, str) or not item.strip() for item in plugins
    ):
        raise ValueError("plugins must be a list of non-empty strings")
    fail_fast = values.get("fail_fast", False)
    if not isinstance(fail_fast, bool):
        raise ValueError("fail_fast must be a boolean")
    max_evidence = values.get("max_evidence", 20)
    if isinstance(max_evidence, bool) or not isinstance(max_evidence, int) or max_evidence < 0:
        raise ValueError("max_evidence must be a non-negative integer")
    return DLPreflightConfig(
        include=tuple(include) if include is not None else None,
        exclude=tuple(exclude) if exclude is not None else None,
        plugins=list(plugins),
        fail_fast=fail_fast,
        max_evidence=max_evidence,
        source=source,
    )


def load_config(start_dir: str | Path | None = None) -> DLPreflightConfig:
    """Load the nearest project configuration, preferring dlpreflight.toml."""
    directory = Path.cwd() if start_dir is None else Path(start_dir)
    if directory.is_file():
        directory = directory.parent
    for candidate in (directory, *directory.parents):
        standalone = candidate / "dlpreflight.toml"
        if standalone.is_file():
            values = _load_toml(standalone)
            return _validated(values.get("dlpreflight", values), standalone)
        project = candidate / "pyproject.toml"
        if project.is_file():
            values = _load_toml(project)
            tool = values.get("tool", {})
            if isinstance(tool, dict) and "dlpreflight" in tool:
                return _validated(tool["dlpreflight"], project)
    return DLPreflightConfig()


__all__ = ["DLPreflightConfig", "load_config", "_parse_toml"]

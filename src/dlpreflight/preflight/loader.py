from __future__ import annotations

import importlib.util
from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class PreflightBundle:
    model: Any
    dataloader: Any
    loss_fn: Any
    device: str | None = None
    max_evidence: int | None = None
    batch_unpacker: Callable[[Any], tuple[Any, Any]] | None = None


def load_preflight_bundle(target: str) -> PreflightBundle:
    """Load a user factory and normalize its result into a preflight bundle."""
    if not isinstance(target, str) or not target or ":" not in target:
        raise ValueError("target must be a non-empty 'module_or_path:attribute' string")
    module_or_path, attr_name = target.rsplit(":", 1)
    if not module_or_path or not attr_name:
        raise ValueError("target must include both module_or_path and attribute")

    path = Path(module_or_path)
    if module_or_path.endswith(".py") or path.is_file():
        if not path.is_file():
            raise FileNotFoundError(module_or_path)
        spec = importlib.util.spec_from_file_location(
            f"_dlpreflight_mcp_target_{abs(hash(path.resolve()))}",
            path,
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"Unable to load target file: {module_or_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    else:
        module = import_module(module_or_path)

    factory = getattr(module, attr_name, None)
    if not callable(factory):
        raise TypeError(f"Target attribute is not callable: {attr_name}")
    bundle = factory()
    if isinstance(bundle, (tuple, list)) and len(bundle) == 3:
        model, dataloader, loss_fn = bundle
        return PreflightBundle(model, dataloader, loss_fn)
    if isinstance(bundle, dict):
        required = {"model", "dataloader", "loss_fn"}
        missing = required - bundle.keys()
        if missing:
            raise ValueError(
                f"Factory result is missing required keys: {', '.join(sorted(missing))}"
            )
        return PreflightBundle(
            model=bundle["model"],
            dataloader=bundle["dataloader"],
            loss_fn=bundle["loss_fn"],
            device=bundle.get("device"),
            max_evidence=bundle.get("max_evidence"),
            batch_unpacker=bundle.get("batch_unpacker"),
        )
    raise ValueError("Factory must return a 3-item tuple/list or a bundle dictionary")


__all__ = ["PreflightBundle", "load_preflight_bundle"]

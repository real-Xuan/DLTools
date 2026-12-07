from __future__ import annotations

import copy
import random
import sys
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from dlpreflight.utils import optional_import


def _torch() -> Any:
    return optional_import("torch", "pip install dlpreflight[torch]")


@dataclass(slots=True)
class PreflightContext:
    model: Any
    dataloader: Iterable[Any]
    loss_fn: Callable[[Any, Any], Any]
    device: str | None = None
    max_evidence: int = 20
    batch_unpacker: Callable[[Any], tuple[Any, Any]] | None = None
    _cached_batch: tuple[Any, Any] | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        torch = _torch()
        if not isinstance(self.model, torch.nn.Module):
            raise TypeError("PreflightContext.model must be a torch.nn.Module")
        if not callable(self.loss_fn):
            raise TypeError("PreflightContext.loss_fn must be callable")
        if not isinstance(self.dataloader, Iterable):
            raise TypeError("PreflightContext.dataloader must be iterable")
        if isinstance(self.max_evidence, bool) or not isinstance(self.max_evidence, int):
            raise TypeError("PreflightContext.max_evidence must be an integer")
        if self.max_evidence < 0:
            raise ValueError("PreflightContext.max_evidence must be non-negative")

    def resolve_device(self) -> Any:
        torch = _torch()
        if self.device is not None:
            return torch.device(self.device)
        for parameter in self.model.parameters():
            return parameter.device
        for buffer in self.model.buffers():
            return buffer.device
        return torch.device("cpu")

    def move_to_device(self, obj: Any) -> Any:
        torch = _torch()
        device = self.resolve_device()

        def move(value: Any) -> Any:
            if torch.is_tensor(value):
                return value.to(device)
            if isinstance(value, tuple):
                return tuple(move(item) for item in value)
            if isinstance(value, list):
                return [move(item) for item in value]
            if isinstance(value, dict):
                return {key: move(item) for key, item in value.items()}
            return value

        return move(obj)

    def sample_batch(self) -> tuple[Any, Any]:
        if self._cached_batch is not None:
            return self._cached_batch
        try:
            batch = next(iter(self.dataloader))
        except StopIteration as exc:
            raise ValueError("PreflightContext.dataloader is empty") from exc

        if self.batch_unpacker is None:
            unpacked = batch
        else:
            unpacked = self.batch_unpacker(batch)
        if not isinstance(unpacked, (tuple, list)) or len(unpacked) != 2:
            raise ValueError("A batch must contain exactly (inputs, targets)")

        self._cached_batch = (unpacked[0], unpacked[1])
        return self._cached_batch


@contextmanager
def preserve_state(model: Any) -> Iterator[None]:
    torch = _torch()
    modules = list(model.modules())
    training_modes = [(module, module.training) for module in modules]
    state = model.state_dict()
    state_snapshot = OrderedDict(
        (
            key,
            value.detach().cpu().clone()
            if torch.is_tensor(value)
            else copy.deepcopy(value),
        )
        for key, value in state.items()
    )
    if hasattr(state, "_metadata"):
        state_snapshot._metadata = copy.deepcopy(state._metadata)
    gradients = [
        (parameter, None if parameter.grad is None else parameter.grad.detach().clone())
        for parameter in model.parameters()
    ]
    python_rng = random.getstate()
    torch_rng = torch.get_rng_state()
    numpy = sys.modules.get("numpy")
    numpy_rng = numpy.random.get_state() if numpy is not None else None
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None

    try:
        yield
    finally:
        for module, training in training_modes:
            module.training = training
        model.load_state_dict(state_snapshot, strict=True)
        for parameter, gradient in gradients:
            parameter.grad = gradient
        random.setstate(python_rng)
        torch.set_rng_state(torch_rng)
        if numpy_rng is not None:
            numpy.random.set_state(numpy_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)

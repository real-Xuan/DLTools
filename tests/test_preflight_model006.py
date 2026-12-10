from __future__ import annotations

import random

import pytest

from dlpreflight.core import Severity
from dlpreflight.preflight.amp_rules import MODEL006_RULE, check_amp_stability
from dlpreflight.preflight.context import PreflightContext


def test_cpu_bfloat16_probe_passes_and_preserves_state() -> None:
    torch = pytest.importorskip("torch")
    model = torch.nn.Sequential(
        torch.nn.Linear(2, 4), torch.nn.ReLU(), torch.nn.Dropout(), torch.nn.Linear(4, 1)
    )
    model.eval()
    model[2].train()
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)
    inputs = torch.tensor([[0.5, 1.0], [-1.0, 0.25], [2.0, -0.5]])
    targets = torch.zeros(3, 1)
    context = PreflightContext(model, [(inputs, targets)], torch.nn.MSELoss(), device="cpu")
    weights = [parameter.detach().clone() for parameter in model.parameters()]
    gradients = [parameter.grad.detach().clone() for parameter in model.parameters()]
    modes = [module.training for module in model.modules()]
    torch_rng = torch.get_rng_state().clone()
    python_rng = random.getstate()

    finding = check_amp_stability(context, dtype="bfloat16")[0]

    assert finding.severity is Severity.PASS
    assert [module.training for module in model.modules()] == modes
    assert all(
        torch.equal(parameter, weight)
        for parameter, weight in zip(model.parameters(), weights, strict=True)
    )
    assert all(
        torch.equal(parameter.grad, gradient)
        for parameter, gradient in zip(model.parameters(), gradients, strict=True)
    )
    assert torch.equal(torch.get_rng_state(), torch_rng)
    assert random.getstate() == python_rng
    assert MODEL006_RULE.fn is check_amp_stability


def test_amp_overflow_is_reported() -> None:
    torch = pytest.importorskip("torch")

    class Overflow(torch.nn.Module):
        def forward(self, inputs):
            return inputs * float("inf")

    model = Overflow()
    context = PreflightContext(
        model,
        [(torch.ones(2, 1), torch.zeros(2, 1))],
        torch.nn.MSELoss(),
        device="cpu",
    )

    finding = check_amp_stability(context, dtype="bf16")[0]

    assert finding.severity is Severity.ERROR
    assert finding.evidence["output_non_finite"] or finding.evidence["loss_non_finite"]


def test_unsupported_amp_backend_returns_info(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(1, 1)
    context = PreflightContext(
        model, [(torch.ones(1, 1), torch.zeros(1, 1))], torch.nn.MSELoss()
    )

    def unsupported(**_kwargs):
        raise RuntimeError("device does not support bfloat16")

    monkeypatch.setattr(torch.amp, "autocast", unsupported)
    finding = check_amp_stability(context, dtype="bf16")[0]

    assert finding.severity is Severity.INFO
    assert finding.title == "AMP stability check skipped"


def test_invalid_amp_dtype_is_rejected() -> None:
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(1, 1)
    context = PreflightContext(
        model, [(torch.ones(1, 1), torch.zeros(1, 1))], torch.nn.MSELoss()
    )

    with pytest.raises(ValueError):
        check_amp_stability(context, dtype="float32")

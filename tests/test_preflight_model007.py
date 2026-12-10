from __future__ import annotations

import pytest

from dlpreflight.preflight.arch_rules import MODEL007_RULE, check_architecture_traps
from dlpreflight.preflight.context import PreflightContext

torch = pytest.importorskip("torch")


def _check(model, inputs, targets):
    context = PreflightContext(
        model=model,
        dataloader=[(inputs, targets)],
        loss_fn=torch.nn.CrossEntropyLoss(),
    )
    return check_architecture_traps(context)[0]


def test_batchnorm_single_sample_is_an_error() -> None:
    model = torch.nn.Sequential(torch.nn.BatchNorm1d(4), torch.nn.Linear(4, 2))
    finding = _check(model, torch.ones(1, 4), torch.tensor([0]))

    assert finding.severity.value == "error"
    assert finding.evidence["batchnorm_batch_size_one"]


def test_batchnorm_batch_two_passes() -> None:
    model = torch.nn.Sequential(torch.nn.BatchNorm1d(4), torch.nn.Linear(4, 2))
    finding = _check(model, torch.ones(2, 4), torch.tensor([0, 1]))

    assert finding.severity.value == "pass"


def test_constant_trainable_weight_warns() -> None:
    model = torch.nn.Linear(4, 2)
    with torch.no_grad():
        model.weight.zero_()
    finding = _check(model, torch.ones(2, 4), torch.tensor([0, 1]))

    assert finding.severity.value == "warn"
    assert finding.evidence["degenerate_weights"] == ["weight"]


def test_unused_trainable_parameter_warns_for_ddp() -> None:
    class PartiallyUsed(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.used = torch.nn.Linear(4, 2)
            self.unused = torch.nn.Linear(4, 2)

        def forward(self, inputs):
            return self.used(inputs)

    finding = _check(PartiallyUsed(), torch.ones(2, 4), torch.tensor([0, 1]))

    assert finding.severity.value == "warn"
    assert finding.evidence["unused_parameters"] == ["unused.weight", "unused.bias"]
    assert "DistributedDataParallel" in finding.fix_hint


def test_rule_restores_model_weights_gradients_mode_and_rng() -> None:
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Dropout(), torch.nn.Linear(4, 2))
    model.eval()
    model[1].train()
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)
    weights = [parameter.detach().clone() for parameter in model.parameters()]
    gradients = [parameter.grad.detach().clone() for parameter in model.parameters()]
    modes = [module.training for module in model.modules()]
    rng = torch.get_rng_state().clone()

    _check(model, torch.ones(2, 4), torch.tensor([0, 1]))

    assert [module.training for module in model.modules()] == modes
    assert all(
        torch.equal(value, old) for value, old in zip(model.parameters(), weights, strict=True)
    )
    assert all(
        torch.equal(parameter.grad, old)
        for parameter, old in zip(model.parameters(), gradients, strict=True)
    )
    assert torch.equal(torch.get_rng_state(), rng)
    assert MODEL007_RULE.code == "MODEL007"

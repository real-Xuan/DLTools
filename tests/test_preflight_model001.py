import random

import pytest

from dlpreflight.core import Severity
from dlpreflight.preflight import PreflightContext
from dlpreflight.preflight.overfit_rules import (
    MODEL001_RULE,
    check_overfit_one_batch,
)

torch = pytest.importorskip("torch")


def make_context(model, loss_fn=None):
    inputs = torch.tensor([[-1.0, 0.5], [0.5, 1.0], [1.0, -0.5], [2.0, 1.0]])
    targets = inputs[:, :1] * 2 - inputs[:, 1:] * 0.5
    return PreflightContext(
        model=model,
        dataloader=[(inputs, targets)],
        loss_fn=loss_fn or torch.nn.functional.mse_loss,
    )


def test_model001_overfits_a_synthetic_batch():
    torch.manual_seed(7)
    model = torch.nn.Sequential(
        torch.nn.Linear(2, 8),
        torch.nn.Tanh(),
        torch.nn.Linear(8, 1),
    )
    finding = check_overfit_one_batch(make_context(model), steps=30)[0]

    assert MODEL001_RULE.code == "MODEL001"
    assert finding.severity is Severity.PASS
    assert finding.evidence["final_loss"] < finding.evidence["initial_loss"]


def test_model001_reports_frozen_model():
    model = torch.nn.Linear(2, 1)
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    finding = check_overfit_one_batch(make_context(model))[0]

    assert finding.severity is Severity.ERROR
    assert finding.evidence["steps_run"] == 0


@pytest.mark.parametrize(
    "loss_fn",
    [
        lambda outputs, targets: outputs.detach().square().mean(),
        lambda outputs, targets: outputs.sum() * float("nan"),
    ],
)
def test_model001_reports_detached_or_non_finite_loss(loss_fn):
    finding = check_overfit_one_batch(
        make_context(torch.nn.Linear(2, 1), loss_fn)
    )[0]

    assert finding.severity is Severity.ERROR


def test_model001_restores_model_state_and_rng():
    model = torch.nn.Sequential(
        torch.nn.Linear(2, 4),
        torch.nn.Dropout(0.5),
        torch.nn.Linear(4, 1),
    )
    model.eval()
    state = {key: value.clone() for key, value in model.state_dict().items()}
    modes = [module.training for module in model.modules()]
    torch_rng = torch.get_rng_state().clone()
    python_rng = random.getstate()

    check_overfit_one_batch(make_context(model))

    assert [module.training for module in model.modules()] == modes
    assert all(
        torch.equal(model.state_dict()[key], value) for key, value in state.items()
    )
    assert torch.equal(torch.get_rng_state(), torch_rng)
    assert random.getstate() == python_rng


@pytest.mark.parametrize(
    "parameters",
    [
        {"steps": 0},
        {"steps": 1.5},
        {"lr": 0},
        {"lr": float("nan")},
        {"lr": float("inf")},
        {"min_drop_ratio": 0},
        {"min_drop_ratio": 1.1},
        {"min_drop_ratio": float("nan")},
    ],
)
def test_model001_rejects_invalid_hyperparameters(parameters):
    with pytest.raises(ValueError):
        check_overfit_one_batch(make_context(torch.nn.Linear(2, 1)), **parameters)

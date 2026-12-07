import math

import pytest

from dlpreflight.core import Severity
from dlpreflight.preflight.context import PreflightContext
from dlpreflight.preflight.loss_rules import MODEL002_RULE, check_initial_loss

torch = pytest.importorskip("torch")


def make_context(model, inputs, targets, loss_fn):
    return PreflightContext(
        model=model,
        dataloader=[(inputs, targets)],
        loss_fn=loss_fn,
    )


def test_randomly_initialized_ten_class_model_passes():
    model = torch.nn.Linear(2, 10)
    with torch.no_grad():
        model.weight.zero_()
        model.bias.zero_()
    ctx = make_context(
        model,
        torch.ones(1, 2),
        torch.tensor([3]),
        torch.nn.CrossEntropyLoss(),
    )

    finding = check_initial_loss(ctx)[0]

    assert finding.code == "MODEL002"
    assert finding.severity is Severity.PASS
    assert finding.evidence["num_classes"] == 10
    assert finding.evidence["expected_loss"] == pytest.approx(math.log(10))
    assert MODEL002_RULE.fn is check_initial_loss


def test_scaled_weights_warn_for_loss_far_from_baseline():
    model = torch.nn.Linear(1, 10)
    with torch.no_grad():
        model.weight.zero_()
        model.bias.zero_()
        model.weight[0, 0] = 1.0
        model.weight.mul_(100)
    ctx = make_context(
        model,
        torch.ones(1, 1),
        torch.tensor([1]),
        torch.nn.CrossEntropyLoss(),
    )

    finding = check_initial_loss(ctx)[0]

    assert finding.severity is Severity.WARN
    assert finding.evidence["deviation_ratio"] > 3.0


@pytest.mark.parametrize("nonfinite", [float("nan"), float("inf")])
def test_nonfinite_loss_is_error(nonfinite):
    model = torch.nn.Linear(2, 10)
    ctx = make_context(
        model,
        torch.ones(1, 2),
        torch.tensor([0]),
        lambda outputs, targets: outputs.new_tensor(nonfinite),
    )

    finding = check_initial_loss(ctx)[0]

    assert finding.severity is Severity.ERROR
    assert not math.isfinite(finding.evidence["initial_loss"])
    assert set(finding.evidence) == {
        "initial_loss",
        "expected_loss",
        "num_classes",
        "deviation_ratio",
    }


def test_regression_loss_with_float_targets_has_no_class_baseline():
    model = torch.nn.Linear(2, 3)
    ctx = make_context(
        model,
        torch.ones(1, 2),
        torch.zeros(1, 3),
        torch.nn.MSELoss(),
    )

    finding = check_initial_loss(ctx)[0]

    assert finding.severity is Severity.INFO
    assert finding.evidence["num_classes"] is None
    assert finding.evidence["expected_loss"] is None


def test_probe_restores_model_state_mode_and_rng():
    model = torch.nn.Sequential(torch.nn.Linear(2, 10), torch.nn.Dropout())
    model.train()
    inputs = torch.ones(1, 2)
    targets = torch.tensor([2])
    ctx = make_context(model, inputs, targets, torch.nn.CrossEntropyLoss())
    weights = [parameter.detach().clone() for parameter in model.parameters()]
    modes = [module.training for module in model.modules()]
    rng = torch.get_rng_state().clone()

    check_initial_loss(ctx)

    assert [module.training for module in model.modules()] == modes
    assert all(
        torch.equal(parameter, weight)
        for parameter, weight in zip(model.parameters(), weights, strict=True)
    )
    assert torch.equal(torch.get_rng_state(), rng)

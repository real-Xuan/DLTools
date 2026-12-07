import pytest

from dlpreflight.core import Severity
from dlpreflight.doctor import DOCTOR001_RULE, check_lr_range, find_lr
from dlpreflight.preflight.context import PreflightContext

torch = pytest.importorskip("torch")


def make_model():
    torch.manual_seed(12)
    return torch.nn.Linear(2, 1)


def make_data():
    return [
        (torch.tensor([[1.0, 0.0], [0.0, 1.0]]), torch.ones(2, 1)),
        (torch.tensor([[1.0, 1.0], [-1.0, 0.5]]), torch.zeros(2, 1)),
    ]


def test_lr_sweep_suggests_rate_and_cycles_short_dataloader():
    model = make_model()
    result = find_lr(
        model,
        make_data(),
        torch.nn.MSELoss(),
        min_lr=1e-4,
        max_lr=1.0,
        num_steps=12,
    )

    assert result.finding.severity is Severity.PASS
    assert 1e-4 <= result.suggested_lr <= 1.0
    assert len(result.lrs) == len(result.losses) >= 1
    assert result.finding.evidence["steps_run"] == len(result.losses)


def test_lr_sweep_cycles_single_use_dataloader():
    result = find_lr(
        make_model(),
        iter(make_data()),
        torch.nn.MSELoss(),
        min_lr=1e-5,
        max_lr=1e-4,
        num_steps=5,
    )

    assert len(result.losses) == 5


def test_lr_sweep_restores_model_state_gradients_modes_and_rng():
    model = torch.nn.Sequential(torch.nn.Linear(2, 3), torch.nn.Dropout(), torch.nn.Linear(3, 1))
    model.eval()
    parameters = list(model.parameters())
    for parameter in parameters:
        parameter.grad = torch.full_like(parameter, 0.25)
    weights = [parameter.detach().clone() for parameter in parameters]
    gradients = [parameter.grad.clone() for parameter in parameters]
    modes = [module.training for module in model.modules()]
    rng = torch.get_rng_state().clone()

    find_lr(model, make_data(), torch.nn.MSELoss(), num_steps=6)

    assert [module.training for module in model.modules()] == modes
    assert all(
        torch.equal(parameter, weight)
        for parameter, weight in zip(parameters, weights, strict=True)
    )
    assert all(
        torch.equal(parameter.grad, gradient)
        for parameter, gradient in zip(parameters, gradients, strict=True)
    )
    assert torch.equal(torch.get_rng_state(), rng)


@pytest.mark.parametrize(
    "loss_fn",
    [
        lambda outputs, targets: torch.tensor(float("nan")),
        lambda outputs, targets: outputs.sum() * 0.0 + float("nan"),
    ],
)
def test_non_finite_loss_is_an_error(loss_fn):
    result = find_lr(make_model(), make_data(), loss_fn, num_steps=5)

    assert result.finding.severity is Severity.ERROR
    assert result.suggested_lr is None


def test_frozen_model_is_an_error():
    model = make_model()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    result = find_lr(model, make_data(), torch.nn.MSELoss(), num_steps=5)

    assert result.finding.severity is Severity.ERROR
    assert result.suggested_lr is None


def test_loss_that_never_decreases_is_a_warning():
    result = find_lr(
        make_model(),
        make_data(),
        lambda outputs, targets: outputs.sum() * 0.0 + 1.0,
        num_steps=5,
    )

    assert result.finding.severity is Severity.WARN
    assert result.suggested_lr is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_lr": 1.0, "max_lr": 1.0},
        {"num_steps": 4},
        {"smooth_beta": 1.0},
        {"diverge_factor": 1.0},
        {"min_lr": float("nan")},
        {"max_lr": float("inf")},
        {"smooth_beta": float("-inf")},
        {"diverge_factor": float("nan")},
    ],
)
def test_invalid_parameters_raise_value_error(kwargs):
    with pytest.raises(ValueError):
        find_lr(make_model(), make_data(), torch.nn.MSELoss(), **kwargs)


def test_lr_rule_contract():
    model = make_model()
    context = PreflightContext(model, make_data(), torch.nn.MSELoss())

    findings = check_lr_range(context)

    assert DOCTOR001_RULE.scope == "doctor"
    assert DOCTOR001_RULE.fn is check_lr_range
    assert len(findings) == 1
    assert findings[0].code == "DOCTOR001"

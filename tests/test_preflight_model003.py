import pytest

from dlpreflight.core import Severity
from dlpreflight.preflight.context import PreflightContext
from dlpreflight.preflight.grad_rules import MODEL003_RULE, check_gradient_flow

torch = pytest.importorskip("torch")


def make_context(model, *, loss_fn=None, max_evidence=20):
    return PreflightContext(
        model=model,
        dataloader=[(torch.ones(4, 2), torch.ones(4, 1))],
        loss_fn=loss_fn or torch.nn.MSELoss(),
        max_evidence=max_evidence,
    )


def test_healthy_mlp_has_finite_gradient_flow():
    model = torch.nn.Sequential(
        torch.nn.Linear(2, 4),
        torch.nn.ReLU(),
        torch.nn.Linear(4, 1),
    )

    finding = check_gradient_flow(make_context(model))[0]

    assert finding.code == MODEL003_RULE.code
    assert finding.severity is Severity.PASS
    assert finding.evidence["trainable_param_count"] == 4


def test_unused_branch_is_an_error_with_missing_parameter_names():
    class BranchedModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.used = torch.nn.Linear(2, 1)
            self.unused = torch.nn.Linear(2, 1)

        def forward(self, inputs):
            return self.used(inputs)

    finding = check_gradient_flow(make_context(BranchedModel()))[0]

    assert finding.severity is Severity.ERROR
    assert finding.evidence["missing_grad_count"] == 2
    assert finding.evidence["missing_grad_params"] == ["unused.weight", "unused.bias"]


def test_zero_gradients_are_a_warning():
    model = torch.nn.Linear(2, 1)
    context = make_context(model, loss_fn=lambda outputs, targets: outputs.sum() * 0.0)

    finding = check_gradient_flow(context)[0]

    assert finding.severity is Severity.WARN
    assert finding.evidence["dead_grad_count"] == 2


def test_exploding_gradients_are_a_warning():
    model = torch.nn.Linear(2, 1)
    context = make_context(
        model,
        loss_fn=lambda outputs, targets: torch.nn.functional.mse_loss(outputs, targets)
        * 1e6,
    )

    finding = check_gradient_flow(context)[0]

    assert finding.severity is Severity.WARN
    assert finding.evidence["exploding_grad_count"] >= 1


def test_evidence_is_capped_and_model_gradients_and_rng_are_restored():
    class BranchedModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.used = torch.nn.Sequential(
                torch.nn.Linear(2, 3),
                torch.nn.Dropout(0.5),
                torch.nn.Linear(3, 1),
            )
            self.unused = torch.nn.Linear(2, 1)

        def forward(self, inputs):
            return self.used(inputs)

    model = BranchedModel()
    model.train()
    for parameter in model.parameters():
        parameter.grad = torch.full_like(parameter, 0.25)
    parameters = list(model.parameters())
    weights = [parameter.detach().clone() for parameter in parameters]
    gradients = [parameter.grad.clone() for parameter in parameters]
    modes = [module.training for module in model.modules()]
    rng_state = torch.get_rng_state().clone()
    context = make_context(
        model,
        loss_fn=lambda outputs, targets: outputs.sum() * 0.0,
        max_evidence=1,
    )

    finding = check_gradient_flow(context)[0]

    assert finding.severity is Severity.ERROR
    for key in (
        "non_finite_params",
        "missing_grad_params",
        "dead_grad_params",
        "exploding_grad_params",
    ):
        assert len(finding.evidence[key]) <= context.max_evidence
    assert finding.evidence["missing_grad_count"] == 2
    assert [module.training for module in model.modules()] == modes
    assert all(
        torch.equal(parameter, weight)
        for parameter, weight in zip(parameters, weights, strict=True)
    )
    assert all(
        torch.equal(parameter.grad, gradient)
        for parameter, gradient in zip(parameters, gradients, strict=True)
    )
    assert torch.equal(torch.get_rng_state(), rng_state)


def test_no_trainable_parameters_is_a_warning():
    model = torch.nn.Linear(2, 1)
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    finding = check_gradient_flow(make_context(model))[0]

    assert finding.severity is Severity.WARN
    assert finding.evidence["trainable_param_count"] == 0


@pytest.mark.parametrize(
    ("zero_tol", "explode_tol"),
    [(float("nan"), 1.0), (0.0, float("inf")), (-1.0, 1.0), (1.0, 1.0)],
)
def test_invalid_thresholds_are_rejected(zero_tol, explode_tol):
    with pytest.raises(ValueError, match="Thresholds must be finite"):
        check_gradient_flow(
            make_context(torch.nn.Linear(2, 1)),
            zero_tol=zero_tol,
            explode_tol=explode_tol,
        )

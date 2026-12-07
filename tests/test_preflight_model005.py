import random
import time

import pytest

from dlpreflight.core import Severity
from dlpreflight.preflight import PreflightContext
from dlpreflight.preflight.io_rules import MODEL005_RULE, check_dataloader_io

torch = pytest.importorskip("torch")


def make_context(dataloader, model=None):
    return PreflightContext(
        model=model or torch.nn.Linear(2, 1),
        dataloader=dataloader,
        loss_fn=torch.nn.MSELoss(),
    )


def test_fast_dataloader_reports_timing_evidence():
    batch = (torch.ones(2, 2), torch.ones(2, 1))
    finding = check_dataloader_io(make_context([batch] * 4), num_batches=2)[0]

    assert MODEL005_RULE.code == finding.code == "MODEL005"
    assert finding.severity in {Severity.PASS, Severity.WARN, Severity.ERROR}
    assert finding.evidence["batches_timed"] == 2
    assert finding.evidence["mean_io_ms"] >= 0
    assert finding.evidence["mean_compute_ms"] >= 0
    assert 0 <= finding.evidence["io_ratio"] <= 1


def test_slow_dataloader_is_reported_as_io_bottleneck():
    batch = (torch.ones(2, 2), torch.ones(2, 1))

    def slow_batches():
        for _ in range(4):
            time.sleep(0.02)
            yield batch

    finding = check_dataloader_io(make_context(slow_batches()), num_batches=2)[0]

    assert finding.severity in {Severity.WARN, Severity.ERROR}
    assert finding.evidence["io_ratio"] >= 0.7


def test_single_batch_dataloader_does_not_crash():
    batch = (torch.ones(2, 2), torch.ones(2, 1))

    finding = check_dataloader_io(make_context([batch]))[0]

    assert finding.severity is Severity.INFO
    assert finding.evidence["batches_timed"] == 0


def test_probe_restores_model_state_and_rng():
    model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Dropout())
    model.eval()
    model[1].train()
    for parameter in model.parameters():
        parameter.grad = torch.full_like(parameter, 0.25)
    weights = [parameter.detach().clone() for parameter in model.parameters()]
    gradients = [parameter.grad.clone() for parameter in model.parameters()]
    modes = [module.training for module in model.modules()]
    random.seed(41)
    python_rng = random.getstate()
    torch.manual_seed(73)
    torch_rng = torch.get_rng_state().clone()
    batch = (torch.ones(2, 2), torch.ones(2, 2))

    def batches():
        for _ in range(4):
            random.random()
            yield batch

    check_dataloader_io(make_context(batches(), model=model), num_batches=2)

    assert [module.training for module in model.modules()] == modes
    assert all(
        torch.equal(parameter, weight)
        for parameter, weight in zip(model.parameters(), weights, strict=True)
    )
    assert all(
        torch.equal(parameter.grad, gradient)
        for parameter, gradient in zip(model.parameters(), gradients, strict=True)
    )
    assert random.getstate() == python_rng
    assert torch.equal(torch.get_rng_state(), torch_rng)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"num_batches": 0}, ValueError),
        ({"num_batches": True}, ValueError),
        ({"warn_ratio": 0.0}, ValueError),
        ({"error_ratio": 1.1}, ValueError),
        ({"warn_ratio": 0.8, "error_ratio": 0.7}, ValueError),
    ],
)
def test_invalid_parameters_raise(kwargs, error):
    batch = (torch.ones(2, 2), torch.ones(2, 1))

    with pytest.raises(error):
        check_dataloader_io(make_context([batch] * 2), **kwargs)

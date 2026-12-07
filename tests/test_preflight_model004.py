import random

import pytest

from dlpreflight.core import Severity
from dlpreflight.preflight import PreflightContext
from dlpreflight.preflight.memory_rules import MODEL004_RULE, check_max_safe_batch_size

torch = pytest.importorskip("torch")


def make_context(model=None, batch_size=4):
    model = model or torch.nn.Linear(2, 1)
    inputs = torch.ones(batch_size, 2)
    targets = torch.ones(batch_size, 1)
    return PreflightContext(
        model=model,
        dataloader=[(inputs, targets)],
        loss_fn=torch.nn.MSELoss(),
    )


def fail_above(limit):
    def probe(batch_size):
        if batch_size > limit:
            raise RuntimeError("CUDA out of memory")

    return probe


def test_binary_search_finds_maximum_oom_safe_batch_size():
    findings = check_max_safe_batch_size(
        make_context(), max_batch_size=64, probe_fn=fail_above(37)
    )

    assert findings[0].severity is Severity.PASS
    assert findings[0].evidence == {
        "max_passing_batch_size": 37,
        "recommended_batch_size": 31,
        "oom_batch_size": 38,
        "safety_factor": 0.85,
        "probes_run": 12,
    }


def test_oom_at_starting_batch_size_returns_error():
    finding = check_max_safe_batch_size(
        make_context(),
        probe_fn=fail_above(0),
    )[0]

    assert finding.severity is Severity.ERROR
    assert finding.evidence["recommended_batch_size"] == 0
    assert finding.evidence["oom_batch_size"] == 1
    assert finding.evidence["probes_run"] == 1


def test_torch_cuda_oom_exception_is_recognized():
    def probe(_):
        raise torch.cuda.OutOfMemoryError("allocator exhausted")

    finding = check_max_safe_batch_size(make_context(), probe_fn=probe)[0]

    assert finding.severity is Severity.ERROR
    assert finding.evidence["oom_batch_size"] == 1


def test_sample_batch_above_recommendation_returns_warning():
    finding = check_max_safe_batch_size(
        make_context(batch_size=16),
        max_batch_size=32,
        probe_fn=fail_above(10),
    )[0]

    assert finding.severity is Severity.WARN
    assert finding.evidence["max_passing_batch_size"] == 10
    assert finding.evidence["recommended_batch_size"] == 8


def test_cpu_model_probe_preserves_weights_and_rng():
    model = torch.nn.Sequential(torch.nn.Linear(2, 4), torch.nn.Dropout(), torch.nn.Linear(4, 1))
    ctx = make_context(model)
    weights = [parameter.detach().clone() for parameter in model.parameters()]
    python_rng = random.getstate()
    torch_rng = torch.get_rng_state().clone()
    modes = [module.training for module in model.modules()]

    finding = check_max_safe_batch_size(ctx, max_batch_size=8)[0]

    assert finding.severity is Severity.PASS
    assert finding.evidence["max_passing_batch_size"] == 8
    assert [module.training for module in model.modules()] == modes
    assert all(
        torch.equal(parameter, weight)
        for parameter, weight in zip(model.parameters(), weights, strict=True)
    )
    assert random.getstate() == python_rng
    assert torch.equal(torch.get_rng_state(), torch_rng)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"start_batch_size": 0}, ValueError),
        ({"start_batch_size": True}, ValueError),
        ({"max_batch_size": 0}, ValueError),
        ({"max_batch_size": 1.5}, ValueError),
        ({"max_batch_size": 2, "start_batch_size": 3}, ValueError),
        ({"safety_factor": 0.0}, ValueError),
        ({"safety_factor": 1.1}, ValueError),
        ({"safety_factor": float("nan")}, ValueError),
    ],
)
def test_invalid_parameters_raise_value_error(kwargs, error):
    with pytest.raises(error):
        check_max_safe_batch_size(make_context(), **kwargs)


def test_rule_metadata_matches_public_entrypoint():
    assert MODEL004_RULE.code == "MODEL004"
    assert MODEL004_RULE.name == "safe-batch-size"
    assert MODEL004_RULE.fn is check_max_safe_batch_size

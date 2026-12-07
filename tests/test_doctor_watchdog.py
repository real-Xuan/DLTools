import math

import pytest

from dlpreflight.core import Severity
from dlpreflight.doctor import ModelWatchdog, WatchEvent, watch

torch = pytest.importorskip("torch")


def test_healthy_forward_backward_passes():
    model = torch.nn.Linear(2, 1)

    with watch(model) as watchdog:
        model(torch.ones(1, 2, requires_grad=True)).sum().backward()

    assert watchdog.events == []
    assert watchdog.to_report().passed is True
    assert watchdog.to_findings()[0].severity is Severity.PASS


def test_forward_nan_identifies_layer():
    class NanLayer(torch.nn.Module):
        def forward(self, inputs):
            return {"nested": [inputs * float("nan")]}

    model = torch.nn.Sequential(NanLayer())

    with watch(model) as watchdog:
        with pytest.warns(UserWarning, match="received <class 'dict'>"):
            model(torch.ones(1))

    event = watchdog.events[0]
    assert isinstance(event, WatchEvent)
    assert (event.step, event.phase, event.layer, event.kind) == (1, "forward", "0", "nan")
    assert math.isnan(event.max_abs)
    assert watchdog.to_findings()[0].severity is Severity.ERROR


def test_exploding_activation_is_a_warning():
    model = torch.nn.Sequential(torch.nn.Identity())

    with watch(model, max_abs=10) as watchdog:
        model(torch.tensor([10.0]))

    assert watchdog.events[0].kind == "explode"
    assert watchdog.to_findings()[0].severity is Severity.WARN


def test_backward_inf_identifies_layer():
    model = torch.nn.Sequential(torch.nn.Linear(1, 1, bias=False))
    with torch.no_grad():
        model[0].weight.fill_(1)

    with watch(model) as watchdog:
        (model(torch.ones(1, 1, requires_grad=True)) * float("inf")).sum().backward()

    assert any(event.phase == "backward" and event.kind == "inf" for event in watchdog.events)
    assert watchdog.to_findings()[0].severity is Severity.ERROR


def test_backward_gradients_in_nested_outputs_are_inspected():
    class DictOutput(torch.nn.Module):
        def forward(self, inputs):
            return {"nested": [inputs * 2]}

    model = torch.nn.Sequential(DictOutput())

    with watch(model) as watchdog:
        with pytest.warns(UserWarning, match="received <class 'dict'>"):
            output = model(torch.ones(1, requires_grad=True))
        (output["nested"][0] * float("inf")).sum().backward()

    assert any(event.phase == "backward" and event.layer == "0" for event in watchdog.events)


def test_raise_on_error_removes_all_hooks():
    model = torch.nn.Sequential(torch.nn.Identity())

    with pytest.raises(RuntimeError, match="0"):
        with watch(model, raise_on_error=True):
            model(torch.tensor([float("nan")]))

    assert all(not module._forward_hooks for module in model.modules())
    assert all(not module._backward_hooks for module in model.modules())
    assert all(not module._forward_pre_hooks for module in model.modules())


def test_events_are_capped_and_total_anomalies_are_counted():
    model = torch.nn.Sequential(torch.nn.Identity())

    with watch(model, max_events=2) as watchdog:
        for _ in range(4):
            model(torch.tensor([float("nan")]))

    finding = watchdog.to_findings()[0]
    assert len(watchdog.events) == 2
    assert finding.evidence["total_anomalies"] == 4
    assert finding.evidence["counts"]["nan"] == 4


@pytest.mark.parametrize(
    ("model", "kwargs", "error"),
    [
        (object(), {}, TypeError),
        (torch.nn.Identity(), {"max_abs": float("inf")}, ValueError),
        (torch.nn.Identity(), {"max_abs": 0}, ValueError),
        (torch.nn.Identity(), {"max_events": 0}, ValueError),
        (torch.nn.Identity(), {"max_events": True}, ValueError),
    ],
)
def test_invalid_watch_arguments(model, kwargs, error):
    with pytest.raises(error):
        watch(model, **kwargs)


def test_watchdog_api_returns_model_watchdog():
    assert isinstance(watch(torch.nn.Identity()), ModelWatchdog)

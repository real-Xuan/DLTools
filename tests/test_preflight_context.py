import random
import sys

import pytest

from dlpreflight.preflight import PreflightContext, preserve_state

torch = pytest.importorskip("torch")

_UNSET = object()


def make_context(model=_UNSET, dataloader=_UNSET, loss_fn=_UNSET, **kwargs):
    return PreflightContext(
        model=torch.nn.Linear(2, 1) if model is _UNSET else model,
        dataloader=[(torch.ones(1, 2), torch.ones(1, 1))]
        if dataloader is _UNSET
        else dataloader,
        loss_fn=(lambda outputs, targets: outputs) if loss_fn is _UNSET else loss_fn,
        **kwargs,
    )


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"model": object()}, TypeError),
        ({"loss_fn": None}, TypeError),
        ({"dataloader": 42}, TypeError),
        ({"max_evidence": True}, TypeError),
        ({"max_evidence": 1.5}, TypeError),
        ({"max_evidence": -1}, ValueError),
    ],
)
def test_context_validates_inputs(kwargs, error):
    with pytest.raises(error):
        make_context(**kwargs)


def test_sample_batch_caches_first_batch_from_single_use_generator():
    batch = (torch.tensor([1]), torch.tensor([2]))
    context = make_context(dataloader=iter([batch]))

    first = context.sample_batch()
    second = context.sample_batch()

    assert first is second
    assert torch.equal(first[0], batch[0])
    assert torch.equal(first[1], batch[1])


@pytest.mark.parametrize("batch", [[], [(torch.tensor([1]),)], [42]])
def test_sample_batch_rejects_empty_or_invalid_batch(batch):
    with pytest.raises(ValueError):
        make_context(dataloader=batch).sample_batch()


def test_sample_batch_supports_custom_unpacker():
    context = make_context(
        dataloader=["sample"],
        batch_unpacker=lambda sample: (sample, "target"),
    )

    assert context.sample_batch() == ("sample", "target")


def test_resolve_device_uses_explicit_device_or_model_state():
    assert make_context(device="cpu").resolve_device() == torch.device("cpu")

    buffered_model = torch.nn.Module()
    buffered_model.register_buffer("state", torch.ones(1))
    assert make_context(model=buffered_model).resolve_device() == torch.device("cpu")
    assert make_context(model=torch.nn.Module()).resolve_device() == torch.device("cpu")


def test_move_to_device_preserves_nested_structures_on_cpu():
    context = make_context()
    marker = object()
    nested = {
        "items": [torch.ones(1), (torch.zeros(1), marker)],
        "label": "unchanged",
    }

    moved = context.move_to_device(nested)

    assert isinstance(moved, dict)
    assert isinstance(moved["items"], list)
    assert isinstance(moved["items"][1], tuple)
    assert moved["items"][1][1] is marker
    assert moved["label"] == "unchanged"
    assert all(tensor.device.type == "cpu" for tensor in (moved["items"][0], moved["items"][1][0]))


def test_preserve_state_restores_training_weights_gradients_and_rng():
    model = torch.nn.Sequential(torch.nn.Linear(2, 3), torch.nn.Linear(3, 1))
    model.train()
    model[0].eval()
    parameters = list(model.parameters())
    for parameter in parameters:
        parameter.grad = torch.full_like(parameter, 0.25)
    modes = [module.training for module in model.modules()]
    weights = [parameter.detach().clone() for parameter in parameters]
    gradients = [parameter.grad.clone() for parameter in parameters]
    python_rng = random.getstate()
    torch_rng = torch.get_rng_state().clone()
    numpy = sys.modules.get("numpy")
    numpy_rng = numpy.random.get_state() if numpy is not None else None

    with preserve_state(model):
        random.random()
        torch.rand(3)
        if numpy is not None:
            numpy.random.rand()
        model.train()
        inputs = torch.randn(4, 2)
        loss = model(inputs).sum()
        loss.backward()
        with torch.no_grad():
            for parameter in parameters:
                parameter.add_(parameter.grad)

    assert [module.training for module in model.modules()] == modes
    assert all(
        torch.equal(parameter, weight)
        for parameter, weight in zip(parameters, weights, strict=True)
    )
    assert all(
        torch.equal(parameter.grad, gradient)
        for parameter, gradient in zip(parameters, gradients, strict=True)
    )
    assert random.getstate() == python_rng
    assert torch.equal(torch.get_rng_state(), torch_rng)
    if numpy_rng is not None:
        restored_numpy_rng = numpy.random.get_state()
        assert restored_numpy_rng[0] == numpy_rng[0]
        assert (restored_numpy_rng[1] == numpy_rng[1]).all()
        assert restored_numpy_rng[2:] == numpy_rng[2:]


def test_preserve_state_restores_state_after_exception():
    model = torch.nn.Linear(2, 1)
    original = [parameter.detach().clone() for parameter in model.parameters()]
    original_modes = [module.training for module in model.modules()]
    model.weight.grad = torch.full_like(model.weight, 0.5)
    original_gradient = model.weight.grad.clone()
    python_rng = random.getstate()
    torch_rng = torch.get_rng_state().clone()
    numpy = sys.modules.get("numpy")
    numpy_rng = numpy.random.get_state() if numpy is not None else None

    with pytest.raises(RuntimeError, match="probe failed"):
        with preserve_state(model):
            random.random()
            torch.rand(3)
            if numpy is not None:
                numpy.random.rand()
            model.eval()
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.add_(1)
            raise RuntimeError("probe failed")

    assert [module.training for module in model.modules()] == original_modes
    assert all(
        torch.equal(parameter, saved)
        for parameter, saved in zip(model.parameters(), original, strict=True)
    )
    assert torch.equal(model.weight.grad, original_gradient)
    assert model.bias.grad is None
    assert random.getstate() == python_rng
    assert torch.equal(torch.get_rng_state(), torch_rng)
    if numpy_rng is not None:
        restored_numpy_rng = numpy.random.get_state()
        assert restored_numpy_rng[0] == numpy_rng[0]
        assert (restored_numpy_rng[1] == numpy_rng[1]).all()
        assert restored_numpy_rng[2:] == numpy_rng[2:]

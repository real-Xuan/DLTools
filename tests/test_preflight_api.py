import os
import subprocess
import sys
from pathlib import Path

import pytest

from dlpreflight import preflight
from dlpreflight.core import Severity
from dlpreflight.preflight import get_preflight_registry


def test_preflight_registry_lists_built_in_rules_sorted():
    assert [rule.code for rule in get_preflight_registry().list()] == [
        "MODEL001",
        "MODEL002",
        "MODEL003",
        "MODEL004",
        "MODEL005",
        "MODEL006",
        "MODEL007",
    ]


def test_top_level_import_does_not_import_torch():
    source = Path(__file__).parents[1] / "src"
    environment = {**os.environ, "PYTHONPATH": str(source)}
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import dlpreflight; "
            "assert callable(dlpreflight.preflight); assert 'torch' not in sys.modules",
        ],
        check=True,
        env=environment,
    )


def test_preflight_runs_all_rules_and_preserves_state():
    torch = pytest.importorskip("torch")
    model = torch.nn.Sequential(
        torch.nn.Linear(2, 4),
        torch.nn.ReLU(),
        torch.nn.Dropout(),
        torch.nn.Linear(4, 2),
    )
    model.eval()
    model[2].train()
    inputs = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 0.5]])
    targets = torch.tensor([0, 1, 0, 1])
    weights = [parameter.detach().clone() for parameter in model.parameters()]
    modes = [module.training for module in model.modules()]
    rng = torch.get_rng_state().clone()

    report = preflight(model, [(inputs, targets)] * 2, torch.nn.CrossEntropyLoss())

    assert report.scope == "preflight"
    assert report.target == "Sequential"
    assert [finding.code for finding in report.findings] == [
        "MODEL001",
        "MODEL002",
        "MODEL003",
        "MODEL004",
        "MODEL005",
        "MODEL006",
        "MODEL007",
    ]
    assert report.metadata["rules_run"] == [finding.code for finding in report.findings]
    assert [module.training for module in model.modules()] == modes
    assert all(
        torch.equal(parameter, weight)
        for parameter, weight in zip(model.parameters(), weights, strict=True)
    )
    assert torch.equal(torch.get_rng_state(), rng)


def test_preflight_include_and_exclude_filter_rules():
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(2, 2)
    batch = (torch.ones(2, 2), torch.tensor([0, 1]))
    loss_fn = torch.nn.CrossEntropyLoss()

    included = preflight(model, [batch], loss_fn, include={"MODEL002", "MODEL004"})
    excluded = preflight(model, [batch], loss_fn, exclude={"MODEL001", "MODEL003"})

    assert included.metadata["rules_run"] == ["MODEL002", "MODEL004"]
    assert excluded.metadata["rules_run"] == [
        "MODEL002",
        "MODEL004",
        "MODEL005",
        "MODEL006",
        "MODEL007",
    ]


def test_preflight_fail_fast_stops_after_first_error():
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(2, 2)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    batch = (torch.ones(2, 2), torch.tensor([0, 1]))

    report = preflight(model, [batch], torch.nn.CrossEntropyLoss(), fail_fast=True)

    assert report.findings[0].code == "MODEL001"
    assert report.findings[0].severity is Severity.ERROR
    assert report.metadata["rules_run"] == ["MODEL001"]

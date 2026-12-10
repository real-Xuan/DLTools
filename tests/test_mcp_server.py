from __future__ import annotations

import importlib
from types import SimpleNamespace
from typing import Any

import pytest

from dlpreflight.mcp_server import (
    build_mcp_server,
    tool_audit_dataset,
    tool_doctor,
    tool_find_lr,
    tool_list_rules,
    tool_run_preflight,
)


def test_tool_audit_dataset_returns_report_payload(tmp_path) -> None:
    payload = tool_audit_dataset(str(tmp_path))

    assert payload["scope"] == "audit"
    assert {finding["code"] for finding in payload["findings"]} == {
        "DATA001",
        "DATA002",
        "DATA003",
        "DATA004",
        "DATA005",
        "DATA006",
        "DATA007",
        "DATA008",
    }


def test_tool_list_rules_combines_sorted_scopes() -> None:
    rules = tool_list_rules()

    assert [rule["code"] for rule in rules] == sorted(rule["code"] for rule in rules)
    assert {rule["scope"] for rule in rules} == {"audit", "preflight", "doctor"}
    assert [rule["code"] for rule in tool_list_rules(scope="preflight")] == [
        "MODEL001",
        "MODEL002",
        "MODEL003",
        "MODEL004",
        "MODEL005",
        "MODEL006",
        "MODEL007",
    ]
    assert [rule["code"] for rule in tool_list_rules(scope="doctor")] == ["DOCTOR001"]


def test_tool_list_rules_includes_all_builtin_audit_rules() -> None:
    assert [rule["code"] for rule in tool_list_rules(scope="audit")] == [
        "DATA001",
        "DATA002",
        "DATA003",
        "DATA004",
        "DATA005",
        "DATA006",
        "DATA007",
        "DATA008",
    ]


def test_tool_list_rules_rejects_unknown_scope() -> None:
    with pytest.raises(ValueError, match="scope must be one of"):
        tool_list_rules(scope="unknown")


def test_build_mcp_server_reports_missing_dependency(monkeypatch) -> None:
    import dlpreflight.mcp_server as mcp_server

    def unavailable(module_name: str, install_hint: str) -> object:
        raise ImportError(f"Install with: {install_hint}")

    monkeypatch.setattr(mcp_server, "optional_import", unavailable)

    with pytest.raises(ImportError, match=r"dlpreflight\[mcp\]"):
        build_mcp_server()


def test_build_mcp_server_registers_tools(monkeypatch) -> None:
    import dlpreflight.mcp_server as mcp_server

    class FakeFastMCP:
        def __init__(self, name: str) -> None:
            self.name = name
            self.tools: list[Any] = []

        def tool(self):
            def register(function):
                self.tools.append(function)
                return function

            return register

    monkeypatch.setattr(
        mcp_server,
        "optional_import",
        lambda module_name, install_hint: SimpleNamespace(FastMCP=FakeFastMCP),
    )

    server = build_mcp_server()

    assert server.name == "dlpreflight"
    assert server.tools == [
        tool_audit_dataset,
        tool_run_preflight,
        tool_find_lr,
        tool_list_rules,
        tool_doctor,
    ]


def test_tool_run_preflight_loads_file_factory_and_runs_all_rules(tmp_path) -> None:
    pytest.importorskip("torch")
    script = tmp_path / "preflight_target.py"
    script.write_text(
        "import torch\n"
        "from torch.utils.data import DataLoader, TensorDataset\n"
        "def make_bundle():\n"
        "    model = torch.nn.Linear(2, 2)\n"
        "    data = torch.randn(4, 2)\n"
        "    labels = torch.tensor([0, 1, 0, 1])\n"
        "    return model, DataLoader(TensorDataset(data, labels), batch_size=2), "
        "torch.nn.CrossEntropyLoss()\n"
    )

    report = tool_run_preflight(f"{script}:make_bundle", device="cpu")

    assert report["scope"] == "preflight"
    assert {finding["code"] for finding in report["findings"]} == {
        "MODEL001",
        "MODEL002",
        "MODEL003",
        "MODEL004",
        "MODEL005",
        "MODEL006",
        "MODEL007",
    }


def test_tool_find_lr_returns_json_serializable_result(tmp_path) -> None:
    pytest.importorskip("torch")
    script = tmp_path / "lr_target.py"
    script.write_text(
        "import torch\n"
        "from torch.utils.data import DataLoader, TensorDataset\n"
        "def make_bundle():\n"
        "    model = torch.nn.Linear(2, 2)\n"
        "    data = torch.randn(4, 2)\n"
        "    labels = torch.tensor([0, 1, 0, 1])\n"
        "    return model, DataLoader(TensorDataset(data, labels), batch_size=2), "
        "torch.nn.CrossEntropyLoss()\n",
        encoding="utf-8",
    )

    result = tool_find_lr(f"{script}:make_bundle", num_steps=6, device="cpu")

    assert result["scope"] == "doctor"
    assert "suggested_lr" in result
    assert len(result["lrs"]) > 0
    assert len(result["losses"]) > 0
    assert result["finding"]["code"] == "DOCTOR001"


def test_tool_run_preflight_dict_bundle_options_and_precedence(tmp_path, monkeypatch) -> None:
    script = tmp_path / "dict_target.py"
    script.write_text(
        "def unpack(batch):\n"
        "    return batch\n"
        "def make_bundle():\n"
        "    return {'model': 'model', 'dataloader': 'loader', 'loss_fn': 'loss', "
        "'device': 'dict-device', 'max_evidence': 3, 'batch_unpacker': unpack}\n"
    )
    preflight_module = importlib.import_module("dlpreflight.preflight")
    calls = []
    payload = {"scope": "preflight", "findings": []}

    def fake_preflight(*args, **kwargs):
        calls.append((args, kwargs))
        return SimpleNamespace(to_dict=lambda: payload)

    monkeypatch.setattr(preflight_module, "preflight", fake_preflight)
    target = f"{script}:make_bundle"

    assert tool_run_preflight(
        target,
        device="cpu",
        include=["MODEL001"],
        exclude=["MODEL002"],
        fail_fast=True,
        max_evidence=5,
    ) == payload
    _, kwargs = calls.pop()
    assert {
        key: value
        for key, value in kwargs.items()
        if key != "batch_unpacker"
    } == {
        "include": {"MODEL001"},
        "exclude": {"MODEL002"},
        "fail_fast": True,
        "device": "cpu",
        "max_evidence": 5,
    }
    assert callable(kwargs["batch_unpacker"])

    tool_run_preflight(target)
    assert calls[0][1]["device"] == "dict-device"
    assert calls[0][1]["max_evidence"] == 3


def test_tool_run_preflight_imports_dotted_module(tmp_path, monkeypatch) -> None:
    module = tmp_path / "preflight_target_module.py"
    module.write_text(
        "def make_bundle():\n"
        "    return ('model', 'loader', 'loss')\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    preflight_module = importlib.import_module("dlpreflight.preflight")
    monkeypatch.setattr(
        preflight_module,
        "preflight",
        lambda *args, **kwargs: SimpleNamespace(to_dict=lambda: {"scope": "preflight"}),
    )

    assert tool_run_preflight("preflight_target_module:make_bundle") == {
        "scope": "preflight"
    }


@pytest.mark.parametrize("target", ["invalid", ":factory", "module:"])
def test_tool_run_preflight_rejects_invalid_target(target) -> None:
    with pytest.raises(ValueError):
        tool_run_preflight(target)


def test_tool_run_preflight_rejects_missing_file(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        tool_run_preflight(f"{tmp_path / 'missing.py'}:factory")


@pytest.mark.parametrize(
    ("source", "exception"),
    [
        ("value = 1\n", TypeError),
        ("def make_bundle():\n    return None\n", ValueError),
        ("def make_bundle():\n    return {'model': 1}\n", ValueError),
    ],
)
def test_tool_run_preflight_rejects_bad_factory_results(tmp_path, source, exception) -> None:
    script = tmp_path / "bad_target.py"
    script.write_text(source)

    with pytest.raises(exception):
        factory = "make_bundle" if "make_bundle" in source else "value"
        tool_run_preflight(f"{script}:{factory}")


def test_cli_rules_lists_preflight_rules() -> None:
    from typer.testing import CliRunner

    from dlpreflight.cli import build_app

    result = CliRunner().invoke(build_app(), ["rules", "--scope", "preflight"])

    assert result.exit_code == 0
    assert all(f"MODEL00{number}" in result.stdout for number in range(1, 6))


def test_cli_rules_lists_doctor_rules() -> None:
    from typer.testing import CliRunner

    from dlpreflight.cli import build_app

    result = CliRunner().invoke(build_app(), ["rules", "--scope", "doctor"])

    assert result.exit_code == 0
    assert "DOCTOR001" in result.stdout


def test_cli_mcp_missing_dependency_exits_cleanly(monkeypatch) -> None:
    from typer.testing import CliRunner

    import dlpreflight.mcp_server as mcp_server
    from dlpreflight.cli import build_app

    def unavailable(module_name: str, install_hint: str) -> object:
        raise ImportError(f"Optional dependency is required. Install with: {install_hint}")

    monkeypatch.setattr(mcp_server, "optional_import", unavailable)
    result = CliRunner().invoke(build_app(), ["mcp"])

    assert result.exit_code == 2
    assert "pip install dlpreflight[mcp]" in result.output
    assert "Traceback" not in result.output

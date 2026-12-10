from __future__ import annotations

import pytest

from dlpreflight.audit import audit_dataset, get_audit_registry
from dlpreflight.config import _parse_toml, load_config
from dlpreflight.core import RuleSpec
from dlpreflight.mcp_server import tool_list_rules
from dlpreflight.plugins import load_plugin_rules

_PLUGIN_SOURCE = """
from dlpreflight.core import Finding, RuleSpec, Severity

def check(context):
    return [Finding("CUSTOM001", Severity.INFO, "Custom check", "Plugin ran.")]

RULE = RuleSpec("CUSTOM001", "custom", "audit", "custom rule", check)
RULES = [RULE]

def factory():
    return RULES
"""


def _plugin(tmp_path):
    path = tmp_path / "custom_rules.py"
    path.write_text(_PLUGIN_SOURCE, encoding="utf-8")
    return path


def test_loads_single_list_and_factory_from_file(tmp_path) -> None:
    path = _plugin(tmp_path)

    for attribute in ("RULE", "RULES", "factory"):
        rules = load_plugin_rules([f"{path}:{attribute}"])
        assert [rule.code for rule in rules] == ["CUSTOM001"]


def test_plugin_paths_resolve_relative_to_config_directory(tmp_path) -> None:
    _plugin(tmp_path)
    (tmp_path / "dlpreflight.toml").write_text(
        'plugins = ["custom_rules.py:RULE"]\n', encoding="utf-8"
    )

    config = load_config(tmp_path)
    registry = get_audit_registry(config.plugins, plugin_base=config.source.parent)

    assert registry.get("CUSTOM001").scope == "audit"


def test_config_fallback_parser_accepts_plugins() -> None:
    assert _parse_toml('plugins = ["one.py:RULE", "package.rules:CUSTOM"]') == {
        "plugins": ["one.py:RULE", "package.rules:CUSTOM"]
    }


def test_audit_dataset_executes_explicit_plugin(tmp_path) -> None:
    path = _plugin(tmp_path)
    report = audit_dataset(tmp_path, plugins=[f"{path}:RULE"])

    custom = next(finding for finding in report.findings if finding.code == "CUSTOM001")
    assert custom.summary == "Plugin ran."


def test_invalid_and_duplicate_explicit_plugins_raise_clear_errors(tmp_path) -> None:
    invalid = tmp_path / "invalid.py"
    invalid.write_text("RULE = object()\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid.py:RULE"):
        load_plugin_rules([f"{invalid}:RULE"])

    duplicate = tmp_path / "duplicate.py"
    duplicate.write_text(
        "from dlpreflight.core import RuleSpec\n"
        "RULE = RuleSpec('DATA001', 'bad', 'audit', 'duplicate', lambda ctx: [])\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="DATA001"):
        get_audit_registry([f"{duplicate}:RULE"])


def test_entry_point_failures_and_builtin_duplicates_are_isolated(monkeypatch) -> None:
    valid = RuleSpec("EXT001", "external", "audit", "valid", lambda ctx: [])

    class EntryPoint:
        def __init__(self, name, value=None, error=False):
            self.name = name
            self.value = value
            self.error = error

        def load(self):
            if self.error:
                raise RuntimeError("broken extension")
            return self.value

    entries = [
        EntryPoint("valid", valid),
        EntryPoint("duplicate", RuleSpec("DATA001", "dupe", "audit", "", lambda ctx: [])),
        EntryPoint("broken", error=True),
    ]
    monkeypatch.setattr("dlpreflight.plugins.importlib.metadata.entry_points", lambda **_: entries)

    with pytest.warns(RuntimeWarning):
        registry = get_audit_registry()

    assert registry.get("DATA001").name != "dupe"
    assert registry.get("EXT001") == valid


def test_configured_plugin_is_visible_through_mcp_rule_listing(tmp_path, monkeypatch) -> None:
    _plugin(tmp_path)
    (tmp_path / "dlpreflight.toml").write_text(
        'plugins = ["custom_rules.py:RULE"]\n', encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)

    rules = tool_list_rules(scope="audit")

    assert any(rule["code"] == "CUSTOM001" for rule in rules)


def test_cli_rules_and_audit_load_project_configured_plugin(tmp_path, monkeypatch) -> None:
    from typer.testing import CliRunner

    from dlpreflight.cli import build_app

    _plugin(tmp_path)
    (tmp_path / "dlpreflight.toml").write_text(
        'plugins = ["custom_rules.py:RULE"]\n', encoding="utf-8"
    )
    dataset = tmp_path / "dataset"
    (dataset / "train" / "cat").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()

    rules = runner.invoke(build_app(), ["rules", "--scope", "audit"])
    audit = runner.invoke(build_app(), ["audit", str(dataset), "--format", "json"])

    assert rules.exit_code == 0
    assert "CUSTOM001" in rules.stdout
    assert audit.exit_code == 1
    assert "CUSTOM001" in audit.stdout

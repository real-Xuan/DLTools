from __future__ import annotations

from pathlib import Path

import pytest

from dlpreflight.config import DLPreflightConfig, _parse_toml, load_config


def test_standalone_config_takes_precedence_over_pyproject(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        "[tool.dlpreflight]\ninclude = ['DATA001']\n", encoding="utf-8"
    )
    standalone = tmp_path / "dlpreflight.toml"
    standalone.write_text("exclude = ['DATA004']\nfail_fast = true\n", encoding="utf-8")

    config = load_config(tmp_path)

    assert config == DLPreflightConfig(
        exclude=("DATA004",), fail_fast=True, source=standalone
    )


def test_standalone_config_accepts_dlpreflight_table(tmp_path: Path) -> None:
    config_path = tmp_path / "dlpreflight.toml"
    config_path.write_text(
        "[dlpreflight]\ninclude = ['DATA001']\nmax_evidence = 3\n", encoding="utf-8"
    )

    config = load_config(tmp_path)

    assert config.include == ("DATA001",)
    assert config.max_evidence == 3


def test_discovers_parent_pyproject_config(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        "[tool.dlpreflight]\ninclude = ['DATA002']\nmax_evidence = 7\n",
        encoding="utf-8",
    )
    nested = tmp_path / "a" / "b"
    nested.mkdir(parents=True)

    config = load_config(nested)

    assert config.include == ("DATA002",)
    assert config.max_evidence == 7
    assert config.source == tmp_path / "pyproject.toml"


def test_returns_defaults_without_config(tmp_path: Path) -> None:
    assert load_config(tmp_path) == DLPreflightConfig()


@pytest.mark.parametrize(
    "contents",
    [
        'include = [""]\n',
        'exclude = [1]\n',
        "fail_fast = 1\n",
        "max_evidence = true\n",
        "max_evidence = -1\n",
    ],
)
def test_rejects_invalid_values(tmp_path: Path, contents: str) -> None:
    (tmp_path / "dlpreflight.toml").write_text(contents, encoding="utf-8")

    with pytest.raises(ValueError):
        load_config(tmp_path)


def test_python310_parser_handles_comments_sections_and_multiline_lists() -> None:
    parsed = _parse_toml(
        """
        # project settings
        [tool.dlpreflight]
        include = [
          "DATA001", # first rule
          'DATA002'
        ]
        fail_fast = true
        max_evidence = 12
        threshold = 1.5
        """
    )

    assert parsed["tool"]["dlpreflight"] == {
        "include": ["DATA001", "DATA002"],
        "fail_fast": True,
        "max_evidence": 12,
        "threshold": 1.5,
    }


def test_python310_parser_rejects_malformed_toml() -> None:
    with pytest.raises(ValueError):
        _parse_toml("[tool.dlpreflight]\nfail_fast = maybe\n")


def test_python310_parser_skips_unrelated_multiline_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import dlpreflight.config as config_module

    monkeypatch.setattr(config_module, "tomllib", None)
    project = tmp_path / "pyproject.toml"
    project.write_text(
        '[project]\ndescription = """Unrelated text\nwith multiline content\n"""\n'
        'keywords = [\n  "ml",\n  "diagnostics",\n]\n'
        '[tool.dlpreflight]\ninclude = ["DATA001"]\n',
        encoding="utf-8",
    )

    config = load_config(tmp_path)

    assert config.include == ("DATA001",)

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dlpreflight.audit.context import AuditContext
from dlpreflight.audit.jsonl_rules import DATA008_RULE, check_jsonl_dataset
from dlpreflight.core import Severity


def _write_records(path: Path, *records: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(f"{json.dumps(record)}\n" for record in records),
        encoding="utf-8",
    )


def _finding(root: Path, *, max_chars: int = 32_000, **context_options: int):
    return check_jsonl_dataset(
        AuditContext(root, **context_options), max_chars=max_chars
    )[0]


def test_clean_chat_jsonl_passes_and_rule_is_exposed(tmp_path: Path) -> None:
    _write_records(
        tmp_path / "train.jsonl",
        {"messages": [{"role": "user", "content": "train prompt"},
                      {"role": "assistant", "content": "train answer"}]},
    )
    _write_records(
        tmp_path / "val.jsonl",
        {"messages": [{"role": "user", "content": "val prompt"},
                      {"role": "assistant", "content": "val answer"}]},
    )

    finding = _finding(tmp_path)

    assert finding.severity is Severity.PASS
    assert DATA008_RULE.fn is check_jsonl_dataset
    assert finding.evidence["records_scanned"] == 2
    assert finding.evidence["splits"] == ["train", "val"]


def test_clean_prompt_completion_pair_passes(tmp_path: Path) -> None:
    _write_records(
        tmp_path / "train" / "data.jsonl",
        {"prompt": "question", "completion": "answer"},
    )

    assert _finding(tmp_path).severity is Severity.PASS


def test_corrupt_json_line_is_an_error(tmp_path: Path) -> None:
    (tmp_path / "train.jsonl").write_text('{"prompt":\n', encoding="utf-8")

    finding = _finding(tmp_path)

    assert finding.severity is Severity.ERROR
    assert finding.evidence["invalid_json_count"] == 1


def test_overlong_corrupt_line_counts_both_issues(tmp_path: Path) -> None:
    (tmp_path / "train.jsonl").write_text("{" + "x" * 100, encoding="utf-8")

    finding = _finding(tmp_path, max_chars=10)

    assert finding.severity is Severity.ERROR
    assert finding.evidence["invalid_json_count"] == 1
    assert finding.evidence["overlong_count"] == 1


def test_empty_chat_response_is_an_error(tmp_path: Path) -> None:
    _write_records(
        tmp_path / "train.jsonl",
        {"messages": [{"role": "user", "content": "question"},
                      {"role": "assistant", "content": "  "}]},
    )

    finding = _finding(tmp_path)

    assert finding.severity is Severity.ERROR
    assert finding.evidence["empty_response_count"] == 1


def test_identical_prompt_across_splits_is_an_error(tmp_path: Path) -> None:
    record = {"prompt": "same   question", "completion": "answer"}
    _write_records(tmp_path / "train.jsonl", record)
    _write_records(tmp_path / "val_sft.jsonl", {"prompt": "same question", "completion": "other"})

    finding = _finding(tmp_path)

    assert finding.severity is Severity.ERROR
    assert finding.evidence["cross_split_leak_count"] >= 1


def test_nested_split_directories_detect_prompt_leakage(tmp_path: Path) -> None:
    record = {"prompt": "same question", "completion": "answer"}
    _write_records(tmp_path / "train" / "shard_0" / "part.jsonl", record)
    _write_records(tmp_path / "val" / "shard_0" / "part.jsonl", record)

    finding = _finding(tmp_path)

    assert finding.severity is Severity.ERROR
    assert finding.evidence["cross_split_leak_count"] >= 1


def test_whitespace_only_text_is_malformed(tmp_path: Path) -> None:
    _write_records(tmp_path / "train.jsonl", {"text": "   "})

    finding = _finding(tmp_path)

    assert finding.severity is Severity.ERROR
    assert finding.evidence["malformed_record_count"] == 1


@pytest.mark.parametrize("contents", ["", "  \n\t\n"])
def test_empty_jsonl_files_warn(tmp_path: Path, contents: str) -> None:
    (tmp_path / "train.jsonl").write_text(contents, encoding="utf-8")

    finding = _finding(tmp_path)

    assert finding.severity is Severity.WARN
    assert finding.evidence["records_scanned"] == 0
    assert "zero records" in finding.summary
    assert "at least one" in finding.fix_hint


def test_empty_prompts_do_not_trigger_cross_split_leakage(tmp_path: Path) -> None:
    record = {"messages": [{"role": "assistant", "content": "answer"}]}
    _write_records(tmp_path / "train.jsonl", record)
    _write_records(tmp_path / "val.jsonl", record)

    finding = _finding(tmp_path)

    assert finding.severity is Severity.PASS
    assert finding.evidence["cross_split_leak_count"] == 0


def test_overlong_record_warns_without_other_issues(tmp_path: Path) -> None:
    _write_records(tmp_path / "train.jsonl", {"text": "x" * 101})

    finding = _finding(tmp_path, max_chars=100)

    assert finding.severity is Severity.WARN
    assert finding.evidence["overlong_count"] == 1


def test_no_jsonl_files_returns_info(tmp_path: Path) -> None:
    finding = _finding(tmp_path)

    assert finding.severity is Severity.INFO
    assert finding.evidence["files_scanned"] == 0


@pytest.mark.parametrize("max_chars", [0, True, -5])
def test_invalid_max_chars_raises_value_error(tmp_path: Path, max_chars: int) -> None:
    with pytest.raises(ValueError):
        check_jsonl_dataset(AuditContext(tmp_path), max_chars=max_chars)


def test_hidden_jsonl_files_are_ignored_and_evidence_is_bounded(tmp_path: Path) -> None:
    _write_records(tmp_path / ".hidden" / "hidden.jsonl", {"text": "ignored"})
    _write_records(tmp_path / "train.jsonl", {"text": "first"}, {"text": "second"})

    finding = _finding(tmp_path, max_evidence=0)

    assert finding.severity is Severity.PASS
    assert finding.evidence["files_scanned"] == 1
    assert finding.evidence["splits"] == []
    assert finding.evidence["sample_issues"] == []
    assert finding.evidence["sample_issues_count"] == 0


def test_unsupported_record_is_malformed(tmp_path: Path) -> None:
    _write_records(tmp_path / "train.jsonl", {"metadata": "no training text"})

    finding = _finding(tmp_path)

    assert finding.severity is Severity.ERROR
    assert finding.evidence["malformed_record_count"] == 1

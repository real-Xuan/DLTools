from __future__ import annotations

from dlpreflight.audit.context import AuditContext
from dlpreflight.audit.layout_rules import DATA005_RULE, check_dataset_layout
from dlpreflight.core import Severity


def _findings(path, max_evidence=20):
    return check_dataset_layout(AuditContext(path, max_evidence=max_evidence))


def test_train_without_validation_or_test_warns(tmp_path) -> None:
    (tmp_path / "train").mkdir()

    findings = _findings(tmp_path)

    assert any(finding.severity is Severity.WARN for finding in findings)
    assert "holdout" in next(f.title for f in findings if f.severity is Severity.WARN).lower()


def test_unseen_evaluation_class_is_an_error(tmp_path) -> None:
    (tmp_path / "train" / "cat").mkdir(parents=True)
    (tmp_path / "val" / "dog").mkdir(parents=True)

    findings = _findings(tmp_path)

    assert any(
        finding.severity is Severity.ERROR and finding.evidence.get("classes") == ["dog"]
        for finding in findings
    )


def test_training_class_missing_from_evaluation_warns(tmp_path) -> None:
    (tmp_path / "train" / "cat").mkdir(parents=True)
    (tmp_path / "train" / "dog").mkdir()
    (tmp_path / "val" / "cat").mkdir(parents=True)

    findings = _findings(tmp_path)

    assert any(
        finding.severity is Severity.WARN and finding.evidence.get("classes") == ["dog"]
        for finding in findings
    )


def test_stray_files_alongside_class_folders_warn_with_bounded_examples(tmp_path) -> None:
    (tmp_path / "train" / "cat").mkdir(parents=True)
    (tmp_path / "train" / "cat" / "cat.png").touch()
    for index in range(4):
        (tmp_path / "train" / f"stray-{index}.png").touch()

    finding = next(
        finding
        for finding in _findings(tmp_path, max_evidence=2)
        if finding.title == "Unlabeled files alongside class folders"
    )

    assert finding.severity is Severity.WARN
    assert finding.evidence["file_count"] == 4
    assert len(finding.evidence["sample_files"]) == 2


def test_consistent_splits_and_flat_layout_pass(tmp_path) -> None:
    (tmp_path / "train" / "cat").mkdir(parents=True)
    (tmp_path / "val" / "cat").mkdir(parents=True)
    assert [finding.severity for finding in _findings(tmp_path)] == [Severity.PASS]

    flat = tmp_path / "flat"
    flat.mkdir()
    (flat / "records.csv").touch()
    assert [finding.severity for finding in _findings(flat)] == [Severity.PASS]


def test_rule_spec_uses_data005_contract() -> None:
    assert DATA005_RULE.code == "DATA005"
    assert DATA005_RULE.fn is check_dataset_layout

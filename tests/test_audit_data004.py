from __future__ import annotations

from pathlib import Path

import pytest

from dlpreflight.audit.context import AuditContext
from dlpreflight.audit.label_rules import DATA004_RULE, check_label_balance
from dlpreflight.core import Severity


def _add_samples(root: Path, label: str, count: int, *, split: str = "") -> None:
    directory = root / split / label if split else root / label
    directory.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        (directory / f"{index}.jpg").touch()


def test_balanced_classes_pass(tmp_path: Path) -> None:
    _add_samples(tmp_path, "cat", 10)
    _add_samples(tmp_path, "dog", 10)

    finding = check_label_balance(AuditContext(tmp_path))[0]

    assert finding.severity is Severity.PASS
    assert finding.evidence["imbalance_ratio"] == 1.0
    assert finding.evidence["class_counts"]["global"] == {"cat": 10, "dog": 10}
    assert DATA004_RULE.fn is check_label_balance


def test_moderate_imbalance_warns(tmp_path: Path) -> None:
    _add_samples(tmp_path, "common", 12)
    _add_samples(tmp_path, "rare", 1)

    finding = check_label_balance(AuditContext(tmp_path))[0]

    assert finding.severity is Severity.WARN
    assert finding.evidence["imbalance_ratio"] == 12.0
    assert finding.evidence["singleton_classes"] == ["rare"]


def test_extreme_imbalance_errors(tmp_path: Path) -> None:
    _add_samples(tmp_path, "common", 60)
    _add_samples(tmp_path, "rare", 1)

    finding = check_label_balance(AuditContext(tmp_path))[0]

    assert finding.severity is Severity.ERROR
    assert finding.evidence["imbalance_ratio"] == 60.0


def test_empty_class_directory_warns(tmp_path: Path) -> None:
    _add_samples(tmp_path, "populated", 2)
    (tmp_path / "empty").mkdir()

    finding = check_label_balance(AuditContext(tmp_path))[0]

    assert finding.severity is Severity.WARN
    assert "empty" in finding.evidence["empty_classes"]
    assert finding.evidence["class_counts"]["global"]["empty"] == 0


def test_unlabeled_layout_returns_info(tmp_path: Path) -> None:
    (tmp_path / "image.jpg").touch()

    finding = check_label_balance(AuditContext(tmp_path))[0]

    assert finding.severity is Severity.INFO
    assert "unlabeled" in finding.summary


@pytest.mark.parametrize(
    ("warn_ratio", "error_ratio"),
    [(0.99, 50.0), (10.0, 9.0), (float("nan"), 50.0), (10.0, float("inf"))],
)
def test_invalid_thresholds_are_rejected(
    tmp_path: Path, warn_ratio: float, error_ratio: float
) -> None:
    with pytest.raises(ValueError):
        check_label_balance(
            AuditContext(tmp_path), warn_ratio=warn_ratio, error_ratio=error_ratio
        )


def test_counts_are_reported_per_split_and_globally(tmp_path: Path) -> None:
    _add_samples(tmp_path, "cat", 2, split="train")
    _add_samples(tmp_path, "cat", 3, split="val")

    finding = check_label_balance(AuditContext(tmp_path))[0]

    assert finding.evidence["class_counts"]["train"] == {"cat": 2}
    assert finding.evidence["class_counts"]["val"] == {"cat": 3}
    assert finding.evidence["class_counts"]["global"] == {"cat": 5}


def test_thresholds_use_unrounded_imbalance_ratio(tmp_path: Path) -> None:
    _add_samples(tmp_path, "common", 101)
    _add_samples(tmp_path, "rare", 100)

    finding = check_label_balance(
        AuditContext(tmp_path), warn_ratio=1.005, error_ratio=1.01005
    )[0]

    assert finding.evidence["imbalance_ratio"] == 1.01
    assert finding.severity is Severity.WARN

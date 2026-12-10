from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from dlpreflight.audit import AuditContext
from dlpreflight.audit.drift_rules import DATA007_RULE, check_feature_drift
from dlpreflight.core import Severity


def _csv(path: Path, values: list[float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "feature\n" + "".join(f"{value}\n" for value in values),
        encoding="utf-8",
    )


def _finding(
    root: Path, *, max_evidence: int = 20, **options: float | int
):
    return check_feature_drift(AuditContext(root, max_evidence=max_evidence), **options)[0]


def test_similar_train_and_validation_distributions_pass(tmp_path: Path) -> None:
    values = [float(index) for index in range(100)]
    _csv(tmp_path / "train.csv", values)
    _csv(tmp_path / "val.csv", values)

    finding = _finding(tmp_path)

    assert finding.severity is Severity.PASS
    assert finding.evidence["columns_compared"] == 1
    assert DATA007_RULE.fn is check_feature_drift


def test_large_distribution_shift_is_error_and_evidence_is_bounded(tmp_path: Path) -> None:
    _csv(tmp_path / "train.csv", [float(index) for index in range(100)])
    _csv(tmp_path / "val.csv", [float(index + 60) for index in range(100)])

    finding = _finding(tmp_path, max_evidence=0)

    assert finding.severity is Severity.ERROR
    assert finding.evidence["max_drift_score"] >= 1.5
    assert finding.evidence["drifted_features"] == []
    assert finding.evidence["drifted_feature_count"] == 1


def test_moderate_distribution_shift_warns(tmp_path: Path) -> None:
    _csv(tmp_path / "train.csv", [float(index) for index in range(100)])
    _csv(tmp_path / "val.csv", [float(index + 20) for index in range(100)])

    finding = _finding(tmp_path)

    assert finding.severity is Severity.WARN
    assert 0.5 <= finding.evidence["max_drift_score"] < 1.5


def test_zero_variance_shift_has_finite_drift_score(tmp_path: Path) -> None:
    _csv(tmp_path / "train.csv", [0.0] * 12)
    _csv(tmp_path / "val.csv", [5.0] * 12)

    finding = _finding(tmp_path)

    assert finding.severity is Severity.ERROR
    assert finding.evidence["max_drift_score"] == 999999.0
    assert np.isfinite(finding.evidence["max_drift_score"])


def test_extreme_finite_values_keep_evidence_json_safe(tmp_path: Path) -> None:
    _csv(tmp_path / "train.csv", [1e308] * 12)
    _csv(tmp_path / "val.csv", [-1e308] * 12)

    finding = _finding(tmp_path)

    assert finding.severity is Severity.ERROR
    json.dumps(finding.evidence, allow_nan=False)


@pytest.mark.parametrize(
    "files",
    [
        {"train.csv": "feature\n1\n2\n"},
        {"train.csv": "feature\n1\n2\n3\n", "val.csv": "feature\n4\n5\n6\n"},
    ],
)
def test_missing_or_insufficient_splits_are_info(
    tmp_path: Path, files: dict[str, str]
) -> None:
    for name, contents in files.items():
        (tmp_path / name).write_text(contents, encoding="utf-8")

    assert _finding(tmp_path).severity is Severity.INFO


def test_numpy_and_npz_splits_detect_drift(tmp_path: Path) -> None:
    train = tmp_path / "train"
    val = tmp_path / "val"
    train.mkdir()
    val.mkdir()
    np.save(train / "features.npy", np.zeros((12, 1)))
    np.save(val / "features.npy", np.full((12, 1), 5.0))

    assert _finding(tmp_path).severity is Severity.ERROR
    (train / "features.npy").unlink()
    (val / "features.npy").unlink()
    np.savez(train / "features.npz", features=np.zeros((12, 1)))
    np.savez(val / "features.npz", features=np.full((12, 1), 5.0))

    assert _finding(tmp_path).severity is Severity.ERROR


@pytest.mark.parametrize(
    "options",
    [
        {"warn_zscore": 0.0},
        {"warn_zscore": 2.0, "error_zscore": 1.0},
        {"error_zscore": float("inf")},
        {"warn_zscore": True},
        {"min_samples_per_split": 1},
        {"min_samples_per_split": True},
    ],
)
def test_invalid_drift_options_raise_value_error(
    tmp_path: Path, options: dict[str, float | int]
) -> None:
    with pytest.raises(ValueError):
        _finding(tmp_path, **options)

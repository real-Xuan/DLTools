from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from dlpreflight.audit.context import AuditContext
from dlpreflight.audit.tabular_rules import DATA006_RULE, check_tabular_quality
from dlpreflight.core import Severity


def _finding(root: Path, **options: float):
    return check_tabular_quality(AuditContext(root), **options)[0]


def test_matching_csv_schemas_pass(tmp_path: Path) -> None:
    (tmp_path / "train.csv").write_text("a,b\n1,2\n3,4\n", encoding="utf-8")
    (tmp_path / "val.csv").write_text("a,b\n5,6\n7,8\n", encoding="utf-8")

    finding = _finding(tmp_path)

    assert finding.severity is Severity.PASS
    assert finding.evidence["schema_mismatch"] is False
    assert DATA006_RULE.fn is check_tabular_quality


@pytest.mark.parametrize("value", ["NaN", "Inf", "-inf"])
def test_csv_non_finite_values_are_errors(tmp_path: Path, value: str) -> None:
    (tmp_path / "values.csv").write_text(f"value\n{value}\n", encoding="utf-8")

    finding = _finding(tmp_path)

    assert finding.severity is Severity.ERROR
    assert finding.evidence["non_finite_count"] == 1


def test_single_row_csv_columns_are_not_constant(tmp_path: Path) -> None:
    (tmp_path / "values.csv").write_text("a,b\n1,2\n", encoding="utf-8")

    finding = _finding(tmp_path)

    assert finding.severity is Severity.PASS
    assert finding.evidence["constant_column_count"] == 0


def test_all_nan_csv_column_is_not_constant(tmp_path: Path) -> None:
    (tmp_path / "values.csv").write_text("value\nNaN\nNaN\n", encoding="utf-8")

    finding = _finding(tmp_path)

    assert finding.severity is Severity.ERROR
    assert finding.evidence["non_finite_count"] >= 1
    assert finding.evidence["constant_column_count"] == 0


def test_constant_and_missing_csv_columns_warn(tmp_path: Path) -> None:
    (tmp_path / "values.csv").write_text(
        "constant,missing\n1,\n1,na\n1,ok\n1,null\n1,yes\n",
        encoding="utf-8",
    )

    finding = _finding(tmp_path)

    assert finding.severity is Severity.WARN
    assert finding.evidence["constant_column_count"] == 1
    assert finding.evidence["high_missing_column_count"] == 1


def test_different_cross_split_csv_headers_are_errors(tmp_path: Path) -> None:
    (tmp_path / "train.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (tmp_path / "val.csv").write_text("a,c\n1,2\n", encoding="utf-8")

    finding = _finding(tmp_path)

    assert finding.severity is Severity.ERROR
    assert finding.evidence["schema_mismatch"] is True


def test_filename_split_prefixes_detect_schema_drift(tmp_path: Path) -> None:
    (tmp_path / "train_features.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (tmp_path / "val_features.csv").write_text("a,c\n1,2\n", encoding="utf-8")

    finding = _finding(tmp_path)

    assert finding.severity is Severity.ERROR
    assert finding.evidence["schema_mismatch"] is True


def test_numpy_non_finite_and_clean_npz(tmp_path: Path) -> None:
    np.save(tmp_path / "bad.npy", np.array([[1.0], [np.nan]]))
    np.savez(tmp_path / "clean.npz", features=np.array([[1, 2], [3, 4]]))

    finding = _finding(tmp_path)

    assert finding.severity is Severity.ERROR
    assert finding.evidence["non_finite_count"] == 1
    (tmp_path / "bad.npy").unlink()
    assert _finding(tmp_path).severity is Severity.PASS


@pytest.mark.parametrize("with_hidden", [False, True])
def test_no_visible_tabular_files_returns_info(
    tmp_path: Path, with_hidden: bool
) -> None:
    if with_hidden:
        hidden = tmp_path / ".hidden"
        hidden.mkdir()
        (hidden / "hidden.csv").write_text("a\n1\n", encoding="utf-8")
        (tmp_path / "image.png").touch()

    finding = _finding(tmp_path)

    assert finding.severity is Severity.INFO
    assert finding.title == "No tabular files found"
    assert finding.evidence == {"files_scanned": 0}


@pytest.mark.parametrize("threshold", [0.0, 1.5, float("nan")])
def test_invalid_missing_threshold_is_rejected(
    tmp_path: Path, threshold: float
) -> None:
    with pytest.raises(ValueError):
        check_tabular_quality(AuditContext(tmp_path), warn_missing_ratio=threshold)


def test_evidence_lists_respect_context_limit(tmp_path: Path) -> None:
    (tmp_path / "values.csv").write_text(
        "a,b,c\n1,,1\n1,,2\n1,,3\n", encoding="utf-8"
    )

    finding = check_tabular_quality(AuditContext(tmp_path, max_evidence=1))[0]

    assert finding.evidence["constant_column_count"] == 1
    assert len(finding.evidence["constant_columns"]) == 1
    assert finding.evidence["high_missing_column_count"] == 1
    assert len(finding.evidence["high_missing_columns"]) == 1
    assert len(finding.evidence["sample_issues"]) <= 1

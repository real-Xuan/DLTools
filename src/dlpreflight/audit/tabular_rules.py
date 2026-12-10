from __future__ import annotations

import math
from collections.abc import Iterator

import numpy as np

from dlpreflight.core import Finding, RuleSpec, Severity

from .context import AuditContext
from .tabular_io import (
    CsvMetric,
    iter_tabular_files,
    load_pyarrow_parquet,
    scan_csv_stats,
    scan_parquet_stats,
    split_for_tabular,
)

_EXTENSIONS = {".csv", ".npy", ".npz", ".parquet"}


def _scan_array(name: str, array: np.ndarray) -> tuple[int, Iterator[str]]:
    if not np.issubdtype(array.dtype, np.number):
        return 0, iter(())
    non_finite = int(np.count_nonzero(~np.isfinite(array)))
    if array.ndim != 2 or array.shape[0] < 2:
        return non_finite, iter(())

    def constant_columns() -> Iterator[str]:
        for index in range(array.shape[1]):
            finite = array[:, index][np.isfinite(array[:, index])]
            if finite.size and finite.min() == finite.max():
                yield f"{name}[{index}]"

    return non_finite, constant_columns()


def check_tabular_quality(ctx: AuditContext, *, warn_missing_ratio: float = 0.3) -> list[Finding]:
    if (
        isinstance(warn_missing_ratio, bool)
        or not isinstance(warn_missing_ratio, (int, float))
        or not 0.0 < warn_missing_ratio <= 1.0
        or not math.isfinite(warn_missing_ratio)
    ):
        raise ValueError("warn_missing_ratio must be finite and in (0.0, 1.0]")

    files = iter_tabular_files(ctx.root, _EXTENSIONS)
    parquet_files = [path for path in files if path.suffix.lower() == ".parquet"]
    pq_module = load_pyarrow_parquet() if parquet_files else None
    parquet_skipped_count = len(parquet_files) if parquet_files and pq_module is None else 0
    files_scanned = non_finite_count = unreadable_count = 0
    constant_count = high_missing_count = sample_issue_count = 0
    constants: list[dict[str, str]] = []
    high_missing: list[dict[str, object]] = []
    sample_issues: list[dict[str, object]] = []
    headers: list[tuple[str, tuple[str, ...]]] = []

    def add_sample(issue: dict[str, object]) -> None:
        nonlocal sample_issue_count
        sample_issue_count += 1
        if len(sample_issues) < ctx.max_evidence:
            sample_issues.append(issue)

    def record_metrics(
        relative: str, split: str, columns: tuple[str, ...], metrics: list[CsvMetric]
    ) -> None:
        nonlocal non_finite_count, constant_count, high_missing_count
        headers.append((split, columns))
        for column, count, missing, non_finite, distinct in metrics:
            non_finite_count += non_finite
            if non_finite:
                add_sample({"file": relative, "column": column, "issue": "non_finite"})
            if distinct is not None and len(distinct) == 1 and count - missing >= 2:
                constant_count += 1
                if len(constants) < ctx.max_evidence:
                    constants.append({"file": relative, "column": column})
            ratio = missing / count if count else 0.0
            if count and ratio >= warn_missing_ratio:
                high_missing_count += 1
                if len(high_missing) < ctx.max_evidence:
                    high_missing.append(
                        {"file": relative, "column": column, "missing_ratio": ratio}
                    )

    for path in files:
        if path.suffix.lower() == ".parquet" and pq_module is None:
            continue
        files_scanned += 1
        relative = path.relative_to(ctx.root).as_posix()
        try:
            if path.suffix.lower() == ".csv":
                columns, metrics = scan_csv_stats(path)
                record_metrics(relative, split_for_tabular(path, ctx.root), columns, metrics)
            elif path.suffix.lower() == ".parquet":
                columns, metrics = scan_parquet_stats(path, pq_module)
                record_metrics(relative, split_for_tabular(path, ctx.root), columns, metrics)
            else:
                loaded = np.load(path, allow_pickle=False)
                if isinstance(loaded, np.lib.npyio.NpzFile):
                    with loaded as archive:
                        for name in archive.files:
                            count, found_constants = _scan_array(name, archive[name])
                            non_finite_count += count
                            if count:
                                add_sample(
                                    {"file": relative, "array": name, "issue": "non_finite"}
                                )
                            for column in found_constants:
                                constant_count += 1
                                if len(constants) < ctx.max_evidence:
                                    constants.append({"file": relative, "column": column})
                else:
                    count, found_constants = _scan_array(path.stem, loaded)
                    non_finite_count += count
                    if count:
                        add_sample(
                            {"file": relative, "array": path.stem, "issue": "non_finite"}
                        )
                    for column in found_constants:
                        constant_count += 1
                        if len(constants) < ctx.max_evidence:
                            constants.append({"file": relative, "column": column})
        except Exception:
            unreadable_count += 1
            add_sample({"file": relative, "issue": "unreadable"})

    if files_scanned == 0:
        if parquet_skipped_count:
            return [Finding(
                "DATA006", Severity.INFO, "Parquet inspection skipped",
                "pyarrow is required to inspect Parquet files.",
                {"files_scanned": 0, "parquet_available": False,
                 "parquet_skipped_count": parquet_skipped_count},
                "Install with: pip install dlpreflight[parquet]",
            )]
        return [Finding(
            "DATA006", Severity.INFO, "No tabular files found",
            "No CSV, NumPy, or Parquet files were found to inspect.",
            {"files_scanned": 0},
            "Add tabular data files if this dataset should contain them.",
        )]
    schema_mismatch = any(
        split != other_split and columns != other_columns
        for index, (split, columns) in enumerate(headers)
        for other_split, other_columns in headers[index + 1:]
    )
    if schema_mismatch:
        add_sample({"issue": "schema_mismatch"})
    evidence: dict[str, object] = {
        "files_scanned": files_scanned,
        "non_finite_count": non_finite_count,
        "schema_mismatch": schema_mismatch,
        "unreadable_count": unreadable_count,
        "constant_columns": constants,
        "constant_column_count": constant_count,
        "high_missing_columns": high_missing,
        "high_missing_column_count": high_missing_count,
        "sample_issues": sample_issues,
        "sample_issue_count": sample_issue_count,
    }
    if parquet_files:
        evidence.update({
            "parquet_available": pq_module is not None,
            "parquet_skipped_count": parquet_skipped_count,
        })
    severity = (
        Severity.ERROR if non_finite_count or unreadable_count or schema_mismatch
        else Severity.WARN if constant_count or high_missing_count else Severity.PASS
    )
    summary = (
        f"Scanned {files_scanned} file(s): {non_finite_count} non-finite "
        f"value(s), {constant_count} constant column(s), and "
        f"{high_missing_count} high-missing column(s)."
    )
    fix_hint = (
        "Correct non-finite values and unreadable files, align tabular schemas "
        "across splits, and review constant or incomplete columns."
        if severity is not Severity.PASS else ""
    )
    return [Finding("DATA006", severity, "Tabular numeric quality", summary, evidence, fix_hint)]


DATA006_RULE = RuleSpec(
    code="DATA006",
    name="tabular-quality",
    scope="audit",
    description=(
        "Detect NaN/Inf values, constant columns, high missingness, and tabular schema drift."
    ),
    fn=check_tabular_quality,
)

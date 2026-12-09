from __future__ import annotations

import csv
import math
import os
from pathlib import Path

import numpy as np

from dlpreflight.core import Finding, RuleSpec, Severity

from .context import AuditContext

_SPLITS = {"train": "train", "val": "val", "valid": "val", "test": "test"}
_MISSING = {"", "na", "null", "none"}
_CsvMetric = tuple[str, int, int, int, set[str] | None]


def _split_for(path: Path, root: Path) -> str:
    relative = path.relative_to(root)
    split = relative.parts[0].lower() if len(relative.parts) > 1 else ""
    if split in _SPLITS:
        return _SPLITS[split]
    prefix = path.stem.lower().replace("-", "_").replace(".", "_").split("_", 1)[0]
    return _SPLITS.get(prefix, "default")


def _scan_csv(path: Path) -> tuple[tuple[str, ...], list[_CsvMetric]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        columns = tuple(reader.fieldnames or ())
        stats: dict[str, list[object]] = {column: [0, 0, 0, set()] for column in columns}
        for row in reader:
            for column, values in stats.items():
                count, missing, non_finite, distinct = values
                value = row.get(column)
                text = "" if value is None else value.strip()
                values[0] = count + 1
                if text.lower() in _MISSING:
                    values[1] = missing + 1
                    continue
                try:
                    finite = math.isfinite(float(text))
                except ValueError:
                    finite = True
                if not finite:
                    values[2] = non_finite + 1
                    continue
                if distinct is not None:
                    distinct.add(text)
                    if len(distinct) > 2:
                        values[3] = None

    return columns, [
        (column, int(count), int(missing), int(non_finite), distinct)
        for column, (count, missing, non_finite, distinct) in stats.items()]


def _scan_array(name: str, array: np.ndarray) -> tuple[int, list[str]]:
    if not np.issubdtype(array.dtype, np.number):
        return 0, []
    non_finite = int(np.count_nonzero(~np.isfinite(array)))
    constants = []
    if array.ndim == 2 and array.shape[0] >= 2:
        constants = [
            f"{name}[{index}]" for index in range(array.shape[1])
            if np.any(np.isfinite(array[:, index]))
            and np.nanmin(array[:, index]) == np.nanmax(array[:, index])
        ]
    return non_finite, constants


def check_tabular_quality(ctx: AuditContext, *, warn_missing_ratio: float = 0.3) -> list[Finding]:
    if (
        isinstance(warn_missing_ratio, bool)
        or not isinstance(warn_missing_ratio, (int, float))
        or not 0.0 < warn_missing_ratio <= 1.0
        or not math.isfinite(warn_missing_ratio)
    ):
        raise ValueError("warn_missing_ratio must be finite and in (0.0, 1.0]")

    files: list[Path] = []
    for directory, subdirs, names in os.walk(ctx.root):
        subdirs[:] = [name for name in subdirs if not name.startswith(".")]
        files.extend(
            Path(directory) / name for name in names
            if not name.startswith(".") and Path(name).suffix.lower() in {".csv", ".npy", ".npz"}
        )
    files.sort()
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

    def record_array(name: str, array: np.ndarray, relative: str) -> None:
        nonlocal non_finite_count, constant_count
        count, found_constants = _scan_array(name, array)
        non_finite_count += count
        if count:
            add_sample({"file": relative, "array": name, "issue": "non_finite"})
        for column in found_constants:
            constant_count += 1
            if len(constants) < ctx.max_evidence:
                constants.append({"file": relative, "column": column})

    for path in files:
        files_scanned += 1
        relative = path.relative_to(ctx.root).as_posix()
        if path.suffix.lower() == ".csv":
            try:
                split, (columns, metrics) = _split_for(path, ctx.root), _scan_csv(path)
            except (OSError, UnicodeError, csv.Error, ValueError):
                unreadable_count += 1
                add_sample({"file": relative, "issue": "unreadable"})
                continue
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
        else:
            try:
                loaded = np.load(path, allow_pickle=False)
                if isinstance(loaded, np.lib.npyio.NpzFile):
                    with loaded as archive:
                        for name in archive.files:
                            record_array(name, archive[name], relative)
                else:
                    record_array(path.stem, loaded, relative)
            except (OSError, ValueError):
                unreadable_count += 1
                add_sample({"file": relative, "issue": "unreadable"})

    if not files_scanned:
        return [Finding("DATA006", Severity.INFO, "No tabular files found",
                        "No CSV or NumPy files were found to inspect.",
                        {"files_scanned": 0},
                        "Add tabular data files if this dataset should contain them.")]
    schema_mismatch = any(
        split != other_split and columns != other_columns
        for index, (split, columns) in enumerate(headers)
        for other_split, other_columns in headers[index + 1 :]
    )
    if schema_mismatch:
        add_sample({"issue": "schema_mismatch"})
    evidence = {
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
        "Correct non-finite values and unreadable files, align CSV schemas "
        "across splits, and review constant or incomplete columns."
        if severity is not Severity.PASS else ""
    )
    return [Finding("DATA006", severity, "Tabular numeric quality", summary, evidence, fix_hint)]


DATA006_RULE = RuleSpec(
    code="DATA006",
    name="tabular-quality",
    scope="audit",
    description="Detect NaN/Inf values, constant columns, high missingness, and CSV schema drift.",
    fn=check_tabular_quality,
)

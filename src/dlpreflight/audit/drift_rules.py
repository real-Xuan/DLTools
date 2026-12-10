from __future__ import annotations

import csv
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

from dlpreflight.core import Finding, RuleSpec, Severity

from .context import AuditContext
from .tabular_io import iter_tabular_files, load_pyarrow_parquet, split_for_tabular

_EXTENSIONS = {".csv", ".npy", ".npz", ".parquet"}
_Moments = dict[str, list[float]]


def _update(moments: _Moments, column: str, value: float) -> None:
    count, mean, m2 = moments.get(column, [0.0, 0.0, 0.0])
    count += 1
    delta = value - mean
    mean = mean * ((count - 1) / count) + value / count
    m2 = min(sys.float_info.max, m2 + delta * (value - mean))
    moments[column] = [count, mean, m2]


def _merge_array(moments: _Moments, name: str, array: np.ndarray) -> None:
    if array.ndim != 2 or not np.issubdtype(array.dtype, np.number):
        return
    for index in range(array.shape[1]):
        values = np.asarray(array[:, index], dtype=np.float64)
        values = values[np.isfinite(values)]
        if values.size:
            scale = float(np.max(np.abs(values)))
            scaled = values / scale if scale else values
            scaled_mean = float(np.mean(scaled))
            mean = scaled_mean * scale
            count, old_mean, old_m2 = moments.get(f"{name}[{index}]", [0.0, 0.0, 0.0])
            total = count + values.size
            delta = mean - old_mean
            m2 = (
                min(sys.float_info.max, float(np.sum((scaled - scaled_mean) ** 2)) * scale**2)
                if scale else 0.0
            )
            merged_mean = old_mean * (count / total) + mean * (values.size / total)
            moments[f"{name}[{index}]"] = [
                total, merged_mean,
                min(sys.float_info.max, old_m2 + m2 + delta * delta * count * values.size / total),
            ]


def _scan_csv(path: Path, moments: _Moments) -> None:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            for column, raw in row.items():
                if raw is None or raw.strip().lower() in {"", "na", "null", "none"}:
                    continue
                try:
                    value = float(raw)
                except ValueError:
                    continue
                if math.isfinite(value):
                    _update(moments, column, value)


def _scan_parquet(path: Path, pq_module: Any, moments: _Moments) -> None:
    parquet = pq_module.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=8192):
        for column, values in zip(parquet.schema_arrow.names, batch.columns, strict=True):
            for value in values.to_pylist():
                if value is None:
                    continue
                try:
                    number = float(value)
                except (TypeError, ValueError, OverflowError):
                    continue
                if math.isfinite(number):
                    _update(moments, column, number)


def check_feature_drift(
    ctx: AuditContext,
    *,
    warn_zscore: float = 0.5,
    error_zscore: float = 1.5,
    min_samples_per_split: int = 10,
) -> list[Finding]:
    thresholds = (warn_zscore, error_zscore)
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
           for v in thresholds) or not 0.0 < warn_zscore <= error_zscore:
        raise ValueError("drift thresholds must be finite and satisfy 0 < warn <= error")
    if type(min_samples_per_split) is not int or min_samples_per_split < 2:
        raise ValueError("min_samples_per_split must be an integer of at least 2")
    files = iter_tabular_files(ctx.root, _EXTENSIONS)
    grouped: dict[str, list[Path]] = {}
    for path in files:
        grouped.setdefault(split_for_tabular(path, ctx.root), []).append(path)
    splits = sorted(grouped)
    base = {"files_scanned": 0, "splits": splits, "columns_compared": 0,
            "drifted_feature_count": 0, "max_drift_score": 0.0, "drifted_features": []}
    def skipped(summary: str) -> list[Finding]:
        return [Finding("DATA007", Severity.INFO, "Feature drift check skipped", summary, base,
                        "Provide train and validation or test tabular splits with numeric data.")]

    if not files:
        return skipped("No tabular files were found.")
    if "train" not in grouped:
        return skipped("A train split is required for feature drift comparison.")
    if not {"val", "test"}.intersection(grouped):
        return skipped("A val or test split is required for feature drift comparison.")
    pq_module = load_pyarrow_parquet() if any(
        path.suffix.lower() == ".parquet" for path in files
    ) else None
    moments: dict[str, _Moments] = {}
    files_scanned = 0
    for split, paths in grouped.items():
        moments[split] = {}
        for path in paths:
            if path.suffix.lower() == ".parquet" and pq_module is None:
                continue
            files_scanned += 1
            try:
                if path.suffix.lower() == ".csv":
                    _scan_csv(path, moments[split])
                elif path.suffix.lower() == ".parquet":
                    _scan_parquet(path, pq_module, moments[split])
                else:
                    loaded = np.load(path, allow_pickle=False, mmap_mode="r")
                    if isinstance(loaded, np.lib.npyio.NpzFile):
                        with loaded as archive:
                            for name in archive.files:
                                _merge_array(moments[split], name, archive[name])
                    else:
                        _merge_array(moments[split], path.stem, loaded)
            except Exception:
                continue
    comparisons: list[dict[str, Any]] = []
    columns_compared = drifted_feature_count = 0
    max_drift_score = 0.0
    for eval_split in ("val", "test"):
        for column in sorted(moments.get(eval_split, {})):
            if column not in moments["train"]:
                continue
            train_n, train_mean, train_m2 = moments["train"][column]
            eval_n, eval_mean, eval_m2 = moments[eval_split][column]
            if min(train_n, eval_n) < min_samples_per_split:
                continue
            columns_compared += 1
            variance_train = train_m2 / (train_n - 1)
            variance_eval = eval_m2 / (eval_n - 1)
            pooled_std = math.sqrt(variance_train / 2.0 + variance_eval / 2.0)
            mean_shift = abs(eval_mean - train_mean)
            score = (
                mean_shift / pooled_std if pooled_std > 1e-12
                else 0.0 if mean_shift <= 1e-12 else 999999.0
            )
            if not math.isfinite(score):
                score = sys.float_info.max
            max_drift_score = max(max_drift_score, score)
            if score >= warn_zscore:
                drifted_feature_count += 1
                comparisons.append({
                    "split": eval_split, "feature": column, "train_mean": train_mean,
                    "eval_mean": eval_mean, "drift_score": score,
                })
                comparisons.sort(key=lambda item: -item["drift_score"])
                del comparisons[ctx.max_evidence:]
    if columns_compared == 0:
        return [Finding(
            "DATA007", Severity.INFO, "No comparable numeric columns found",
            "No numeric columns met the shared-feature and minimum-sample requirements.",
            {**base, "files_scanned": files_scanned},
            "Ensure train and val/test contain matching numeric columns with enough samples.",
        )]
    evidence = {
        "files_scanned": files_scanned, "splits": splits,
        "columns_compared": columns_compared, "drifted_feature_count": drifted_feature_count,
        "max_drift_score": round(max_drift_score, 4),
        "drifted_features": comparisons[:ctx.max_evidence],
    }
    severity = (Severity.ERROR if max_drift_score >= error_zscore else
                Severity.WARN if max_drift_score >= warn_zscore else Severity.PASS)
    summary = (
        f"Compared {columns_compared} numeric feature/split pair(s); maximum standardized "
        f"mean shift is {max_drift_score:.4f}."
    )
    fix_hint = (
        "Review split sampling, feature preprocessing, and distribution changes."
        if severity in {Severity.WARN, Severity.ERROR} else ""
    )
    return [Finding("DATA007", severity, "Cross-split feature drift", summary, evidence, fix_hint)]


DATA007_RULE = RuleSpec(
    "DATA007", "feature-drift", "audit",
    "Detect numeric feature distribution drift between train and val/test splits.",
    check_feature_drift,
)

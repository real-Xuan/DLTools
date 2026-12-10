from __future__ import annotations

import csv
import math
import os
from pathlib import Path
from typing import Any

from dlpreflight.utils import optional_import

SPLITS = {"train": "train", "val": "val", "valid": "val", "test": "test"}
MISSING_TOKENS = {"", "na", "null", "none"}
CsvMetric = tuple[str, int, int, int, set[str] | None]


def scan_csv_stats(path: Path) -> tuple[tuple[str, ...], list[CsvMetric]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        columns = tuple(reader.fieldnames or ())
        stats: dict[str, list[Any]] = {column: [0, 0, 0, set()] for column in columns}
        for row in reader:
            for column, values in stats.items():
                count, missing, non_finite, distinct = values
                value = row.get(column)
                text = "" if value is None else value.strip()
                values[0] = count + 1
                if text.lower() in MISSING_TOKENS:
                    values[1] = missing + 1
                    continue
                try:
                    finite = math.isfinite(float(text))
                except ValueError:
                    finite = True
                if not finite:
                    values[2] = non_finite + 1
                elif distinct is not None:
                    distinct.add(text)
                    if len(distinct) > 2:
                        values[3] = None
    return columns, [
        (column, int(count), int(missing), int(non_finite), distinct)
        for column, (count, missing, non_finite, distinct) in stats.items()
    ]


def split_for_tabular(path: Path, root: Path) -> str:
    for part in path.relative_to(root).parts[:-1]:
        split = SPLITS.get(part.lower())
        if split is not None:
            return split
    prefix = path.stem.lower().replace("-", "_").replace(".", "_").split("_", 1)[0]
    return SPLITS.get(prefix, "default")


def iter_tabular_files(root: Path, extensions: set[str]) -> list[Path]:
    files = []
    for directory, subdirs, names in os.walk(root):
        subdirs[:] = [name for name in subdirs if not name.startswith(".")]
        files.extend(
            Path(directory) / name
            for name in names
            if not name.startswith(".") and Path(name).suffix.lower() in extensions
        )
    return sorted(files)


def load_pyarrow_parquet() -> Any | None:
    try:
        return optional_import("pyarrow.parquet", "pip install dlpreflight[parquet]")
    except ImportError:
        return None


def scan_parquet_stats(
    path: Path, pq_module: Any
) -> tuple[tuple[str, ...], list[tuple[str, int, int, int, set[str] | None]]]:
    parquet = pq_module.ParquetFile(path)
    columns = tuple(parquet.schema_arrow.names)
    stats: dict[str, list[Any]] = {column: [0, 0, 0, set()] for column in columns}
    for batch in parquet.iter_batches(batch_size=8192):
        for column, values in zip(columns, batch.columns, strict=True):
            count, missing, non_finite, distinct = stats[column]
            for value in values.to_pylist():
                count += 1
                text = "" if value is None else str(value).strip()
                if value is None or text.lower() in MISSING_TOKENS:
                    missing += 1
                    continue
                try:
                    finite = math.isfinite(float(value))
                except (TypeError, ValueError, OverflowError):
                    finite = True
                if not finite:
                    non_finite += 1
                elif distinct is not None:
                    distinct.add(text)
                    if len(distinct) > 2:
                        distinct = None
            stats[column] = [count, missing, non_finite, distinct]
    return columns, [
        (column, count, missing, non_finite, distinct)
        for column, (count, missing, non_finite, distinct) in stats.items()
    ]

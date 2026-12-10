from __future__ import annotations

import os
from pathlib import Path

from dlpreflight.core import Finding, RuleSpec, Severity

from .context import AuditContext

_SPLITS = {
    "train": "train",
    "val": "val",
    "valid": "val",
    "validation": "val",
    "test": "test",
}
_DATA_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".gif",
    ".webp",
    ".tif",
    ".tiff",
    ".csv",
    ".tsv",
    ".json",
    ".jsonl",
    ".parquet",
    ".feather",
    ".arrow",
    ".npy",
    ".npz",
    ".pt",
    ".pth",
    ".h5",
    ".hdf5",
    ".pkl",
    ".pickle",
    ".bin",
    ".safetensors",
    ".txt",
}


def _children(path: Path, evidence_limit: int) -> tuple[set[str], bool, bool, int, list[str]]:
    classes: set[str] = set()
    has_class_dirs = False
    class_data_found = False
    file_count = 0
    sample_files: list[str] = []
    with os.scandir(path) as entries:
        for entry in entries:
            if entry.name.startswith("."):
                continue
            if entry.is_dir(follow_symlinks=False):
                has_class_dirs = True
                classes.add(entry.name)
                with os.scandir(entry.path) as class_entries:
                    if any(
                        item.is_file(follow_symlinks=False)
                        and Path(item.name).suffix.lower() in _DATA_EXTENSIONS
                        for item in class_entries
                        if not item.name.startswith(".")
                    ):
                        class_data_found = True
            elif (
                entry.is_file(follow_symlinks=False)
                and Path(entry.name).suffix.lower() in _DATA_EXTENSIONS
            ):
                file_count += 1
                if len(sample_files) < evidence_limit:
                    sample_files.append(entry.path)
    return classes, has_class_dirs, class_data_found, file_count, sample_files


def check_dataset_layout(ctx: AuditContext) -> list[Finding]:
    """Check split completeness, class consistency, and stray files."""
    root = ctx.root
    split_dirs = {
        _SPLITS[entry.name.lower()]: entry
        for entry in root.iterdir()
        if not entry.name.startswith(".") and entry.is_dir() and entry.name.lower() in _SPLITS
    }
    evidence_limit = min(ctx.max_evidence, 20)
    findings: list[Finding] = []

    def add(severity: Severity, title: str, summary: str, evidence: dict, fix_hint: str) -> None:
        findings.append(
            Finding(
                code="DATA005",
                severity=severity,
                title=title,
                summary=summary,
                evidence=evidence,
                fix_hint=fix_hint,
            )
        )

    if "train" in split_dirs and not ({"val", "test"} & split_dirs.keys()):
        add(
            Severity.WARN,
            "No holdout split found",
            "A train split exists, but no validation or test split was found.",
            {"train_split": str(split_dirs["train"])},
            "Add a validation or test split before evaluating model performance.",
        )

    classified_dirs = list(split_dirs.items()) if split_dirs else [("default", root)]
    class_maps: dict[str, set[str]] = {}
    for split, directory in classified_dirs:
        classes, has_class_dirs, class_data_found, file_count, sample_files = _children(
            directory, evidence_limit
        )
        if has_class_dirs:
            class_maps[split] = classes
            if class_data_found and file_count:
                add(
                    Severity.WARN,
                    "Unlabeled files alongside class folders",
                    (
                        f"Found {file_count} data file(s) directly in {split!r} "
                        "beside class directories."
                    ),
                    {
                        "split": split,
                        "file_count": file_count,
                        "sample_files": sample_files,
                    },
                    "Move each file into its class directory or remove unintended files.",
                )

    if "train" in class_maps:
        train_classes = class_maps["train"]
        for split in ("val", "test"):
            eval_classes = class_maps.get(split)
            if eval_classes is None:
                continue
            unseen = sorted(eval_classes - train_classes, key=str.casefold)
            missing = sorted(train_classes - eval_classes, key=str.casefold)
            if unseen:
                add(
                    Severity.ERROR,
                    "Evaluation classes missing from train",
                    f"{split} contains {len(unseen)} class(es) absent from train.",
                    {
                        "split": split,
                        "class_count": len(unseen),
                        "classes": unseen[:evidence_limit],
                    },
                    "Add training examples for every class used in validation or test.",
                )
            if missing:
                add(
                    Severity.WARN,
                    "Train classes missing from evaluation split",
                    f"{split} omits {len(missing)} class(es) present in train.",
                    {
                        "split": split,
                        "class_count": len(missing),
                        "classes": missing[:evidence_limit],
                    },
                    "Include every trained class in evaluation splits where appropriate.",
                )

    if not findings:
        add(
            Severity.PASS,
            "Dataset layout is consistent",
            "No split, class consistency, or orphan-file issues were detected.",
            {"splits": sorted(split_dirs), "classified": bool(class_maps)},
            "",
        )
    return findings


DATA005_RULE = RuleSpec(
    code="DATA005",
    name="dataset-layout",
    scope="audit",
    description="Check dataset split completeness, class consistency, and stray data files.",
    fn=check_dataset_layout,
)


__all__ = ["DATA005_RULE", "check_dataset_layout"]

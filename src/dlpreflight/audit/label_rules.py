from __future__ import annotations

import math

from dlpreflight.core import Finding, RuleSpec, Severity

from .context import AuditContext


def check_label_balance(
    ctx: AuditContext,
    *,
    warn_ratio: float = 10.0,
    error_ratio: float = 50.0,
) -> list[Finding]:
    if (
        isinstance(warn_ratio, bool)
        or not isinstance(warn_ratio, (int, float))
        or not math.isfinite(warn_ratio)
        or warn_ratio < 1.0
    ):
        raise ValueError("warn_ratio must be a finite number >= 1.0")
    if (
        isinstance(error_ratio, bool)
        or not isinstance(error_ratio, (int, float))
        or not math.isfinite(error_ratio)
        or error_ratio < warn_ratio
    ):
        raise ValueError("error_ratio must be a finite number >= warn_ratio")

    split_names = {"train": "train", "val": "val", "valid": "val", "test": "test"}
    split_dirs = [
        (directory, split_names[directory.name.lower()])
        for directory in ctx.root.iterdir()
        if (
            not directory.name.startswith(".")
            and directory.is_dir()
            and directory.name.lower() in split_names
        )
    ]
    if split_dirs:
        class_directories = [
            (split, class_dir)
            for split_dir, split in split_dirs
            for class_dir in split_dir.iterdir()
            if not class_dir.name.startswith(".") and class_dir.is_dir()
        ]
        split_counts = {split: {} for _, split in split_dirs}
    else:
        class_directories = [
            ("default", class_dir)
            for class_dir in ctx.root.iterdir()
            if not class_dir.name.startswith(".") and class_dir.is_dir()
        ]
        split_counts = {"default": {}}

    for split, class_dir in class_directories:
        split_counts[split].setdefault(class_dir.name, 0)

    for record in ctx.iter_records():
        if record.label != "unlabeled":
            split_counts.setdefault(record.split, {}).setdefault(record.label, 0)
            split_counts[record.split][record.label] += 1

    empty_classes = []
    extensions = {extension.lower() for extension in ctx.extensions}
    for _, class_dir in class_directories:
        if not any(
            not path.name.startswith(".")
            and path.is_file()
            and path.suffix.lower() in extensions
            for path in class_dir.iterdir()
        ):
            empty_classes.append(class_dir.name)

    global_counts: dict[str, int] = {}
    for counts in split_counts.values():
        for label, count in counts.items():
            global_counts[label] = global_counts.get(label, 0) + count

    singleton_classes = [
        label for label, count in global_counts.items() if count == 1
    ]
    non_empty_counts = [count for count in global_counts.values() if count > 0]
    raw_imbalance_ratio = (
        max(non_empty_counts) / min(non_empty_counts) if non_empty_counts else None
    )
    imbalance_ratio = (
        round(raw_imbalance_ratio, 2) if raw_imbalance_ratio is not None else None
    )
    num_classes = len(global_counts)
    if num_classes == 0:
        return [
            Finding(
                code="DATA004",
                severity=Severity.INFO,
                title="Label balance check skipped",
                summary=(
                    "No labeled class folders were found; this appears to be an "
                    "unlabeled layout."
                ),
                evidence={
                    "class_counts": {"global": {}},
                    "num_classes": 0,
                    "imbalance_ratio": None,
                    "empty_classes": [],
                    "singleton_classes": [],
                },
                fix_hint="Organize files into class folders to enable label balance checks.",
            )
        ]

    severity = Severity.PASS
    if empty_classes or singleton_classes:
        severity = Severity.WARN
    if raw_imbalance_ratio is not None and raw_imbalance_ratio >= warn_ratio:
        severity = Severity.WARN
    if raw_imbalance_ratio is not None and raw_imbalance_ratio >= error_ratio:
        severity = Severity.ERROR

    evidence_limit = min(ctx.max_evidence, 20)
    ordered_counts = {
        split: {
            label: counts[label]
            for label in sorted(counts, key=lambda value: (value.lower(), value))[
                :evidence_limit
            ]
        }
        for split, counts in sorted(split_counts.items())
    }
    ordered_counts["global"] = {
        label: global_counts[label]
        for label in sorted(global_counts, key=lambda value: (value.lower(), value))[
            :evidence_limit
        ]
    }
    evidence = {
        "class_counts": ordered_counts,
        "class_count_totals": {
            **{split: len(counts) for split, counts in sorted(split_counts.items())},
            "global": num_classes,
        },
        "num_classes": num_classes,
        "imbalance_ratio": imbalance_ratio,
        "empty_classes": sorted(empty_classes, key=lambda value: (value.lower(), value))[
            :evidence_limit
        ],
        "empty_class_count": len(empty_classes),
        "singleton_classes": sorted(
            singleton_classes, key=lambda value: (value.lower(), value)
        )[:evidence_limit],
        "singleton_class_count": len(singleton_classes),
    }
    ratio_summary = (
        f"The global max/min class ratio is {imbalance_ratio:.2f}."
        if imbalance_ratio is not None
        else "No non-empty labeled classes were found."
    )
    return [
        Finding(
            code="DATA004",
            severity=severity,
            title="Class label balance",
            summary=(
                f"Found {num_classes} labeled class(es). {ratio_summary} "
                f"Empty class folders: {len(empty_classes)}; singleton classes: "
                f"{len(singleton_classes)}."
            ),
            evidence=evidence,
            fix_hint=(
                "Add samples to empty or singleton classes and balance class counts "
                "before splitting the dataset."
                if severity is not Severity.PASS
                else ""
            ),
        )
    ]


DATA004_RULE = RuleSpec(
    code="DATA004",
    name="label-balance",
    scope="audit",
    description="Detect empty classes, singleton classes, and severe class imbalance.",
    fn=check_label_balance,
)

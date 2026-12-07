from __future__ import annotations

import hashlib
from itertools import combinations
from pathlib import Path

from dlpreflight.core import Finding, RuleSpec, Severity
from dlpreflight.utils import optional_import

from .context import AuditContext, SampleRecord


def compute_sha256(path: Path, chunk_size: int = 65536) -> str:
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
        raise TypeError("chunk_size must be an integer")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _load_image_module() -> object | None:
    try:
        return optional_import("PIL.Image", "pip install dlpreflight[vision]")
    except ImportError:
        return None


def _compute_dhash(path: Path, hash_size: int, image_module: object) -> int | None:
    try:
        with image_module.open(path) as image:  # type: ignore[attr-defined]
            resized = image.convert("L").resize((hash_size + 1, hash_size))
            pixels = resized.tobytes()
        result = 0
        for row in range(hash_size):
            offset = row * (hash_size + 1)
            for column in range(hash_size):
                result = (result << 1) | (pixels[offset + column] > pixels[offset + column + 1])
        return result
    except Exception:
        return None


def compute_dhash(path: Path, hash_size: int = 8) -> int | None:
    if isinstance(hash_size, bool) or not isinstance(hash_size, int):
        raise TypeError("hash_size must be an integer")
    if hash_size <= 0:
        raise ValueError("hash_size must be positive")
    image_module = _load_image_module()
    return None if image_module is None else _compute_dhash(path, hash_size, image_module)


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _add_sample_pair(
    samples: list[dict[str, str]],
    ctx: AuditContext,
    first: SampleRecord,
    second: SampleRecord,
    match_type: str,
) -> None:
    if len(samples) < ctx.max_evidence:
        samples.append(
            {
                "split_a": first.split,
                "path_a": first.path.relative_to(ctx.root).as_posix(),
                "split_b": second.split,
                "path_b": second.path.relative_to(ctx.root).as_posix(),
                "match_type": match_type,
            }
        )


def check_cross_split_leakage(
    ctx: AuditContext,
    *,
    max_hamming_distance: int = 4,
) -> list[Finding]:
    if isinstance(max_hamming_distance, bool) or not isinstance(max_hamming_distance, int):
        raise TypeError("max_hamming_distance must be an integer")
    if not 0 <= max_hamming_distance <= 64:
        raise ValueError("max_hamming_distance must be between 0 and 64")

    records = ctx.iter_records()
    splits = sorted({record.split for record in records})
    image_module = _load_image_module()
    perceptual_enabled = image_module is not None
    hashed_records: list[tuple[SampleRecord, str, int | None]] = []
    unreadable_count = 0

    for record in records:
        try:
            sha256 = compute_sha256(record.path)
        except OSError:
            unreadable_count += 1
            continue
        dhash = (
            _compute_dhash(record.path, 8, image_module) if image_module is not None else None
        )
        hashed_records.append((record, sha256, dhash))

    exact_leak_count = 0
    near_leak_count = 0
    within_split_exact_dups = 0
    sample_pairs: list[dict[str, str]] = []
    exact_groups: dict[str, list[SampleRecord]] = {}
    for record, sha256, _ in hashed_records:
        exact_groups.setdefault(sha256, []).append(record)

    for group in exact_groups.values():
        for first, second in combinations(group, 2):
            if first.split == second.split:
                within_split_exact_dups += 1
            else:
                exact_leak_count += 1
                _add_sample_pair(sample_pairs, ctx, first, second, "exact")

    for index, (first, first_sha, first_hash) in enumerate(hashed_records):
        if first_hash is None:
            continue
        for second_index in range(index + 1, len(hashed_records)):
            second, second_sha, second_hash = hashed_records[second_index]
            if first.split == second.split or first_sha == second_sha or second_hash is None:
                continue
            if hamming_distance(first_hash, second_hash) <= max_hamming_distance:
                near_leak_count += 1
                _add_sample_pair(sample_pairs, ctx, first, second, "near")

    evidence = {
        "scanned_count": len(records),
        "unreadable_count": unreadable_count,
        "splits": splits,
        "exact_leak_count": exact_leak_count,
        "near_leak_count": near_leak_count,
        "within_split_exact_dups": within_split_exact_dups,
        "sample_pairs": sample_pairs,
        "perceptual_enabled": perceptual_enabled,
    }

    if len(splits) < 2:
        return [
            Finding(
                code="DATA002",
                severity=Severity.INFO,
                title="Cross-split leakage check skipped",
                summary="Cross-split leakage detection requires at least two dataset splits.",
                evidence=evidence,
                fix_hint="Organize the dataset into at least two splits to check for leakage.",
            )
        ]
    if exact_leak_count:
        severity = Severity.ERROR
        summary = f"Found {exact_leak_count} exact cross-split duplicate pair(s)."
    elif near_leak_count:
        severity = Severity.WARN
        summary = f"Found {near_leak_count} near-duplicate cross-split pair(s)."
    else:
        severity = Severity.PASS
        summary = "No exact or near-duplicate files were found across dataset splits."

    return [
        Finding(
            code="DATA002",
            severity=severity,
            title="Cross-split duplicate leakage",
            summary=summary,
            evidence=evidence,
            fix_hint=(
                "Remove duplicate or near-duplicate files from all but one split."
                if severity in {Severity.ERROR, Severity.WARN}
                else ""
            ),
        )
    ]


DATA002_RULE = RuleSpec(
    code="DATA002",
    name="cross-split-leakage",
    scope="audit",
    description="Detect exact and near-duplicate files shared across train/val/test splits.",
    fn=check_cross_split_leakage,
)

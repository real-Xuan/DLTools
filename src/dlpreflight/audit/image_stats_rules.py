from __future__ import annotations

import math
from typing import Any

from dlpreflight.core import Finding, RuleSpec, Severity
from dlpreflight.utils import optional_import

from .context import AuditContext


def check_image_consistency(
    ctx: AuditContext,
    *,
    max_aspect_ratio: float = 5.0,
    min_side: int = 16,
) -> list[Finding]:
    if (
        isinstance(max_aspect_ratio, bool)
        or not isinstance(max_aspect_ratio, (int, float))
        or not math.isfinite(max_aspect_ratio)
        or max_aspect_ratio <= 1.0
    ):
        raise ValueError("max_aspect_ratio must be a finite number greater than 1.0")
    if isinstance(min_side, bool) or not isinstance(min_side, int) or min_side < 1:
        raise ValueError("min_side must be an integer greater than or equal to 1")

    records = ctx.iter_records()
    if not records:
        return [
            Finding(
                code="DATA003",
                severity=Severity.INFO,
                title="No image files found",
                summary="No supported image files were found to inspect.",
                evidence={"scanned_count": 0},
            )
        ]
    try:
        image_module = optional_import("PIL.Image", "pip install dlpreflight[vision]")
    except ImportError:
        return [
            Finding(
                code="DATA003",
                severity=Severity.INFO,
                title="Image consistency check skipped",
                summary="Pillow is required to inspect image modes and dimensions.",
                evidence={"scanned_count": len(records), "pillow_available": False},
                fix_hint="Install with: pip install dlpreflight[vision]",
            )
        ]

    mode_counts: dict[str, int] = {}
    tiny_samples: list[str] = []
    extreme_aspect_samples: list[str] = []
    tiny_count = 0
    extreme_aspect_count = 0
    unreadable_count = 0
    for record in records:
        try:
            with image_module.open(record.path) as image:  # type: ignore[attr-defined]
                mode = image.mode
                width, height = image.size
        except Exception:
            unreadable_count += 1
            continue
        mode_counts[mode] = mode_counts.get(mode, 0) + 1
        sample = record.path.relative_to(ctx.root).as_posix()
        if min(width, height) < min_side:
            tiny_count += 1
            if len(tiny_samples) < ctx.max_evidence:
                tiny_samples.append(sample)
        if max(width, height) / max(min(width, height), 1) > max_aspect_ratio:
            extreme_aspect_count += 1
            if len(extreme_aspect_samples) < ctx.max_evidence:
                extreme_aspect_samples.append(sample)

    has_outliers = len(mode_counts) > 1 or tiny_count > 0 or extreme_aspect_count > 0
    if has_outliers:
        severity = Severity.WARN
        title = "Inconsistent image modes or dimensions"
        summary = (
            "Image files use mixed color modes or include unusually small or "
            "extreme-aspect-ratio dimensions."
        )
        fix_hint = "Normalize image color modes and resize or review the listed outliers."
    else:
        severity = Severity.PASS
        title = "Image modes and dimensions are consistent"
        summary = "Scanned images have consistent modes and no configured size outliers."
        fix_hint = ""
    evidence: dict[str, Any] = {
        "scanned_count": len(records),
        "mode_counts": dict(sorted(mode_counts.items())),
        "tiny_count": tiny_count,
        "tiny_samples": tiny_samples,
        "extreme_aspect_count": extreme_aspect_count,
        "extreme_aspect_samples": extreme_aspect_samples,
        "unreadable_count": unreadable_count,
    }
    return [
        Finding(
            code="DATA003",
            severity=severity,
            title=title,
            summary=summary,
            evidence=evidence,
            fix_hint=fix_hint,
        )
    ]


DATA003_RULE = RuleSpec(
    code="DATA003",
    name="image-consistency",
    scope="audit",
    description=(
        "Detect mixed image color modes/channels and extreme resolution or aspect-ratio outliers."
    ),
    fn=check_image_consistency,
)


__all__ = ["check_image_consistency", "DATA003_RULE"]

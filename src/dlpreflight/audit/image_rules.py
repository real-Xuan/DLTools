from __future__ import annotations

import os
from pathlib import Path

from dlpreflight.core import Finding, RuleSpec, Severity
from dlpreflight.utils import optional_import

from .context import AuditContext

_MAGIC_BYTES = {
    ".bmp": lambda header: header.startswith(b"BM"),
    ".jpeg": lambda header: header.startswith(b"\xff\xd8\xff"),
    ".jpg": lambda header: header.startswith(b"\xff\xd8\xff"),
    ".png": lambda header: header.startswith(b"\x89PNG\r\n\x1a\n"),
    ".tif": lambda header: header.startswith((b"II*\x00", b"MM\x00*")),
    ".tiff": lambda header: header.startswith((b"II*\x00", b"MM\x00*")),
    ".webp": lambda header: (
        len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WEBP"
    ),
}


def _has_image_header(path: Path) -> bool:
    try:
        with path.open("rb") as stream:
            header = stream.read(12)
    except OSError:
        return False
    check = _MAGIC_BYTES.get(path.suffix.lower())
    return check is not None and check(header)


def check_corrupt_files(ctx: AuditContext) -> list[Finding]:
    records = ctx.iter_records()
    scanned_count = 0
    corrupt_count = 0
    sample_paths: list[str] = []
    image_module: object | None = None
    pillow_available = True
    fallback_used = False

    for record in records:
        scanned_count += 1
        path = record.path
        try:
            if path.stat().st_size == 0:
                corrupt = True
            elif pillow_available:
                if image_module is None:
                    try:
                        image_module = optional_import(
                            "PIL.Image", "pip install dlpreflight[vision]"
                        )
                    except ImportError:
                        pillow_available = False
                        fallback_used = True
                        corrupt = not _has_image_header(path)
                    else:
                        corrupt = False
                else:
                    corrupt = False

                if pillow_available:
                    try:
                        with image_module.open(path) as image:  # type: ignore[attr-defined]
                            image.verify()
                    except Exception:
                        corrupt = True
            else:
                corrupt = not _has_image_header(path)
        except OSError:
            corrupt = True

        if corrupt:
            corrupt_count += 1
            if len(sample_paths) < min(ctx.max_evidence, 20):
                sample_paths.append(path.relative_to(ctx.root).as_posix())

    evidence = {"scanned_count": scanned_count, "corrupt_count": corrupt_count}
    if fallback_used:
        evidence["validation"] = "Magic-byte header check only; Pillow is unavailable."
    if corrupt_count:
        evidence["sample_paths"] = sample_paths
        return [
            Finding(
                code="DATA001",
                severity=Severity.ERROR,
                title="Corrupt dataset files",
                summary=(
                    f"Found {corrupt_count} corrupt or unreadable file(s) "
                    f"among {scanned_count} scanned."
                ),
                evidence=evidence,
                fix_hint="Remove or replace the listed files with readable image files.",
            )
        ]
    if scanned_count == 0:
        non_image_extensions = {".csv", ".npy", ".npz", ".parquet", ".jsonl"}
        has_non_image_files = False
        for _directory, subdirs, names in os.walk(ctx.root):
            subdirs[:] = [name for name in subdirs if not name.startswith(".")]
            if any(
                not name.startswith(".")
                and Path(name).suffix.lower() in non_image_extensions
                for name in names
            ):
                has_non_image_files = True
                break
        if has_non_image_files:
            return [
                Finding(
                    code="DATA001",
                    severity=Severity.INFO,
                    title="No image files found",
                    summary=(
                        "No image files were found; non-image dataset files are audited "
                        "by other rules."
                    ),
                    evidence=evidence,
                    fix_hint="",
                )
            ]
        return [
            Finding(
                code="DATA001",
                severity=Severity.ERROR,
                title="No dataset files found",
                summary="No supported image files were found in the dataset directory.",
                evidence=evidence,
                fix_hint=(
                    "Add supported image files or verify the dataset root and directory layout."
                ),
            )
        ]
    return [
        Finding(
            code="DATA001",
            severity=Severity.PASS,
            title="Dataset files are readable",
            summary=f"All {scanned_count} scanned file(s) are readable.",
            evidence=evidence,
            fix_hint="",
        )
    ]


DATA001_RULE = RuleSpec(
    code="DATA001",
    name="corrupt-files",
    scope="audit",
    description="Detect zero-byte or unreadable/corrupt dataset files.",
    fn=check_corrupt_files,
)

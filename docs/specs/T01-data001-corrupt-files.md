# T01: `DATA001` — Corrupt, Zero-Byte, and Unreadable Image/File Checker

## Goal
Implement the shared `AuditContext` dataset scanner contract and rule `DATA001` to detect zero-byte files and unreadable/corrupt images before training starts.

## Allowed Files
- `src/dltools/audit/__init__.py`
- `src/dltools/audit/context.py`
- `src/dltools/audit/image_rules.py`
- `tests/test_audit_data001.py`

## Dependencies & Constraints
- Import `Finding`, `RuleSpec`, `Severity` from `dltools.core`.
- Use `dltools.utils.optional_import("PIL.Image", "pip install dltools[vision]")` lazily inside image verification so `dltools.audit` imports cleanly even when `Pillow` is not installed (fall back to zero-byte + magic-byte header check if `Pillow` is absent and note it in `evidence`).
- Keep files streaming/bounded: inspect one file at a time, never preload image pixels for all files into RAM, and cap `evidence["sample_paths"]` to at most `20` items (always include `corrupt_count` and `scanned_count`).
- Keep `src/dltools/core/` untouched.

## Exact Public Interface

In `src/dltools/audit/context.py`:
```python
@dataclass(frozen=True, slots=True)
class SampleRecord:
    path: Path
    split: str       # e.g. "train", "val", "test", or "default"
    label: str       # class directory name or "unlabeled"

@dataclass(slots=True)
class AuditContext:
    root: Path
    extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff")
    max_evidence: int = 20

    def __post_init__(self) -> None: ...  # validate root exists and is a directory
    def iter_records(self) -> list[SampleRecord]: ...
```
- `iter_records()` directory convention:
  - If `root` contains split subdirs (`train`, `val`, `valid`, `test` — case-insensitive; normalize `valid` -> `"val"`), scan `<root>/<split>/<class>/<file>` (or `<root>/<split>/<file>` with `label="unlabeled"`).
  - Otherwise scan `<root>/<class>/<file>` with `split="default"`, or `<root>/<file>` with `split="default", label="unlabeled"`.
  - Ignore hidden files/dirs starting with `.`.

In `src/dltools/audit/image_rules.py`:
```python
def check_corrupt_files(ctx: AuditContext) -> list[Finding]: ...

DATA001_RULE = RuleSpec(
    code="DATA001",
    name="corrupt-files",
    scope="audit",
    description="Detect zero-byte or unreadable/corrupt dataset files.",
    fn=check_corrupt_files,
)
```

## Behavior & Edge Cases
- **Empty dataset (`scanned_count == 0`)**: return 1 `Finding` with `Severity.ERROR`, `code="DATA001"`, clear `fix_hint`.
- **Zero-byte or unreadable/corrupt file(s) found**: return 1 `Finding` with `Severity.ERROR`, `code="DATA001"`, `evidence={"scanned_count": N, "corrupt_count": K, "sample_paths": [...]}` (up to `ctx.max_evidence` relative paths).
- **All files valid**: return 1 `Finding` with `Severity.PASS`, `code="DATA001"`, `evidence={"scanned_count": N, "corrupt_count": 0}`.
- Always open images with `with Image.open(path) as img: img.verify()` to avoid leaking file descriptors.

## Acceptance Criteria (`pytest`)
In `tests/test_audit_data001.py`:
1. Valid synthetic PNGs under `tmp_path/train/cat/` and `tmp_path/val/cat/` -> `Severity.PASS`, `corrupt_count == 0`.
2. Zero-byte `.jpg` file -> `Severity.ERROR`, `corrupt_count == 1`, file path appears in `evidence["sample_paths"]`.
3. Truncated/corrupt `.png` bytes (when `PIL` available, or corrupt header) -> `Severity.ERROR`.
4. Empty directory -> `Severity.ERROR`.
5. Evidence list is capped at `max_evidence` when corrupt files exceed `max_evidence`.

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import pytest

from dlpreflight.audit import DATA001_RULE, AuditContext, check_corrupt_files
from dlpreflight.core import Severity


def _png_chunk(kind: bytes, data: bytes) -> bytes:
    payload = kind + data
    return struct.pack(">I", len(data)) + payload + struct.pack(">I", zlib.crc32(payload))


def _png_bytes() -> bytes:
    header = struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0)
    pixels = b"\x00" + b"\xff\x00\x00" * 2 + b"\x00" + b"\x00\xff\x00" * 2
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", header)
        + _png_chunk(b"IDAT", zlib.compress(pixels))
        + _png_chunk(b"IEND", b"")
    )


def _write_png(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_png_bytes())


def test_valid_split_images_pass(tmp_path: Path) -> None:
    _write_png(tmp_path / "train" / "cat" / "train.png")
    _write_png(tmp_path / "val" / "cat" / "val.png")

    finding = check_corrupt_files(AuditContext(tmp_path))[0]

    assert finding.severity is Severity.PASS
    assert finding.evidence == {"scanned_count": 2, "corrupt_count": 0}
    assert DATA001_RULE.fn is check_corrupt_files


def test_zero_byte_file_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "cat" / "empty.jpg"
    path.parent.mkdir()
    path.touch()

    finding = check_corrupt_files(AuditContext(tmp_path))[0]

    assert finding.severity is Severity.ERROR
    assert finding.evidence["corrupt_count"] == 1
    assert finding.evidence["sample_paths"] == ["cat/empty.jpg"]


def test_corrupt_png_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "broken.png"
    path.write_bytes(b"not a PNG")

    finding = check_corrupt_files(AuditContext(tmp_path))[0]

    assert finding.severity is Severity.ERROR
    assert finding.evidence["corrupt_count"] == 1


def test_empty_dataset_is_error(tmp_path: Path) -> None:
    finding = check_corrupt_files(AuditContext(tmp_path))[0]

    assert finding.severity is Severity.ERROR
    assert finding.evidence == {"scanned_count": 0, "corrupt_count": 0}
    assert finding.fix_hint


def test_hidden_git_data_does_not_make_dataset_nonempty(tmp_path: Path) -> None:
    hidden = tmp_path / ".git"
    hidden.mkdir()
    (hidden / "data.csv").write_text("a\n1\n", encoding="utf-8")

    finding = check_corrupt_files(AuditContext(tmp_path))[0]

    assert finding.severity is Severity.ERROR


def test_visible_jsonl_is_reported_as_non_image_data(tmp_path: Path) -> None:
    (tmp_path / "train.jsonl").write_text('{"text":"sample"}\n', encoding="utf-8")

    finding = check_corrupt_files(AuditContext(tmp_path))[0]

    assert finding.severity is Severity.INFO


def test_visible_parquet_is_reported_as_non_image_data(tmp_path: Path) -> None:
    (tmp_path / "train.parquet").touch()

    finding = check_corrupt_files(AuditContext(tmp_path))[0]

    assert finding.severity is Severity.INFO


def test_corrupt_file_evidence_is_capped(tmp_path: Path) -> None:
    for index in range(5):
        path = tmp_path / f"{index}.jpg"
        path.touch()

    finding = check_corrupt_files(AuditContext(tmp_path, max_evidence=2))[0]

    assert finding.evidence["corrupt_count"] == 5
    assert len(finding.evidence["sample_paths"]) == 2


def test_corrupt_file_evidence_never_exceeds_twenty(tmp_path: Path) -> None:
    for index in range(21):
        (tmp_path / f"{index}.jpg").touch()

    finding = check_corrupt_files(AuditContext(tmp_path, max_evidence=30))[0]

    assert finding.evidence["corrupt_count"] == 21
    assert len(finding.evidence["sample_paths"]) == 20


def test_pillow_unavailable_uses_and_reports_magic_byte_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dlpreflight.audit import image_rules

    path = tmp_path / "header-only.png"
    path.write_bytes(b"\x89PNG\r\n\x1a\n")

    def unavailable(*_: str) -> object:
        raise ImportError("Pillow unavailable")

    monkeypatch.setattr(image_rules, "optional_import", unavailable)

    finding = check_corrupt_files(AuditContext(tmp_path))[0]

    assert finding.severity is Severity.PASS
    assert "Pillow is unavailable" in finding.evidence["validation"]


def test_context_ignores_hidden_paths_and_normalizes_valid_split(tmp_path: Path) -> None:
    _write_png(tmp_path / "VALID" / "cat" / "visible.png")
    _write_png(tmp_path / "VALID" / ".hidden" / "hidden.png")
    _write_png(tmp_path / ".hidden" / "hidden.png")

    records = AuditContext(tmp_path).iter_records()

    assert [(record.split, record.label, record.path.name) for record in records] == [
        ("val", "cat", "visible.png")
    ]


def test_context_requires_existing_directory(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        AuditContext(tmp_path / "missing")

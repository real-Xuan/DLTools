from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import pytest

try:
    from PIL import Image, ImageEnhance
except ImportError:
    Image = None
    ImageEnhance = None

from dlpreflight.audit import leakage_rules
from dlpreflight.audit.context import AuditContext
from dlpreflight.core import Severity


def _write_pattern(path: Path, *, invert: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if Image is None:
        path.write_bytes(b"synthetic-image-data" + bytes([int(invert)]))
        return
    image = Image.new("L", (32, 32))
    pixels = [
        (170 if ((x // 4 + y // 4) % 2) else 80) ^ (255 if invert else 0)
        for y in range(32)
        for x in range(32)
    ]
    image.putdata(pixels)
    image.save(path)


def _finding(root: Path, **context_options: int):
    return leakage_rules.check_cross_split_leakage(
        AuditContext(root, **context_options)
    )[0]


def test_identical_cross_split_images_are_errors(tmp_path: Path) -> None:
    source = tmp_path / "train" / "cat" / "source.png"
    _write_pattern(source)
    target = tmp_path / "val" / "cat" / "copy.png"
    target.parent.mkdir(parents=True)
    shutil.copyfile(source, target)

    finding = _finding(tmp_path)

    assert finding.severity is Severity.ERROR
    assert finding.evidence["exact_leak_count"] >= 1
    assert finding.evidence["sample_pairs"][0]["match_type"] == "exact"
    assert leakage_rules.DATA002_RULE.fn is leakage_rules.check_cross_split_leakage


def test_brightness_adjusted_cross_split_copy_is_near_duplicate(tmp_path: Path) -> None:
    if Image is None or ImageEnhance is None:
        pytest.skip("Pillow is required to generate near-duplicate images")
    source = tmp_path / "train" / "pattern.png"
    _write_pattern(source)
    target = tmp_path / "test" / "pattern.png"
    target.parent.mkdir()
    with Image.open(source) as image:
        ImageEnhance.Brightness(image).enhance(1.05).save(target)

    finding = _finding(tmp_path)

    assert source.read_bytes() != target.read_bytes()
    assert finding.severity is Severity.WARN
    assert finding.evidence["near_leak_count"] >= 1


def test_same_split_duplicates_do_not_count_as_leakage(tmp_path: Path) -> None:
    first = tmp_path / "train" / "first.png"
    _write_pattern(first)
    second = tmp_path / "train" / "second.png"
    second.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(first, second)
    _write_pattern(tmp_path / "val" / "different.png", invert=True)

    finding = _finding(tmp_path)

    assert finding.severity is Severity.PASS
    assert finding.evidence["exact_leak_count"] == 0
    assert finding.evidence["within_split_exact_dups"] == 1


def test_single_split_returns_info(tmp_path: Path) -> None:
    _write_pattern(tmp_path / "train" / "only.png")

    finding = _finding(tmp_path)

    assert finding.severity is Severity.INFO
    assert "at least two" in finding.summary


def test_distinct_images_across_splits_pass(tmp_path: Path) -> None:
    _write_pattern(tmp_path / "train" / "pattern.png")
    _write_pattern(tmp_path / "val" / "inverse.png", invert=True)

    finding = _finding(tmp_path)

    assert finding.severity is Severity.PASS
    assert finding.evidence["exact_leak_count"] == 0
    assert finding.evidence["near_leak_count"] == 0


def test_sha256_streams_using_requested_chunk_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "data.bin"
    content = b"streaming data" * 100
    path.write_bytes(content)
    reads: list[int] = []
    original_open = Path.open

    class TrackedStream:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.stream.close()

        def read(self, size: int) -> bytes:
            reads.append(size)
            return self.stream.read(size)

    def tracked_open(file_path: Path, *args, **kwargs):
        stream = original_open(file_path, *args, **kwargs)
        return TrackedStream(stream) if file_path == path else stream

    monkeypatch.setattr(Path, "open", tracked_open)

    assert leakage_rules.compute_sha256(path, chunk_size=17) == hashlib.sha256(content).hexdigest()
    assert reads and set(reads) == {17}


def test_pillow_unavailable_keeps_exact_detection(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source = tmp_path / "train" / "source.png"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"identical file bytes")
    target = tmp_path / "val" / "copy.png"
    target.parent.mkdir()
    shutil.copyfile(source, target)

    def unavailable(*_: str) -> object:
        raise ImportError("Pillow unavailable")

    monkeypatch.setattr(leakage_rules, "optional_import", unavailable)

    finding = _finding(tmp_path)

    assert finding.severity is Severity.ERROR
    assert finding.evidence["perceptual_enabled"] is False
    assert finding.evidence["exact_leak_count"] == 1
    assert leakage_rules.compute_dhash(source) is None


def test_corrupt_image_dhash_returns_none(tmp_path: Path) -> None:
    path = tmp_path / "corrupt.png"
    path.write_bytes(b"not an image")

    assert leakage_rules.compute_dhash(path) is None


def test_sample_pairs_respect_max_evidence(tmp_path: Path) -> None:
    for split in ("train", "val", "test"):
        _write_pattern(tmp_path / split / f"{split}.png")

    finding = _finding(tmp_path, max_evidence=1)

    assert len(finding.evidence["sample_pairs"]) <= 1


def test_hamming_distance_counts_different_bits() -> None:
    assert leakage_rules.hamming_distance(0b1010, 0b0011) == 2

from __future__ import annotations

from pathlib import Path

import pytest

from dlpreflight.audit import AuditContext
from dlpreflight.audit.image_stats_rules import check_image_consistency
from dlpreflight.core import Severity


def _write_image(path: Path, size: tuple[int, int], mode: str = "RGB") -> None:
    image = pytest.importorskip("PIL.Image")
    image.new(mode, size).save(path)


def test_uniform_rgb_images_pass(tmp_path: Path) -> None:
    _write_image(tmp_path / "one.png", (32, 32))
    _write_image(tmp_path / "two.png", (32, 32))

    finding = check_image_consistency(AuditContext(tmp_path))[0]

    assert finding.severity is Severity.PASS
    assert finding.evidence["mode_counts"] == {"RGB": 2}


def test_mixed_image_modes_warn(tmp_path: Path) -> None:
    _write_image(tmp_path / "rgb.png", (32, 32), "RGB")
    _write_image(tmp_path / "rgba.png", (32, 32), "RGBA")

    finding = check_image_consistency(AuditContext(tmp_path))[0]

    assert finding.severity is Severity.WARN
    assert len(finding.evidence["mode_counts"]) == 2


@pytest.mark.parametrize(
    ("name", "size", "kwargs", "count_key", "sample_key"),
    [
        ("tiny.png", (8, 8), {}, "tiny_count", "tiny_samples"),
        (
            "wide.png",
            (100, 10),
            {"max_aspect_ratio": 5.0},
            "extreme_aspect_count",
            "extreme_aspect_samples",
        ),
    ],
)
def test_outlier_counts_and_samples_are_bounded(
    tmp_path: Path,
    name: str,
    size: tuple[int, int],
    kwargs: dict[str, float],
    count_key: str,
    sample_key: str,
) -> None:
    for index in range(3):
        _write_image(tmp_path / f"{index}-{name}", size)

    finding = check_image_consistency(AuditContext(tmp_path, max_evidence=1), **kwargs)[0]

    assert finding.severity is Severity.WARN
    assert finding.evidence[count_key] == 3
    assert len(finding.evidence[sample_key]) == 1


def test_no_images_returns_info(tmp_path: Path) -> None:
    finding = check_image_consistency(AuditContext(tmp_path))[0]

    assert finding.severity is Severity.INFO
    assert finding.evidence == {"scanned_count": 0}


def test_pillow_unavailable_returns_info(tmp_path: Path, monkeypatch) -> None:
    _write_image(tmp_path / "one.png", (32, 32))
    import dlpreflight.audit.image_stats_rules as module

    def unavailable(*_args):
        raise ImportError("Pillow unavailable")

    monkeypatch.setattr(module, "optional_import", unavailable)

    finding = check_image_consistency(AuditContext(tmp_path))[0]

    assert finding.severity is Severity.INFO
    assert finding.evidence["pillow_available"] is False


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"max_aspect_ratio": 1.0}, "max_aspect_ratio"),
        ({"max_aspect_ratio": float("inf")}, "max_aspect_ratio"),
        ({"min_side": 0}, "min_side"),
        ({"min_side": True}, "min_side"),
    ],
)
def test_invalid_thresholds_raise_value_error(tmp_path: Path, kwargs, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        check_image_consistency(AuditContext(tmp_path), **kwargs)

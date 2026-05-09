"""Unit tests for the preset A/B development tool."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from tools.preset_ab_test import (
    _create_comparison_sheet,
    _pick_best_result,
    _prepare_source,
    _score_report,
    _split_presets,
)


def _report(
    *,
    preset: str,
    better: bool,
    publishable: bool,
    detail_gain: float,
    enhancement_score: float = 7.0,
    sharpness_score: float = 4.0,
) -> dict:
    return {
        "preset": preset,
        "output": f"{preset}.png",
        "fallback_used": False,
        "saved_file_validation": {"dimension_check_passed": True},
        "final_verdict": {
            "status": "completed_ai_strong" if publishable else "completed_ai_not_better_than_resize",
            "can_publish_as_enhanced": publishable,
        },
        "comparison_to_bicubic": {
            "is_better_than_resize": better,
            "detail_gain_score": detail_gain,
            "crop_comparison": {"average_detail_gain_score": detail_gain},
        },
        "quality_score": {
            "enhancement_score": enhancement_score,
            "sharpness_score": sharpness_score,
        },
        "model_actual": "test_model",
    }


def test_split_presets_strips_empty_items():
    assert _split_presets("Photo Detail, ,Strong Detail") == ["Photo Detail", "Strong Detail"]


def test_score_report_prioritizes_publishable_bicubic_winner():
    weak = _report(
        preset="Weak",
        better=False,
        publishable=False,
        detail_gain=-5.0,
        enhancement_score=9.0,
    )
    strong = _report(
        preset="Strong",
        better=True,
        publishable=True,
        detail_gain=3.0,
        enhancement_score=7.0,
    )

    assert _score_report(strong) > _score_report(weak)


def test_pick_best_result_returns_best_preset_summary():
    results = [
        {"preset": "Photo Detail", "report": _report(preset="Photo Detail", better=False, publishable=False, detail_gain=-2.0)},
        {"preset": "Product HD", "report": _report(preset="Product HD", better=True, publishable=True, detail_gain=5.0)},
    ]

    best = _pick_best_result(results)

    assert best["preset"] == "Product HD"
    assert best["model"] == "test_model"
    assert best["is_better_than_resize"] is True


def test_prepare_source_creates_preview_copy_for_large_input(tmp_path: Path):
    source = tmp_path / "large.jpg"
    image = np.zeros((120, 240, 3), dtype=np.uint8)
    Image.fromarray(image).save(source)

    working_source, preview_used = _prepare_source(source, tmp_path, max_input_side=60)

    assert preview_used is True
    assert working_source != source
    with Image.open(working_source) as img:
        assert max(img.size) == 60


def test_create_comparison_sheet_uses_existing_outputs(tmp_path: Path):
    source = tmp_path / "source.png"
    bicubic = tmp_path / "bicubic.png"
    output = tmp_path / "preset.png"
    for path in (source, bicubic, output):
        Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8)).save(path)

    sheet = _create_comparison_sheet(
        source,
        bicubic,
        [{"preset": "Photo Detail", "report": {"output": str(output)}}],
        tmp_path,
    )

    assert sheet.exists()
    with Image.open(sheet) as img:
        assert img.size[0] > 0
        assert img.size[1] > 0

from __future__ import annotations

import numpy as np
from unittest.mock import patch

from app.model_resolver import resolve_model, select_model
from app.quality_scorer import QualityScorer, calculate_sharpness_score


def test_resize_fallback_cannot_pass_as_real_enhancement():
    before = np.zeros((32, 24, 3), dtype=np.float32)
    before[8:24, 6:18] = 1.0
    after = np.repeat(np.repeat(before, 2, axis=0), 2, axis=1)

    report = QualityScorer().score(
        before,
        after,
        scale_factor=2,
        model_type="resize",
        is_real_enhancer=False,
        fallback_used=True,
    )

    assert report.detail_score == 0.0
    assert report.sharpness_score == 0.0
    assert report.enhancement_score == 0.0
    assert report.verdict == "UPSCALE_ONLY"


def test_real_enhancer_reports_non_resize_model_type_when_available():
    _path, backend, config = select_model(backend="auto", scale=2, model="auto")

    assert backend in {"onnx_directml", "opencv_sr"}
    assert config["model_type"] == "super_resolution"
    assert config["is_real_enhancer"] is True
    assert config["fallback"] is False


def test_directml_without_real_onnx_model_is_visible_resize_fallback():
    with patch("app.model_resolver.model_file_exists", return_value=False):
        _path, config = resolve_model("opencv_edsr_x4", scale=2, backend_type="onnx_directml")

    assert config["model_id"] == "directml_resize_fallback_x2"
    assert config["model_type"] == "resize"
    assert config["is_real_enhancer"] is False
    assert config["fallback"] is True


def test_directml_prefers_installed_real_onnx_model_before_resize_fallback():
    def fake_model_exists(spec):
        return spec.id == "realesrgan_photo_x2_onnx"

    with patch("app.model_resolver.model_file_exists", side_effect=fake_model_exists):
        with patch("app.model_resolver.os.path.exists", return_value=True):
            _path, config = resolve_model(
                "opencv_edsr_x4",
                scale=2,
                backend_type="onnx_directml",
                allow_fallback=False,
            )

    assert config["model_id"] == "realesrgan_photo_x2_onnx"
    assert config["model_type"] == "super_resolution"
    assert config["backend"] == "onnx_directml"
    assert config["is_real_enhancer"] is True
    assert config["fallback"] is False


def test_directml_scale_2_can_use_installed_x4_realesrgan_adapter():
    def fake_model_exists(spec):
        return spec.id == "realesrgan_photo_x2_via_x4_onnx"

    with patch("app.model_resolver.model_file_exists", side_effect=fake_model_exists):
        with patch("app.model_resolver.os.path.exists", return_value=True):
            _path, config = resolve_model(
                "opencv_edsr_x4",
                scale=2,
                backend_type="onnx_directml",
                allow_fallback=False,
            )

    assert config["model_id"] == "realesrgan_photo_x2_via_x4_onnx"
    assert config["scale"] == 2
    assert config["pre_downscale"] == 0.5
    assert config["output_scale"] == 2
    assert config["backend"] == "onnx_directml"
    assert config["is_real_enhancer"] is True
    assert config["fallback"] is False


def test_no_fake_success_when_scores_are_zero():
    before = np.ones((20, 20, 3), dtype=np.float32) * 0.5
    after = np.repeat(np.repeat(before, 2, axis=0), 2, axis=1)

    report = QualityScorer().score(
        before,
        after,
        scale_factor=2,
        model_type="super_resolution",
        is_real_enhancer=True,
        fallback_used=False,
    )

    assert report.detail_score == 0.0
    assert report.sharpness_score == 0.0
    assert report.enhancement_score == 0.0
    assert report.verdict in {"UPSCALE_ONLY", "WEAK"}
    assert report.verdict not in {"GOOD", "STRONG"}


def test_real_enhancer_metrics_can_register_detail_gain():
    before = np.zeros((32, 32, 3), dtype=np.float32)
    before[8:24, 8:24] = 0.6
    after = np.repeat(np.repeat(before, 2, axis=0), 2, axis=1)
    after[16:48:4, 16:48:4] = 1.0

    report = QualityScorer().score(
        before,
        after,
        scale_factor=2,
        model_type="super_resolution",
        is_real_enhancer=True,
        fallback_used=False,
    )

    assert report.detail_score > 0.05
    assert report.sharpness_score > 0.05
    assert report.enhancement_score > 0.3
    assert report.verdict != "UPSCALE_ONLY"


def test_sharpness_score_detects_mild_ai_microcontrast_gain():
    h, w = 96, 96
    y = np.linspace(0.2, 0.8, h, dtype=np.float32)[:, None]
    x = np.linspace(0.15, 0.85, w, dtype=np.float32)[None, :]
    before = np.stack(
        [
            np.broadcast_to(x, (h, w)),
            np.broadcast_to(y, (h, w)),
            np.full((h, w), 0.45, dtype=np.float32),
        ],
        axis=2,
    )
    before[24:72, 30:66] *= 0.72

    try:
        import cv2
    except ImportError:  # pragma: no cover
        return

    upscaled = cv2.resize(before, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
    blurred = cv2.GaussianBlur(upscaled, (0, 0), 0.9)
    after = np.clip(upscaled + (upscaled - blurred) * 0.45, 0.0, 1.0)

    assert calculate_sharpness_score(before, after) > 0.05

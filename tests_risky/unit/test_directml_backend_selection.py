"""Tests for AMD/DirectML backend selection."""
from __future__ import annotations

import numpy as np
import pytest
from unittest.mock import patch

from app.models import EnhancementMode, Operation, OperationType, Preset, TileConfig
from app.model_resolver import resolve_model
from pipeline import pipeline as pipeline_module
from pipeline.pipeline import Pipeline
from ui.settings_panel import _BACKEND_OPTIONS


def test_amd_directml_backend_is_available_in_settings_options():
    assert ("AMD GPU (DirectML)", "onnx_directml") in _BACKEND_OPTIONS


def test_directml_backend_resolves_x2_resize_model():
    with patch("app.model_resolver.model_file_exists", return_value=False):
        path, config = resolve_model("opencv_edsr_x4", scale=2, backend_type="onnx_directml")

    assert path.endswith("models\\directml_resize_x2.onnx") or path.endswith("models/directml_resize_x2.onnx")
    assert config["backend"] == "onnx_directml"
    assert config["model_id"] == "directml_resize_fallback_x2"
    assert config["model_type"] == "resize"
    assert config["is_real_enhancer"] is False
    assert config["fallback"] is True
    assert config["scale"] == 2


def test_directml_backend_resolves_x4_resize_model():
    with patch("app.model_resolver.model_file_exists", return_value=False):
        path, config = resolve_model("opencv_edsr_x2", scale=4, backend_type="onnx_directml")

    assert path.endswith("models\\directml_resize_x4.onnx") or path.endswith("models/directml_resize_x4.onnx")
    assert config["backend"] == "onnx_directml"
    assert config["model_id"] == "directml_resize_fallback_x4"
    assert config["model_type"] == "resize"
    assert config["is_real_enhancer"] is False
    assert config["fallback"] is True
    assert config["scale"] == 4


class _CountingDirectMLBackend:
    backend_type = "onnx_directml"

    def __init__(self, scale: int = 2) -> None:
        self.scale = scale
        self.calls: list[tuple[int, ...]] = []
        self.preferred_tile_size = 0
        self.preferred_overlap = 0
        self.is_real_enhancer = True
        self.fallback_used = False
        self.post_sharpen_strength = 0.0
        self.post_sharpen_radius = 0.9

    def run(self, img: np.ndarray) -> np.ndarray:
        self.calls.append(img.shape)
        return np.repeat(
            np.repeat(img, self.scale, axis=0),
            self.scale,
            axis=1,
        ).astype(np.float32)


def _portrait_like_preset() -> Preset:
    return Preset(
        name="Portrait Natural",
        operations=[
            Operation(OperationType.DENOISE, 0.6),
            Operation(OperationType.UPSCALE),
            Operation(OperationType.FACE_ENHANCE),
            Operation(OperationType.COLOR_CLEANUP),
            Operation(OperationType.SHARPEN, 0.3),
        ],
        model_id="opencv_edsr_x4",
        enhancement_mode=EnhancementMode.PHOTO,
    )


def test_directml_pipeline_tiles_large_images_when_auto_tile_enabled():
    image = np.zeros((768, 768, 3), dtype=np.float32)
    backend = _CountingDirectMLBackend(scale=2)
    pipeline = Pipeline(_portrait_like_preset(), backend)

    result = pipeline.process(image, TileConfig(auto_tile=True, tile_size=128, overlap=32))

    assert len(backend.calls) > 1
    assert all(shape[0] <= 192 and shape[1] <= 192 for shape in backend.calls)
    assert result.shape == (1536, 1536, 3)


def test_directml_pipeline_caps_tiles_for_fixed_shape_onnx_models():
    image = np.zeros((256, 256, 3), dtype=np.float32)
    backend = _CountingDirectMLBackend(scale=4)
    backend.preferred_tile_size = 96
    backend.preferred_overlap = 16
    pipeline = Pipeline(_portrait_like_preset(), backend)

    result = pipeline.process(image, TileConfig(auto_tile=True, tile_size=512, overlap=32))

    assert len(backend.calls) > 1
    assert all(shape[0] <= 128 and shape[1] <= 128 for shape in backend.calls)
    assert result.shape == (1024, 1024, 3)


def test_directml_pipeline_skips_cpu_heavy_preset_filters(monkeypatch: pytest.MonkeyPatch):
    def fail_cpu_filter(image: np.ndarray, strength: float) -> np.ndarray:
        raise AssertionError("CPU filter should not run on DirectML fast path")

    for op_type in (
        OperationType.DENOISE,
        OperationType.FACE_ENHANCE,
        OperationType.COLOR_CLEANUP,
        OperationType.SHARPEN,
    ):
        monkeypatch.setitem(pipeline_module._OP_HANDLERS, op_type, fail_cpu_filter)

    image = np.zeros((32, 32, 3), dtype=np.float32)
    backend = _CountingDirectMLBackend(scale=2)
    pipeline = Pipeline(_portrait_like_preset(), backend)

    result = pipeline.process(image, TileConfig(auto_tile=False))

    assert backend.calls == [image.shape]
    assert result.shape == (64, 64, 3)


def test_directml_pipeline_applies_mild_post_sharpen_when_enabled():
    image = np.zeros((32, 32, 3), dtype=np.float32)
    image[:, :16] = 0.35
    image[:, 16:] = 0.65
    image[10:22, 10:22] = 0.5

    backend = _CountingDirectMLBackend(scale=2)
    backend.post_sharpen_strength = 0.16
    pipeline = Pipeline(_portrait_like_preset(), backend)

    result = pipeline.process(image, TileConfig(auto_tile=False))
    resize_only = np.repeat(np.repeat(image, 2, axis=0), 2, axis=1)

    assert result.shape == resize_only.shape
    assert float(np.max(np.abs(result - resize_only))) > 0.0
    assert float(np.max(np.abs(result - resize_only))) < 0.025


def test_directml_resize_fallback_does_not_get_post_sharpened():
    image = np.zeros((24, 24, 3), dtype=np.float32)
    image[:, :12] = 0.3
    image[:, 12:] = 0.7

    backend = _CountingDirectMLBackend(scale=2)
    backend.is_real_enhancer = False
    backend.fallback_used = True
    backend.post_sharpen_strength = 0.16
    pipeline = Pipeline(_portrait_like_preset(), backend)

    result = pipeline.process(image, TileConfig(auto_tile=False))
    resize_only = np.repeat(np.repeat(image, 2, axis=0), 2, axis=1)

    assert np.allclose(result, resize_only)

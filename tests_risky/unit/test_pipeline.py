"""Unit tests for Pipeline class."""
from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

from app.models import (
    EnhancementMode,
    Operation,
    OperationType,
    Preset,
    TileConfig,
)
from pipeline.pipeline import Pipeline


def _make_backend(scale: int = 2) -> MagicMock:
    """Buat mock BackendInterface yang mengupscale gambar sesuai scale."""
    backend = MagicMock()

    def fake_run(img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        c = img.shape[2] if img.ndim == 3 else 1
        return np.zeros((h * scale, w * scale, c), dtype=np.float32)

    backend.run.side_effect = fake_run
    backend.scale = scale  # Add scale attribute for validation
    return backend


def _make_preset(ops: list[OperationType], scale: int = 2) -> Preset:
    return Preset(
        name="Test",
        operations=[Operation(op_type=op) for op in ops],
        model_id="test_model",
        enhancement_mode=EnhancementMode.PHOTO,
    )


def _random_image(h: int = 64, w: int = 64, c: int = 3) -> np.ndarray:
    rng = np.random.default_rng(42)
    return rng.random((h, w, c)).astype(np.float32)


# ── Output shape ──────────────────────────────────────────────────────────────

class TestOutputShape:
    def test_upscale_2x_produces_correct_shape(self):
        image = _random_image(32, 32)
        preset = _make_preset([OperationType.UPSCALE], scale=2)
        backend = _make_backend(scale=2)
        pipeline = Pipeline(preset, backend)
        result = pipeline.process(image, TileConfig(auto_tile=False))
        assert result.shape == (64, 64, 3)

    def test_upscale_4x_produces_correct_shape(self):
        image = _random_image(16, 16)
        preset = _make_preset([OperationType.UPSCALE], scale=4)
        backend = _make_backend(scale=4)
        pipeline = Pipeline(preset, backend)
        result = pipeline.process(image, TileConfig(auto_tile=False))
        assert result.shape == (64, 64, 3)

    def test_no_upscale_preserves_shape(self):
        image = _random_image(32, 32)
        preset = _make_preset([OperationType.DENOISE])
        backend = _make_backend(scale=2)
        pipeline = Pipeline(preset, backend)
        result = pipeline.process(image, TileConfig(auto_tile=False))
        assert result.shape == image.shape


# ── Operation order ───────────────────────────────────────────────────────────

class TestOperationOrder:
    def test_backend_run_called_for_upscale(self):
        image = _random_image(32, 32)
        preset = _make_preset([OperationType.UPSCALE])
        backend = _make_backend(scale=2)
        pipeline = Pipeline(preset, backend)
        pipeline.process(image, TileConfig(auto_tile=False))
        backend.run.assert_called_once()

    def test_backend_not_called_without_upscale(self):
        image = _random_image(32, 32)
        preset = _make_preset([OperationType.DENOISE, OperationType.SHARPEN])
        backend = _make_backend(scale=2)
        pipeline = Pipeline(preset, backend)
        pipeline.process(image, TileConfig(auto_tile=False))
        backend.run.assert_not_called()

    def test_full_pipeline_order(self):
        """Semua operasi dieksekusi tanpa error."""
        image = _random_image(32, 32)
        ops = [
            OperationType.DENOISE,
            OperationType.DEBLUR,
            OperationType.ARTIFACT_REDUCTION,
            OperationType.UPSCALE,
            OperationType.SHARPEN,
            OperationType.EDGE_ENHANCEMENT,
        ]
        preset = _make_preset(ops)
        backend = _make_backend(scale=2)
        pipeline = Pipeline(preset, backend)
        result = pipeline.process(image, TileConfig(auto_tile=False))
        assert result.shape == (64, 64, 3)


# ── Output range ──────────────────────────────────────────────────────────────

class TestOutputRange:
    def test_output_values_in_valid_range(self):
        image = _random_image(32, 32)
        ops = [
            OperationType.DENOISE,
            OperationType.SHARPEN,
            OperationType.EDGE_ENHANCEMENT,
        ]
        preset = _make_preset(ops)
        backend = _make_backend(scale=2)
        pipeline = Pipeline(preset, backend)
        result = pipeline.process(image, TileConfig(auto_tile=False))
        assert result.min() >= 0.0
        assert result.max() <= 1.0

    def test_output_dtype_is_float32(self):
        image = _random_image(32, 32)
        preset = _make_preset([OperationType.DENOISE])
        backend = _make_backend(scale=2)
        pipeline = Pipeline(preset, backend)
        result = pipeline.process(image, TileConfig(auto_tile=False))
        assert result.dtype == np.float32


# ── Determinism ───────────────────────────────────────────────────────────────

class TestDeterminism:
    def test_same_input_produces_same_output(self):
        """Req 18.2: output deterministik untuk input dan preset yang sama."""
        image = _random_image(32, 32)
        ops = [OperationType.DENOISE, OperationType.SHARPEN]
        preset = _make_preset(ops)

        backend1 = _make_backend(scale=2)
        backend2 = _make_backend(scale=2)

        result1 = Pipeline(preset, backend1).process(image.copy(), TileConfig(auto_tile=False))
        result2 = Pipeline(preset, backend2).process(image.copy(), TileConfig(auto_tile=False))

        np.testing.assert_array_equal(result1, result2)


# ── Empty operations ──────────────────────────────────────────────────────────

class TestEdgeCases:
    def test_empty_operations_returns_input_unchanged(self):
        image = _random_image(32, 32)
        preset = _make_preset([])
        backend = _make_backend(scale=2)
        pipeline = Pipeline(preset, backend)
        result = pipeline.process(image, TileConfig(auto_tile=False))
        np.testing.assert_array_almost_equal(result, image)

    def test_texture_recovery_operation(self):
        image = _random_image(32, 32)
        preset = _make_preset([OperationType.TEXTURE_RECOVERY])
        backend = _make_backend(scale=2)
        pipeline = Pipeline(preset, backend)
        result = pipeline.process(image, TileConfig(auto_tile=False))
        assert result.shape == image.shape

    def test_color_cleanup_operation(self):
        image = _random_image(32, 32)
        preset = _make_preset([OperationType.COLOR_CLEANUP])
        backend = _make_backend(scale=2)
        pipeline = Pipeline(preset, backend)
        result = pipeline.process(image, TileConfig(auto_tile=False))
        assert result.shape == image.shape

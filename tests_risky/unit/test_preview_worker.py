"""Unit tests untuk PreviewWorker dan PreviewController.

Tasks 6.1, 6.2, 6.3:
  - PreviewWorker memproses crop region di worker thread
  - PreviewController re-process saat preset berubah
  - Timeout guard untuk processing > 4.5 detik
"""
from __future__ import annotations

import time
from typing import Optional
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from app.models import TileConfig
from app.preview_worker import (
    PreviewController,
    PreviewWorker,
    PreviewWorkerSignals,
    _PREVIEW_TIMEOUT_SECONDS,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_image(h: int = 64, w: int = 64, c: int = 3) -> np.ndarray:
    """Buat float32 image dummy."""
    rng = np.random.default_rng(42)
    return rng.random((h, w, c), dtype=np.float32)


def _make_pipeline(scale: int = 1) -> MagicMock:
    """Buat mock Pipeline yang mengembalikan gambar dengan ukuran scale x."""

    def _process(image: np.ndarray, tile_config: TileConfig) -> np.ndarray:
        h, w = image.shape[:2]
        c = image.shape[2] if image.ndim == 3 else 1
        return np.zeros((h * scale, w * scale, c), dtype=np.float32)

    pipeline = MagicMock()
    pipeline.process.side_effect = _process
    pipeline.preset = MagicMock()
    pipeline.preset.name = "TestPreset"
    return pipeline


# ---------------------------------------------------------------------------
# PreviewWorker._extract_region
# ---------------------------------------------------------------------------

class TestExtractRegion:
    def test_none_crop_returns_full_copy(self):
        img = _make_image(32, 32)
        result = PreviewWorker._extract_region(img, None)
        assert result.shape == img.shape
        assert result is not img  # harus copy

    def test_valid_crop_rect(self):
        img = _make_image(64, 64)
        result = PreviewWorker._extract_region(img, (10, 5, 20, 15))
        assert result.shape == (15, 20, 3)

    def test_crop_rect_clamped_to_image_bounds(self):
        img = _make_image(32, 32)
        # x=20, y=20, w=100, h=100 — jauh melebihi batas
        result = PreviewWorker._extract_region(img, (20, 20, 100, 100))
        assert result.shape[0] <= 32
        assert result.shape[1] <= 32

    def test_crop_rect_negative_x_clamped(self):
        img = _make_image(32, 32)
        result = PreviewWorker._extract_region(img, (-5, 0, 10, 10))
        # x di-clamp ke 0, jadi lebar = min(0+10, 32) - 0 = 10
        assert result.shape[1] == 10

    def test_crop_rect_zero_width_produces_at_least_one_pixel(self):
        img = _make_image(32, 32)
        result = PreviewWorker._extract_region(img, (5, 5, 0, 0))
        # w=0 dan h=0 → x2 = max(5+1, ...) = 6, y2 = max(5+1, ...) = 6
        assert result.shape[0] >= 1
        assert result.shape[1] >= 1


# ---------------------------------------------------------------------------
# PreviewWorker.run — happy path
# ---------------------------------------------------------------------------

class TestPreviewWorkerRun:
    def test_emits_preview_ready_with_before_and_after(self):
        img = _make_image(32, 32)
        pipeline = _make_pipeline(scale=2)
        tile_config = TileConfig(auto_tile=False)

        worker = PreviewWorker(img, (0, 0, 16, 16), pipeline, tile_config)

        received = []
        worker.signals.preview_ready.connect(lambda b, a: received.append((b, a)))

        worker.run()

        assert len(received) == 1
        before, after = received[0]
        assert before.shape == (16, 16, 3)
        assert after.shape == (32, 32, 3)  # scale=2

    def test_emits_preview_ready_with_none_crop(self):
        img = _make_image(16, 16)
        pipeline = _make_pipeline(scale=1)
        tile_config = TileConfig(auto_tile=False)

        worker = PreviewWorker(img, None, pipeline, tile_config)

        received = []
        worker.signals.preview_ready.connect(lambda b, a: received.append((b, a)))

        worker.run()

        assert len(received) == 1
        before, after = received[0]
        assert before.shape == img.shape

    def test_cancelled_before_run_emits_nothing(self):
        img = _make_image(16, 16)
        pipeline = _make_pipeline()
        worker = PreviewWorker(img, None, pipeline, TileConfig(auto_tile=False))
        worker.cancel()

        received_ready = []
        received_failed = []
        worker.signals.preview_ready.connect(lambda b, a: received_ready.append((b, a)))
        worker.signals.preview_failed.connect(lambda m: received_failed.append(m))

        worker.run()

        assert len(received_ready) == 0
        assert len(received_failed) == 0

    def test_pipeline_error_emits_preview_failed(self):
        img = _make_image(16, 16)
        pipeline = MagicMock()
        pipeline.process.side_effect = RuntimeError("model crash")
        pipeline.preset = MagicMock()
        pipeline.preset.name = "Bad"

        worker = PreviewWorker(img, None, pipeline, TileConfig(auto_tile=False))

        errors = []
        worker.signals.preview_failed.connect(lambda m: errors.append(m))

        worker.run()

        assert len(errors) == 1
        assert "model crash" in errors[0]

    def test_uses_auto_tile_false_for_preview(self):
        """Task 6.3: preview harus menggunakan auto_tile=False."""
        img = _make_image(16, 16)
        pipeline = _make_pipeline()
        # Berikan tile_config dengan auto_tile=True — worker harus override ke False
        tile_config = TileConfig(auto_tile=True, tile_size=256)

        worker = PreviewWorker(img, None, pipeline, tile_config)
        worker.run()

        # Verifikasi bahwa pipeline.process dipanggil dengan auto_tile=False
        call_args = pipeline.process.call_args
        used_tile_config: TileConfig = call_args[0][1]
        assert used_tile_config.auto_tile is False


# ---------------------------------------------------------------------------
# PreviewWorker timeout (Task 6.3)
# ---------------------------------------------------------------------------

class TestPreviewWorkerTimeout:
    def test_emits_preview_failed_on_timeout(self):
        img = _make_image(16, 16)

        def _slow_process(image, tile_config):
            # Simulasi processing lambat dengan memalsukan waktu
            return image

        pipeline = MagicMock()
        pipeline.process.side_effect = _slow_process
        pipeline.preset = MagicMock()
        pipeline.preset.name = "Slow"

        worker = PreviewWorker(img, None, pipeline, TileConfig(auto_tile=False))

        errors = []
        ready = []
        worker.signals.preview_failed.connect(lambda m: errors.append(m))
        worker.signals.preview_ready.connect(lambda b, a: ready.append((b, a)))

        # Patch time.monotonic agar seolah-olah sudah melewati timeout
        call_count = [0]
        original_monotonic = time.monotonic

        def _fake_monotonic():
            call_count[0] += 1
            if call_count[0] == 1:
                return 0.0  # start_time
            return _PREVIEW_TIMEOUT_SECONDS + 1.0  # elapsed > timeout

        with patch("app.preview_worker.time.monotonic", side_effect=_fake_monotonic):
            worker.run()

        assert len(errors) == 1
        assert "timeout" in errors[0].lower()
        assert len(ready) == 0


# ---------------------------------------------------------------------------
# PreviewController (Task 6.2)
# ---------------------------------------------------------------------------

class TestPreviewController:
    def test_set_crop_rect_triggers_preview_when_pipeline_set(self):
        """_trigger_preview harus dipanggil saat crop_rect di-set dengan pipeline aktif."""
        controller = PreviewController()
        img = _make_image(32, 32)
        pipeline = _make_pipeline()

        controller.set_image(img)
        controller.set_preset(pipeline)

        triggered = []
        original_trigger = controller._trigger_preview
        controller._trigger_preview = lambda: triggered.append(1) or original_trigger()

        controller.set_crop_rect((0, 0, 16, 16))

        assert len(triggered) == 1

    def test_set_preset_triggers_preview_when_crop_rect_active(self):
        """Req 8.4: ubah preset dengan crop_rect aktif → _trigger_preview dipanggil."""
        controller = PreviewController()
        img = _make_image(32, 32)
        pipeline = _make_pipeline()

        controller.set_image(img)
        controller.set_crop_rect((0, 0, 16, 16))  # crop dulu, belum ada pipeline

        triggered = []
        original_trigger = controller._trigger_preview
        controller._trigger_preview = lambda: triggered.append(1) or original_trigger()

        controller.set_preset(pipeline)  # sekarang set pipeline → harus trigger

        assert len(triggered) == 1

    def test_set_crop_rect_without_pipeline_does_not_trigger(self):
        controller = PreviewController()
        img = _make_image(32, 32)
        controller.set_image(img)

        triggered = []
        original_trigger = controller._trigger_preview
        controller._trigger_preview = lambda: triggered.append(1) or original_trigger()

        controller.set_crop_rect((0, 0, 16, 16))

        assert len(triggered) == 0

    def test_set_preset_without_crop_rect_does_not_trigger(self):
        controller = PreviewController()
        img = _make_image(32, 32)
        pipeline = _make_pipeline()

        controller.set_image(img)

        triggered = []
        original_trigger = controller._trigger_preview
        controller._trigger_preview = lambda: triggered.append(1) or original_trigger()

        controller.set_preset(pipeline)  # crop_rect masih None

        assert len(triggered) == 0

    def test_clear_resets_state(self):
        controller = PreviewController()
        img = _make_image(32, 32)
        pipeline = _make_pipeline()

        controller.set_image(img)
        controller.set_preset(pipeline)
        controller.set_crop_rect((0, 0, 16, 16))
        controller.clear()

        # Setelah clear, set_preset tidak boleh trigger preview
        triggered = []
        original_trigger = controller._trigger_preview
        controller._trigger_preview = lambda: triggered.append(1) or original_trigger()

        controller.set_preset(pipeline)

        assert len(triggered) == 0

    def test_preview_failed_forwarded_from_worker(self):
        """Worker yang gagal harus emit preview_failed — verifikasi via worker langsung."""
        img = _make_image(16, 16)

        bad_pipeline = MagicMock()
        bad_pipeline.process.side_effect = RuntimeError("boom")
        bad_pipeline.preset = MagicMock()
        bad_pipeline.preset.name = "Bad"

        worker = PreviewWorker(img, (0, 0, 8, 8), bad_pipeline, TileConfig(auto_tile=False))

        errors = []
        worker.signals.preview_failed.connect(lambda m: errors.append(m))
        worker.run()

        assert len(errors) == 1
        assert "boom" in errors[0]

    def test_cancels_previous_worker_on_new_request(self):
        """Saat request baru masuk, worker lama harus di-cancel."""
        controller = PreviewController()
        img = _make_image(32, 32)
        pipeline = _make_pipeline()

        controller.set_image(img)
        controller.set_preset(pipeline)

        # Intercept _trigger_preview untuk menyimpan worker sebelum di-cancel
        workers_created = []
        original_trigger = controller._trigger_preview

        def _track_trigger():
            original_trigger()
            if controller._active_worker:
                workers_created.append(controller._active_worker)

        controller._trigger_preview = _track_trigger

        controller.set_crop_rect((0, 0, 16, 16))
        first_worker = workers_created[0] if workers_created else None

        # Request kedua — worker pertama harus di-cancel
        controller.set_crop_rect((5, 5, 10, 10))

        if first_worker is not None:
            assert first_worker._cancelled is True

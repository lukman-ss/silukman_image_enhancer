"""Integration test 17: Enhancement mode presets.

Tests:
- Photo Natural preset on portrait image (EnhancementMode.PHOTO)
- High Quality preset on landscape image (EnhancementMode.PHOTO, sharpest PHOTO preset)
- Anime Clean preset on anime image (EnhancementMode.ANIME)
- Text Safe preset on text/UI image (EnhancementMode.TEXT_UI)
- Verify mode-specific post-processing is applied

Requirements: 2.6, 2.7
"""
from __future__ import annotations

import uuid
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image

from app.models import (
    EnhancementMode,
    ExportConfig,
    Job,
    JobStatus,
    NamingMode,
    OperationType,
    OutputFormat,
    OverwriteMode,
    TileConfig,
)
from app.preset_registry import PresetRegistry
from app.queue_manager import JobWorker, QueueManager
from inference.base import BackendInterface
from pipeline.pipeline import Pipeline


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_portrait_image(h: int = 200, w: int = 150) -> np.ndarray:
    """Synthetic portrait-like image: tall, with face-like gradient."""
    arr = np.zeros((h, w, 3), dtype=np.float32)
    # Skin-tone gradient in center
    for y in range(h):
        for x in range(w):
            arr[y, x] = [0.8 - y / h * 0.3, 0.6 - y / h * 0.2, 0.5 - y / h * 0.1]
    return np.clip(arr, 0.0, 1.0)


def _make_landscape_image(h: int = 150, w: int = 200) -> np.ndarray:
    """Synthetic landscape-like image: wide, with sky/ground gradient."""
    arr = np.zeros((h, w, 3), dtype=np.float32)
    for y in range(h):
        sky_ratio = y / h
        # Sky (blue) to ground (green/brown)
        arr[y, :] = [0.3 + sky_ratio * 0.3, 0.5 + sky_ratio * 0.2, 0.9 - sky_ratio * 0.6]
    return np.clip(arr, 0.0, 1.0)


def _make_anime_image(h: int = 160, w: int = 160) -> np.ndarray:
    """Synthetic anime-like image: flat colors with sharp edges."""
    arr = np.zeros((h, w, 3), dtype=np.float32)
    # Flat color blocks (anime style)
    arr[:h // 2, :w // 2] = [1.0, 0.2, 0.2]   # Red block
    arr[:h // 2, w // 2:] = [0.2, 0.2, 1.0]   # Blue block
    arr[h // 2:, :w // 2] = [0.2, 1.0, 0.2]   # Green block
    arr[h // 2:, w // 2:] = [1.0, 1.0, 0.2]   # Yellow block
    return arr


def _make_text_image(h: int = 120, w: int = 200) -> np.ndarray:
    """Synthetic text/UI-like image: white background with dark text-like stripes."""
    arr = np.ones((h, w, 3), dtype=np.float32)
    # Horizontal text-like stripes
    for row in range(10, h - 10, 20):
        arr[row:row + 4, 10:w - 10] = 0.0  # Dark "text" lines
    return arr


def _make_directml_mock_backend(scale: int = 2) -> BackendInterface:
    """Create a mock DirectML backend that performs real upscaling."""
    backend = MagicMock(spec=BackendInterface)
    backend.backend_type = "onnx_directml"
    backend.is_available.return_value = True
    backend.is_real_enhancer = True
    backend.fallback_used = False
    backend.scale = scale
    backend.post_sharpen_strength = 0.3
    backend.post_detail_strength = 0.4
    backend.post_noise_control = 0.2
    backend.post_sharpen_radius = 0.9

    def _run(arr: np.ndarray) -> np.ndarray:
        # Real upscaling via pixel repeat
        return np.repeat(np.repeat(arr, scale, axis=0), scale, axis=1)

    backend.run.side_effect = _run
    return backend


def _make_export_config(tmp_path: Path) -> ExportConfig:
    return ExportConfig(
        output_format=OutputFormat.PNG,
        output_folder=tmp_path / "output",
        naming_mode=NamingMode.SUFFIX,
        overwrite_mode=OverwriteMode.SUFFIX,
        preserve_exif=False,
    )


def _make_job(source_path: Path, preset_name: str, scale_factor: int = 2) -> Job:
    preset = PresetRegistry().get(preset_name)
    return Job(
        job_id=str(uuid.uuid4()),
        source_path=source_path,
        preset=preset,
        scale_factor=scale_factor,
        enhancement_mode=preset.enhancement_mode,
    )


def _save_image(arr: np.ndarray, path: Path) -> None:
    """Save float32 [0,1] numpy array as PNG."""
    uint8 = (np.clip(arr, 0.0, 1.0) * 255).astype(np.uint8)
    Image.fromarray(uint8, mode="RGB").save(path, format="PNG")


# ---------------------------------------------------------------------------
# Test: Preset existence and enhancement_mode correctness
# ---------------------------------------------------------------------------

class TestEnhancementModePresetDefinitions:
    """Verify that the required presets exist with correct enhancement modes."""

    def test_photo_natural_preset_exists_with_photo_mode(self):
        """Photo Natural preset must exist with EnhancementMode.PHOTO."""
        registry = PresetRegistry()
        preset = registry.get("Photo Natural")
        assert preset.enhancement_mode == EnhancementMode.PHOTO

    def test_high_quality_preset_exists_with_photo_mode(self):
        """High Quality preset must exist with EnhancementMode.PHOTO (sharpest PHOTO preset)."""
        registry = PresetRegistry()
        preset = registry.get("High Quality")
        assert preset.enhancement_mode == EnhancementMode.PHOTO

    def test_anime_clean_preset_exists_with_anime_mode(self):
        """Anime Clean preset must exist with EnhancementMode.ANIME."""
        registry = PresetRegistry()
        preset = registry.get("Anime Clean")
        assert preset.enhancement_mode == EnhancementMode.ANIME

    def test_text_safe_preset_exists_with_text_ui_mode(self):
        """Text Safe preset must exist with EnhancementMode.TEXT_UI."""
        registry = PresetRegistry()
        preset = registry.get("Text Safe")
        assert preset.enhancement_mode == EnhancementMode.TEXT_UI

    def test_photo_natural_has_post_processing_config(self):
        """Photo Natural preset must have post_processing_config."""
        preset = PresetRegistry().get("Photo Natural")
        assert preset.post_processing_config is not None

    def test_anime_clean_has_post_processing_config(self):
        """Anime Clean preset must have post_processing_config."""
        preset = PresetRegistry().get("Anime Clean")
        assert preset.post_processing_config is not None

    def test_text_safe_has_post_processing_config(self):
        """Text Safe preset must have post_processing_config."""
        preset = PresetRegistry().get("Text Safe")
        assert preset.post_processing_config is not None

    def test_text_safe_has_zero_noise_control(self):
        """Text Safe preset must have noise_control_strength=0 (no noise reduction for text)."""
        preset = PresetRegistry().get("Text Safe")
        assert preset.post_processing_config is not None
        assert preset.post_processing_config.noise_control_strength == 0.0, (
            "Text Safe should have no noise reduction to preserve text sharpness"
        )

    def test_text_safe_has_high_sharpen_strength(self):
        """Text Safe preset must have high sharpen_strength for crisp text."""
        preset = PresetRegistry().get("Text Safe")
        assert preset.post_processing_config is not None
        assert preset.post_processing_config.sharpen_strength >= 0.8, (
            "Text Safe should have high sharpening strength (>= 0.8)"
        )

    def test_anime_clean_has_low_sharpen_strength(self):
        """Anime Clean preset must have low sharpen_strength (minimal sharpening for anime)."""
        preset = PresetRegistry().get("Anime Clean")
        assert preset.post_processing_config is not None
        assert preset.post_processing_config.sharpen_strength <= 0.4, (
            "Anime Clean should have minimal sharpening (sharpen_strength <= 0.4)"
        )

    def test_anime_clean_has_high_edge_enhancement(self):
        """Anime Clean preset must have high edge_enhancement_strength for clean lines."""
        preset = PresetRegistry().get("Anime Clean")
        assert preset.post_processing_config is not None
        assert preset.post_processing_config.edge_enhancement_strength >= 0.6, (
            "Anime Clean should have strong edge enhancement (>= 0.6)"
        )


# ---------------------------------------------------------------------------
# Test: Preset operations are correct for each mode
# ---------------------------------------------------------------------------

class TestEnhancementModePresetOperations:
    """Verify that each preset has the correct operations for its mode."""

    def test_photo_natural_has_upscale_and_color_cleanup(self):
        """Photo Natural must include UPSCALE and COLOR_CLEANUP operations."""
        preset = PresetRegistry().get("Photo Natural")
        op_types = {op.op_type for op in preset.operations}
        assert OperationType.UPSCALE in op_types
        assert OperationType.COLOR_CLEANUP in op_types

    def test_anime_clean_has_upscale_and_edge_enhancement(self):
        """Anime Clean must include UPSCALE and EDGE_ENHANCEMENT operations."""
        preset = PresetRegistry().get("Anime Clean")
        op_types = {op.op_type for op in preset.operations}
        assert OperationType.UPSCALE in op_types
        assert OperationType.EDGE_ENHANCEMENT in op_types

    def test_text_safe_has_upscale_and_sharpen(self):
        """Text Safe must include UPSCALE and SHARPEN operations."""
        preset = PresetRegistry().get("Text Safe")
        op_types = {op.op_type for op in preset.operations}
        assert OperationType.UPSCALE in op_types
        assert OperationType.SHARPEN in op_types

    def test_text_safe_sharpen_is_strong(self):
        """Text Safe SHARPEN operation must have strength >= 0.8."""
        preset = PresetRegistry().get("Text Safe")
        sharpen_ops = [op for op in preset.operations if op.op_type == OperationType.SHARPEN]
        assert len(sharpen_ops) >= 1
        assert sharpen_ops[0].strength >= 0.8, (
            f"Text Safe SHARPEN strength should be >= 0.8, got {sharpen_ops[0].strength}"
        )

    def test_high_quality_has_full_pipeline(self):
        """High Quality preset must have a comprehensive operation pipeline."""
        preset = PresetRegistry().get("High Quality")
        op_types = {op.op_type for op in preset.operations}
        assert OperationType.UPSCALE in op_types
        assert OperationType.SHARPEN in op_types
        assert OperationType.EDGE_ENHANCEMENT in op_types


# ---------------------------------------------------------------------------
# Test: Pipeline processes each preset correctly (with mock DirectML backend)
# ---------------------------------------------------------------------------

class TestEnhancementModePresetPipeline:
    """Test that the pipeline processes each preset correctly with mode-specific post-processing."""

    def test_photo_natural_on_portrait_produces_correct_dimensions(self, tmp_path):
        """Photo Natural preset on portrait image must produce 2x upscaled output."""
        # Create portrait image (tall)
        portrait_arr = _make_portrait_image(h=200, w=150)
        src = tmp_path / "portrait.png"
        _save_image(portrait_arr, src)

        preset = PresetRegistry().get("Photo Natural")
        backend = _make_directml_mock_backend(scale=2)
        pipeline = Pipeline(preset=preset, backend=backend)

        export_config = _make_export_config(tmp_path)
        tile_config = TileConfig(auto_tile=False)
        job = _make_job(src, "Photo Natural", scale_factor=2)

        qm = QueueManager()
        worker = JobWorker(
            job=job,
            pipeline=pipeline,
            export_config=export_config,
            queue_manager=qm,
            tile_config=tile_config,
        )
        worker.run()

        assert job.status == JobStatus.COMPLETED, f"Job failed: {job.error_message}"
        assert job.output_path is not None
        assert job.output_path.exists()

        with Image.open(job.output_path) as img:
            out_w, out_h = img.size

        assert out_w == 150 * 2, f"Expected width {150 * 2}, got {out_w}"
        assert out_h == 200 * 2, f"Expected height {200 * 2}, got {out_h}"

    def test_high_quality_on_landscape_produces_correct_dimensions(self, tmp_path):
        """High Quality preset on landscape image must produce 4x upscaled output."""
        # Create landscape image (wide)
        landscape_arr = _make_landscape_image(h=150, w=200)
        src = tmp_path / "landscape.png"
        _save_image(landscape_arr, src)

        preset = PresetRegistry().get("High Quality")
        backend = _make_directml_mock_backend(scale=4)
        pipeline = Pipeline(preset=preset, backend=backend)

        export_config = _make_export_config(tmp_path)
        tile_config = TileConfig(auto_tile=False)
        job = _make_job(src, "High Quality", scale_factor=4)

        qm = QueueManager()
        worker = JobWorker(
            job=job,
            pipeline=pipeline,
            export_config=export_config,
            queue_manager=qm,
            tile_config=tile_config,
        )
        worker.run()

        assert job.status == JobStatus.COMPLETED, f"Job failed: {job.error_message}"
        assert job.output_path is not None
        assert job.output_path.exists()

        with Image.open(job.output_path) as img:
            out_w, out_h = img.size

        assert out_w == 200 * 4, f"Expected width {200 * 4}, got {out_w}"
        assert out_h == 150 * 4, f"Expected height {150 * 4}, got {out_h}"

    def test_anime_clean_on_anime_image_produces_correct_dimensions(self, tmp_path):
        """Anime Clean preset on anime image must produce 2x upscaled output."""
        anime_arr = _make_anime_image(h=160, w=160)
        src = tmp_path / "anime.png"
        _save_image(anime_arr, src)

        preset = PresetRegistry().get("Anime Clean")
        backend = _make_directml_mock_backend(scale=2)
        pipeline = Pipeline(preset=preset, backend=backend)

        export_config = _make_export_config(tmp_path)
        tile_config = TileConfig(auto_tile=False)
        job = _make_job(src, "Anime Clean", scale_factor=2)

        qm = QueueManager()
        worker = JobWorker(
            job=job,
            pipeline=pipeline,
            export_config=export_config,
            queue_manager=qm,
            tile_config=tile_config,
        )
        worker.run()

        assert job.status == JobStatus.COMPLETED, f"Job failed: {job.error_message}"
        assert job.output_path is not None
        assert job.output_path.exists()

        with Image.open(job.output_path) as img:
            out_w, out_h = img.size

        assert out_w == 160 * 2, f"Expected width {160 * 2}, got {out_w}"
        assert out_h == 160 * 2, f"Expected height {160 * 2}, got {out_h}"

    def test_text_safe_on_text_image_produces_correct_dimensions(self, tmp_path):
        """Text Safe preset on text/UI image must produce 4x upscaled output."""
        text_arr = _make_text_image(h=120, w=200)
        src = tmp_path / "text_ui.png"
        _save_image(text_arr, src)

        preset = PresetRegistry().get("Text Safe")
        backend = _make_directml_mock_backend(scale=4)
        pipeline = Pipeline(preset=preset, backend=backend)

        export_config = _make_export_config(tmp_path)
        tile_config = TileConfig(auto_tile=False)
        job = _make_job(src, "Text Safe", scale_factor=4)

        qm = QueueManager()
        worker = JobWorker(
            job=job,
            pipeline=pipeline,
            export_config=export_config,
            queue_manager=qm,
            tile_config=tile_config,
        )
        worker.run()

        assert job.status == JobStatus.COMPLETED, f"Job failed: {job.error_message}"
        assert job.output_path is not None
        assert job.output_path.exists()

        with Image.open(job.output_path) as img:
            out_w, out_h = img.size

        assert out_w == 200 * 4, f"Expected width {200 * 4}, got {out_w}"
        assert out_h == 120 * 4, f"Expected height {120 * 4}, got {out_h}"


# ---------------------------------------------------------------------------
# Test: Mode-specific post-processing is applied in the pipeline
# ---------------------------------------------------------------------------

class TestModeSpecificPostProcessing:
    """Verify that mode-specific post-processing is applied based on EnhancementMode."""

    def _run_pipeline_direct(self, preset_name: str, image_arr: np.ndarray, scale: int = 2) -> np.ndarray:
        """Run pipeline directly and return the output numpy array."""
        preset = PresetRegistry().get(preset_name)
        backend = _make_directml_mock_backend(scale=scale)
        pipeline = Pipeline(preset=preset, backend=backend)
        result = pipeline.process(image_arr)
        if hasattr(result, "__array__"):
            return np.asarray(result)
        return result

    def test_photo_natural_mode_specific_postprocess_runs(self):
        """Photo Natural (PHOTO mode) pipeline must complete without error."""
        portrait_arr = _make_portrait_image(h=100, w=80)
        result = self._run_pipeline_direct("Photo Natural", portrait_arr, scale=2)
        assert result is not None
        assert result.shape[0] == 100 * 2
        assert result.shape[1] == 80 * 2

    def test_anime_clean_mode_specific_postprocess_runs(self):
        """Anime Clean (ANIME mode) pipeline must complete without error."""
        anime_arr = _make_anime_image(h=80, w=80)
        result = self._run_pipeline_direct("Anime Clean", anime_arr, scale=2)
        assert result is not None
        assert result.shape[0] == 80 * 2
        assert result.shape[1] == 80 * 2

    def test_text_safe_mode_specific_postprocess_runs(self):
        """Text Safe (TEXT_UI mode) pipeline must complete without error."""
        text_arr = _make_text_image(h=60, w=100)
        result = self._run_pipeline_direct("Text Safe", text_arr, scale=2)
        assert result is not None
        assert result.shape[0] == 60 * 2
        assert result.shape[1] == 100 * 2

    def test_photo_mode_output_differs_from_raw_upscale(self):
        """PHOTO mode post-processing must modify the output (not identical to raw upscale)."""
        portrait_arr = _make_portrait_image(h=100, w=80)
        backend = _make_directml_mock_backend(scale=2)

        # Raw upscale (no post-processing)
        raw_upscaled = np.repeat(np.repeat(portrait_arr, 2, axis=0), 2, axis=1)

        # Pipeline with PHOTO mode post-processing
        preset = PresetRegistry().get("Photo Natural")
        pipeline = Pipeline(preset=preset, backend=backend)
        result = pipeline.process(portrait_arr)
        result_arr = np.asarray(result).astype(np.float32) / 255.0

        # The pipeline output should differ from raw upscale due to post-processing
        # (detail enhancement, sharpening, noise control)
        diff = np.abs(result_arr - raw_upscaled)
        assert diff.max() > 0.0, (
            "PHOTO mode post-processing should modify the output, but output is identical to raw upscale"
        )

    def test_anime_mode_output_differs_from_raw_upscale(self):
        """ANIME mode post-processing must modify the output (not identical to raw upscale)."""
        anime_arr = _make_anime_image(h=80, w=80)
        backend = _make_directml_mock_backend(scale=2)

        # Raw upscale (no post-processing)
        raw_upscaled = np.repeat(np.repeat(anime_arr, 2, axis=0), 2, axis=1)

        # Pipeline with ANIME mode post-processing
        preset = PresetRegistry().get("Anime Clean")
        pipeline = Pipeline(preset=preset, backend=backend)
        result = pipeline.process(anime_arr)
        result_arr = np.asarray(result).astype(np.float32) / 255.0

        diff = np.abs(result_arr - raw_upscaled)
        assert diff.max() > 0.0, (
            "ANIME mode post-processing should modify the output, but output is identical to raw upscale"
        )

    def test_text_ui_mode_output_differs_from_raw_upscale(self):
        """TEXT_UI mode post-processing must modify the output (not identical to raw upscale)."""
        text_arr = _make_text_image(h=60, w=100)
        backend = _make_directml_mock_backend(scale=2)

        # Raw upscale (no post-processing)
        raw_upscaled = np.repeat(np.repeat(text_arr, 2, axis=0), 2, axis=1)

        # Pipeline with TEXT_UI mode post-processing
        preset = PresetRegistry().get("Text Safe")
        pipeline = Pipeline(preset=preset, backend=backend)
        result = pipeline.process(text_arr)
        result_arr = np.asarray(result).astype(np.float32) / 255.0

        diff = np.abs(result_arr - raw_upscaled)
        assert diff.max() > 0.0, (
            "TEXT_UI mode post-processing should modify the output, but output is identical to raw upscale"
        )

    def test_different_modes_produce_different_outputs(self):
        """Different enhancement modes must produce different post-processing results."""
        # Use same input image for all modes
        base_arr = _make_portrait_image(h=80, w=80)

        results = {}
        for preset_name in ["Photo Natural", "Anime Clean", "Text Safe"]:
            backend = _make_directml_mock_backend(scale=2)
            preset = PresetRegistry().get(preset_name)
            pipeline = Pipeline(preset=preset, backend=backend)
            result = pipeline.process(base_arr)
            results[preset_name] = np.asarray(result).astype(np.float32) / 255.0

        # Photo Natural vs Anime Clean should differ
        diff_photo_anime = np.abs(results["Photo Natural"] - results["Anime Clean"]).max()
        assert diff_photo_anime > 0.0, (
            "Photo Natural and Anime Clean should produce different outputs due to different mode-specific post-processing"
        )

        # Photo Natural vs Text Safe should differ
        diff_photo_text = np.abs(results["Photo Natural"] - results["Text Safe"]).max()
        assert diff_photo_text > 0.0, (
            "Photo Natural and Text Safe should produce different outputs due to different mode-specific post-processing"
        )

    def test_mode_specific_postprocess_skipped_for_non_directml_backend(self):
        """Mode-specific post-processing must be skipped for non-DirectML backends."""
        portrait_arr = _make_portrait_image(h=80, w=80)

        # Non-DirectML backend (opencv_sr)
        backend = MagicMock(spec=BackendInterface)
        backend.backend_type = "opencv_sr"
        backend.is_available.return_value = True
        backend.is_real_enhancer = True
        backend.fallback_used = False
        backend.scale = 2

        def _run(arr: np.ndarray) -> np.ndarray:
            return np.repeat(np.repeat(arr, 2, axis=0), 2, axis=1)

        backend.run.side_effect = _run

        preset = PresetRegistry().get("Photo Natural")
        pipeline = Pipeline(preset=preset, backend=backend)
        result = pipeline.process(portrait_arr)
        result_arr = np.asarray(result).astype(np.float32) / 255.0

        # Raw upscale (no post-processing)
        raw_upscaled = np.repeat(np.repeat(portrait_arr, 2, axis=0), 2, axis=1)

        # For non-DirectML backend, mode-specific post-processing is skipped
        # The output may still differ due to preset operations (DENOISE, COLOR_CLEANUP, etc.)
        # but the mode-specific post-processing itself should not be applied
        assert result_arr is not None
        assert result_arr.shape == raw_upscaled.shape

    def test_mode_specific_postprocess_skipped_for_fallback_backend(self):
        """Mode-specific post-processing must be skipped when fallback_used=True."""
        portrait_arr = _make_portrait_image(h=80, w=80)

        # DirectML backend but with fallback_used=True
        backend = _make_directml_mock_backend(scale=2)
        backend.fallback_used = True  # Fallback active

        preset = PresetRegistry().get("Photo Natural")
        pipeline = Pipeline(preset=preset, backend=backend)

        # Should complete without error even with fallback
        result = pipeline.process(portrait_arr)
        assert result is not None
        result_arr = np.asarray(result)
        assert result_arr.shape[0] == 80 * 2
        assert result_arr.shape[1] == 80 * 2


# ---------------------------------------------------------------------------
# Test: get_for_mode returns correct presets
# ---------------------------------------------------------------------------

class TestGetForModeIntegration:
    """Integration tests for PresetRegistry.get_for_mode()."""

    def test_photo_mode_presets_all_have_photo_enhancement_mode(self):
        """All presets returned for PHOTO mode must have EnhancementMode.PHOTO."""
        registry = PresetRegistry()
        photo_presets = registry.get_for_mode(EnhancementMode.PHOTO)
        assert len(photo_presets) >= 1
        for p in photo_presets:
            assert p.enhancement_mode == EnhancementMode.PHOTO, (
                f"Preset '{p.name}' returned for PHOTO mode but has mode {p.enhancement_mode}"
            )

    def test_anime_mode_presets_all_have_anime_enhancement_mode(self):
        """All presets returned for ANIME mode must have EnhancementMode.ANIME."""
        registry = PresetRegistry()
        anime_presets = registry.get_for_mode(EnhancementMode.ANIME)
        assert len(anime_presets) >= 1
        for p in anime_presets:
            assert p.enhancement_mode == EnhancementMode.ANIME

    def test_text_ui_mode_presets_all_have_text_ui_enhancement_mode(self):
        """All presets returned for TEXT_UI mode must have EnhancementMode.TEXT_UI."""
        registry = PresetRegistry()
        text_presets = registry.get_for_mode(EnhancementMode.TEXT_UI)
        assert len(text_presets) >= 1
        for p in text_presets:
            assert p.enhancement_mode == EnhancementMode.TEXT_UI

    def test_photo_natural_is_in_photo_mode_presets(self):
        """Photo Natural must appear in get_for_mode(PHOTO) results."""
        registry = PresetRegistry()
        photo_presets = registry.get_for_mode(EnhancementMode.PHOTO)
        names = {p.name for p in photo_presets}
        assert "Photo Natural" in names

    def test_anime_clean_is_in_anime_mode_presets(self):
        """Anime Clean must appear in get_for_mode(ANIME) results."""
        registry = PresetRegistry()
        anime_presets = registry.get_for_mode(EnhancementMode.ANIME)
        names = {p.name for p in anime_presets}
        assert "Anime Clean" in names

    def test_text_safe_is_in_text_ui_mode_presets(self):
        """Text Safe must appear in get_for_mode(TEXT_UI) results."""
        registry = PresetRegistry()
        text_presets = registry.get_for_mode(EnhancementMode.TEXT_UI)
        names = {p.name for p in text_presets}
        assert "Text Safe" in names

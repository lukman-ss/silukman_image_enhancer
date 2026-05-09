"""Integration test 15.3: Mock GPU failure → fallback ke OPENCV_SR.

Validates:
- Requirements 18.5: GPU failure melakukan fallback ke CPU dengan benar
- Requirements 2.4, 2.5: Backend fallback chain works correctly
- Task 4.6: GPU failure → log → notify → switch ke CPU, retry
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
    OutputFormat,
    OverwriteMode,
    TileConfig,
)
from app.preset_registry import PresetRegistry
from app.queue_manager import JobWorker, QueueManager
from inference.base import BackendInterface
from inference.opencv_sr import OpenCVSRBackend
from pipeline.pipeline import Pipeline


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_jpeg(path: Path, h: int = 64, w: int = 64) -> Path:
    """Create a test JPEG file with random content."""
    arr = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
    Image.fromarray(arr).save(path, format="JPEG")
    return path


def _make_failing_gpu_backend() -> BackendInterface:
    """Create a mock GPU backend that always fails."""
    backend = MagicMock(spec=BackendInterface)
    backend.backend_type = "pytorch_cuda"
    backend.is_available.return_value = True
    backend.run.side_effect = RuntimeError("CUDA out of memory")
    return backend


def _make_cpu_backend(scale: int = 2) -> BackendInterface:
    """Create a mock CPU backend for testing."""
    backend = MagicMock(spec=BackendInterface)
    backend.backend_type = "onnx_cpu"
    backend.is_available.return_value = True

    def _run(arr: np.ndarray) -> np.ndarray:
        return np.repeat(np.repeat(arr, scale, axis=0), scale, axis=1)

    backend.run.side_effect = _run
    return backend


def _make_export_config(tmp_path: Path) -> ExportConfig:
    """Create export config for PNG output."""
    return ExportConfig(
        output_format=OutputFormat.PNG,
        output_folder=tmp_path / "output",
        naming_mode=NamingMode.SUFFIX,
        overwrite_mode=OverwriteMode.SUFFIX,
        preserve_exif=False,
    )


def _make_job(source_path: Path, preset_name: str = "Fast Upscale") -> Job:
    """Create a Job instance with the given preset."""
    preset = PresetRegistry().get(preset_name)
    return Job(
        job_id=str(uuid.uuid4()),
        source_path=source_path,
        preset=preset,
        scale_factor=2,
        enhancement_mode=EnhancementMode.PHOTO,
    )


# ---------------------------------------------------------------------------
# Test 15.3: Backend fallback from GPU to CPU
# ---------------------------------------------------------------------------

class TestBackendFallback:
    """Integration test: mock GPU failure → fallback ke CPU backend."""

    def test_gpu_failure_fallback_to_cpu_completes_job(self, tmp_path: Path):
        """Test that GPU failure triggers fallback to CPU and job completes."""
        src = _make_jpeg(tmp_path / "input.jpg")
        gpu_backend = _make_failing_gpu_backend()
        cpu_backend = _make_cpu_backend(scale=2)

        preset = PresetRegistry().get("Fast Upscale")
        gpu_pipeline = Pipeline(preset=preset, backend=gpu_backend)
        cpu_pipeline = Pipeline(preset=preset, backend=cpu_backend)
        export_config = _make_export_config(tmp_path)
        tile_config = TileConfig(auto_tile=False)

        job = _make_job(src)
        qm = QueueManager()
        worker = JobWorker(
            job=job,
            pipeline=gpu_pipeline,
            export_config=export_config,
            queue_manager=qm,
            tile_config=tile_config,
            cpu_pipeline=cpu_pipeline,
        )
        worker.run()

        # Job should complete successfully via CPU fallback
        assert job.status == JobStatus.COMPLETED
        assert job.output_path is not None
        assert job.output_path.exists()

    def test_gpu_failure_emits_backend_fallback_signal(self, tmp_path: Path):
        """Test that GPU failure emits backend_fallback signal."""
        src = _make_jpeg(tmp_path / "input.jpg")
        gpu_backend = _make_failing_gpu_backend()
        cpu_backend = _make_cpu_backend(scale=2)

        preset = PresetRegistry().get("Fast Upscale")
        gpu_pipeline = Pipeline(preset=preset, backend=gpu_backend)
        cpu_pipeline = Pipeline(preset=preset, backend=cpu_backend)
        export_config = _make_export_config(tmp_path)
        tile_config = TileConfig(auto_tile=False)

        fallback_events: list[tuple[str, str]] = []

        job = _make_job(src)
        qm = QueueManager()
        qm.backend_fallback.connect(
            lambda orig, fb: fallback_events.append((orig, fb))
        )

        worker = JobWorker(
            job=job,
            pipeline=gpu_pipeline,
            export_config=export_config,
            queue_manager=qm,
            tile_config=tile_config,
            cpu_pipeline=cpu_pipeline,
        )
        worker.run()

        # Check that fallback signal was emitted
        assert len(fallback_events) == 1
        orig, fb = fallback_events[0]
        assert "cuda" in orig.lower() or "pytorch" in orig.lower()
        assert "cpu" in fb.lower()

    def test_gpu_failure_cpu_backend_run_called(self, tmp_path: Path):
        """Test that CPU backend.run() is called after GPU failure."""
        src = _make_jpeg(tmp_path / "input.jpg")
        gpu_backend = _make_failing_gpu_backend()
        cpu_backend = _make_cpu_backend(scale=2)

        preset = PresetRegistry().get("Fast Upscale")
        gpu_pipeline = Pipeline(preset=preset, backend=gpu_backend)
        cpu_pipeline = Pipeline(preset=preset, backend=cpu_backend)
        export_config = _make_export_config(tmp_path)
        tile_config = TileConfig(auto_tile=False)

        job = _make_job(src)
        qm = QueueManager()
        worker = JobWorker(
            job=job,
            pipeline=gpu_pipeline,
            export_config=export_config,
            queue_manager=qm,
            tile_config=tile_config,
            cpu_pipeline=cpu_pipeline,
        )
        worker.run()

        # CPU backend should have been called
        cpu_backend.run.assert_called()

    def test_no_cpu_fallback_marks_job_failed(self, tmp_path: Path):
        """Test that job fails when cpu_pipeline is None and GPU fails."""
        src = _make_jpeg(tmp_path / "input.jpg")
        gpu_backend = _make_failing_gpu_backend()

        preset = PresetRegistry().get("Fast Upscale")
        gpu_pipeline = Pipeline(preset=preset, backend=gpu_backend)
        export_config = _make_export_config(tmp_path)
        tile_config = TileConfig(auto_tile=False)

        job = _make_job(src)
        qm = QueueManager()
        worker = JobWorker(
            job=job,
            pipeline=gpu_pipeline,
            export_config=export_config,
            queue_manager=qm,
            tile_config=tile_config,
            cpu_pipeline=None,  # No fallback
        )
        worker.run()

        # Job should fail without fallback
        assert job.status == JobStatus.FAILED
        assert job.error_message is not None

    def test_directml_failure_fallback_to_opencv_sr(self, tmp_path: Path):
        """Test that DirectML failure can fallback to OpenCV SR."""
        src = _make_jpeg(tmp_path / "input.jpg", h=32, w=48)
        
        # Mock DirectML backend that fails
        directml_backend = MagicMock(spec=BackendInterface)
        directml_backend.backend_type = "onnx_directml"
        directml_backend.is_available.return_value = True
        directml_backend.run.side_effect = RuntimeError("DirectML device not found")
        
        # Create real OpenCV SR backend as fallback
        opencv_backend = OpenCVSRBackend()
        if not opencv_backend.is_available():
            pytest.skip("OpenCV DNN Super Resolution not available")
        
        model_path = "models/edsr_x2.pb"
        if not Path(model_path).exists():
            pytest.skip(f"Model not found: {model_path}")
        
        opencv_backend.initialize(model_path, {"scale": 2, "algorithm": "edsr"})

        preset = PresetRegistry().get("Fast Upscale")
        directml_pipeline = Pipeline(preset=preset, backend=directml_backend)
        opencv_pipeline = Pipeline(preset=preset, backend=opencv_backend)
        export_config = _make_export_config(tmp_path)
        tile_config = TileConfig(auto_tile=False)

        job = _make_job(src)
        qm = QueueManager()
        worker = JobWorker(
            job=job,
            pipeline=directml_pipeline,
            export_config=export_config,
            queue_manager=qm,
            tile_config=tile_config,
            cpu_pipeline=opencv_pipeline,
        )
        worker.run()

        # Job should complete successfully via OpenCV SR fallback
        assert job.status == JobStatus.COMPLETED
        assert job.output_path is not None
        assert job.output_path.exists()
        
        # Verify output dimensions
        with Image.open(job.output_path) as out_img:
            assert out_img.size == (96, 64)  # 48x32 → 96x64 (scale 2)

    def test_cpu_backend_failure_no_further_fallback(self, tmp_path: Path):
        """Test that CPU backend failure has no further fallback."""
        src = _make_jpeg(tmp_path / "input.jpg")
        
        # Mock CPU backend that fails
        cpu_backend = MagicMock(spec=BackendInterface)
        cpu_backend.backend_type = "onnx_cpu"
        cpu_backend.is_available.return_value = True
        cpu_backend.run.side_effect = RuntimeError("CPU backend error")

        preset = PresetRegistry().get("Fast Upscale")
        cpu_pipeline = Pipeline(preset=preset, backend=cpu_backend)
        export_config = _make_export_config(tmp_path)
        tile_config = TileConfig(auto_tile=False)

        job = _make_job(src)
        qm = QueueManager()
        worker = JobWorker(
            job=job,
            pipeline=cpu_pipeline,
            export_config=export_config,
            queue_manager=qm,
            tile_config=tile_config,
            cpu_pipeline=None,  # No fallback for CPU
        )
        worker.run()

        # Job should fail
        assert job.status == JobStatus.FAILED
        assert job.error_message is not None

    def test_fallback_preserves_output_quality(self, tmp_path: Path):
        """Test that fallback to CPU produces valid output with correct dimensions."""
        src = _make_jpeg(tmp_path / "input.jpg", h=32, w=48)
        gpu_backend = _make_failing_gpu_backend()
        cpu_backend = _make_cpu_backend(scale=2)

        preset = PresetRegistry().get("Fast Upscale")
        gpu_pipeline = Pipeline(preset=preset, backend=gpu_backend)
        cpu_pipeline = Pipeline(preset=preset, backend=cpu_backend)
        export_config = _make_export_config(tmp_path)
        tile_config = TileConfig(auto_tile=False)

        job = _make_job(src)
        qm = QueueManager()
        worker = JobWorker(
            job=job,
            pipeline=gpu_pipeline,
            export_config=export_config,
            queue_manager=qm,
            tile_config=tile_config,
            cpu_pipeline=cpu_pipeline,
        )
        worker.run()

        # Verify output exists and has correct dimensions
        assert job.status == JobStatus.COMPLETED
        assert job.output_path is not None
        
        with Image.open(job.output_path) as out_img:
            # Input: 48x32 (w, h), scale 2 → output: 96x64 (w, h)
            assert out_img.size == (96, 64)
            # Verify it's a valid image (can be read)
            assert out_img.mode in ("RGB", "RGBA")

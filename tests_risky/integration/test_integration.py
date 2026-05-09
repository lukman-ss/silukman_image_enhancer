"""Integration tests — tasks 9.6, 9.7, 9.8."""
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
from pipeline.pipeline import Pipeline


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_jpeg(path: Path, h: int = 64, w: int = 64) -> Path:
    arr = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
    Image.fromarray(arr).save(path, format="JPEG")
    return path


def _make_corrupt_file(path: Path) -> Path:
    path.write_bytes(b"\x00\xFF\xFE garbage not an image")
    return path


def _make_cpu_backend(scale: int = 2) -> BackendInterface:
    backend = MagicMock(spec=BackendInterface)
    backend.backend_type = "onnx_cpu"
    backend.is_available.return_value = True

    def _run(arr: np.ndarray) -> np.ndarray:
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


def _make_job(source_path: Path, preset_name: str = "Fast Upscale") -> Job:
    preset = PresetRegistry().get(preset_name)
    return Job(
        job_id=str(uuid.uuid4()),
        source_path=source_path,
        preset=preset,
        scale_factor=2,
        enhancement_mode=EnhancementMode.PHOTO,
    )


def _run_batch_and_wait(qm: QueueManager, jobs: list[Job], **kwargs) -> None:
    """
    Run start_batch and wait until all jobs reach a terminal state.

    Works with both the synchronous stub QThreadPool (no PySide6) and
    the real async QThreadPool (when PySide6 is installed).
    """
    qm.start_batch(**kwargs)

    # When PySide6 is available, use QThreadPool.waitForDone() to block until
    # all submitted workers have finished.
    try:
        from PySide6.QtCore import QThreadPool as _RealQThreadPool
        _RealQThreadPool.globalInstance().waitForDone(10_000)  # 10 second timeout
    except ImportError:
        pass  # Stub QThreadPool runs synchronously — already done


# ---------------------------------------------------------------------------
# Task 9.6 — End-to-end single job: JPEG → ONNX CPU mock → output file
# ---------------------------------------------------------------------------

class TestEndToEndSingleJob:
    def test_single_job_produces_output_file(self, tmp_path: Path):
        src = _make_jpeg(tmp_path / "input.jpg")
        backend = _make_cpu_backend(scale=2)
        preset = PresetRegistry().get("Fast Upscale")
        pipeline = Pipeline(preset=preset, backend=backend)
        export_config = _make_export_config(tmp_path)
        tile_config = TileConfig(auto_tile=False)

        job = _make_job(src)
        qm = QueueManager()
        worker = JobWorker(
            job=job,
            pipeline=pipeline,
            export_config=export_config,
            queue_manager=qm,
            tile_config=tile_config,
        )
        worker.run()

        assert job.status == JobStatus.COMPLETED
        assert job.output_path is not None
        assert job.output_path.exists()

    def test_single_job_output_has_correct_dimensions(self, tmp_path: Path):
        """Output should be 2x the input dimensions (scale=2)."""
        src = _make_jpeg(tmp_path / "input.jpg", h=32, w=48)
        backend = _make_cpu_backend(scale=2)
        preset = PresetRegistry().get("Fast Upscale")
        pipeline = Pipeline(preset=preset, backend=backend)
        export_config = _make_export_config(tmp_path)
        tile_config = TileConfig(auto_tile=False)

        job = _make_job(src)
        qm = QueueManager()
        worker = JobWorker(
            job=job,
            pipeline=pipeline,
            export_config=export_config,
            queue_manager=qm,
            tile_config=tile_config,
        )
        worker.run()

        assert job.status == JobStatus.COMPLETED
        with Image.open(job.output_path) as out_img:
            assert out_img.size == (96, 64)  # (w*2, h*2)

    def test_single_job_backend_run_called(self, tmp_path: Path):
        src = _make_jpeg(tmp_path / "input.jpg")
        backend = _make_cpu_backend(scale=2)
        preset = PresetRegistry().get("Fast Upscale")
        pipeline = Pipeline(preset=preset, backend=backend)
        export_config = _make_export_config(tmp_path)
        tile_config = TileConfig(auto_tile=False)

        job = _make_job(src)
        qm = QueueManager()
        worker = JobWorker(
            job=job,
            pipeline=pipeline,
            export_config=export_config,
            queue_manager=qm,
            tile_config=tile_config,
        )
        worker.run()

        backend.run.assert_called()


# ---------------------------------------------------------------------------
# Task 9.7 — Batch with one corrupt file: 2 succeed, 1 fails, batch continues
# ---------------------------------------------------------------------------

class TestBatchWithCorruptFile:
    def test_two_succeed_one_fails(self, tmp_path: Path):
        src1 = _make_jpeg(tmp_path / "good1.jpg")
        src2 = _make_jpeg(tmp_path / "good2.jpg")
        src3 = _make_corrupt_file(tmp_path / "corrupt.jpg")

        backend = _make_cpu_backend(scale=2)
        preset = PresetRegistry().get("Fast Upscale")
        export_config = _make_export_config(tmp_path)
        tile_config = TileConfig(auto_tile=False)

        jobs = [_make_job(src1), _make_job(src2), _make_job(src3)]
        qm = QueueManager()
        for job in jobs:
            qm.add_job(job)

        def pipeline_factory(job: Job) -> Pipeline:
            return Pipeline(preset=preset, backend=backend)

        _run_batch_and_wait(
            qm,
            jobs,
            pipeline_factory=pipeline_factory,
            export_config=export_config,
            tile_config=tile_config,
        )

        statuses = [j.status for j in jobs]
        completed = statuses.count(JobStatus.COMPLETED)
        failed = statuses.count(JobStatus.FAILED)

        assert completed == 2, f"Expected 2 COMPLETED, got {completed}. Statuses: {statuses}"
        assert failed == 1, f"Expected 1 FAILED, got {failed}. Statuses: {statuses}"

    def test_batch_does_not_stop_after_failed_job(self, tmp_path: Path):
        """Corrupt file is first — remaining jobs must still complete."""
        src_corrupt = _make_corrupt_file(tmp_path / "corrupt.jpg")
        src_good1 = _make_jpeg(tmp_path / "good1.jpg")
        src_good2 = _make_jpeg(tmp_path / "good2.jpg")

        backend = _make_cpu_backend(scale=2)
        preset = PresetRegistry().get("Fast Upscale")
        export_config = _make_export_config(tmp_path)
        tile_config = TileConfig(auto_tile=False)

        jobs = [_make_job(src_corrupt), _make_job(src_good1), _make_job(src_good2)]
        qm = QueueManager()
        for job in jobs:
            qm.add_job(job)

        def pipeline_factory(job: Job) -> Pipeline:
            return Pipeline(preset=preset, backend=backend)

        _run_batch_and_wait(
            qm,
            jobs,
            pipeline_factory=pipeline_factory,
            export_config=export_config,
            tile_config=tile_config,
        )

        assert jobs[0].status == JobStatus.FAILED
        assert jobs[1].status == JobStatus.COMPLETED
        assert jobs[2].status == JobStatus.COMPLETED

    def test_failed_job_has_error_message(self, tmp_path: Path):
        src_corrupt = _make_corrupt_file(tmp_path / "corrupt.jpg")
        backend = _make_cpu_backend(scale=2)
        preset = PresetRegistry().get("Fast Upscale")
        export_config = _make_export_config(tmp_path)
        tile_config = TileConfig(auto_tile=False)

        job = _make_job(src_corrupt)
        qm = QueueManager()
        qm.add_job(job)

        def pipeline_factory(j: Job) -> Pipeline:
            return Pipeline(preset=preset, backend=backend)

        _run_batch_and_wait(
            qm,
            [job],
            pipeline_factory=pipeline_factory,
            export_config=export_config,
            tile_config=tile_config,
        )

        assert job.status == JobStatus.FAILED
        assert job.error_message is not None
        assert len(job.error_message) > 0


# ---------------------------------------------------------------------------
# Task 9.8 — GPU backend fallback to CPU with mock
# ---------------------------------------------------------------------------

class TestGpuFallbackToCpu:
    def _make_failing_gpu_backend(self) -> BackendInterface:
        backend = MagicMock(spec=BackendInterface)
        backend.backend_type = "pytorch_cuda"
        backend.is_available.return_value = True
        backend.run.side_effect = RuntimeError("CUDA out of memory")
        return backend

    def test_fallback_to_cpu_completes_job(self, tmp_path: Path):
        src = _make_jpeg(tmp_path / "input.jpg")
        gpu_backend = self._make_failing_gpu_backend()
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

        assert job.status == JobStatus.COMPLETED
        assert job.output_path is not None
        assert job.output_path.exists()

    def test_fallback_emits_backend_fallback_signal(self, tmp_path: Path):
        src = _make_jpeg(tmp_path / "input.jpg")
        gpu_backend = self._make_failing_gpu_backend()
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

        assert len(fallback_events) == 1
        orig, fb = fallback_events[0]
        assert "cuda" in orig.lower() or "pytorch" in orig.lower()
        assert "cpu" in fb.lower()

    def test_fallback_cpu_backend_run_called(self, tmp_path: Path):
        src = _make_jpeg(tmp_path / "input.jpg")
        gpu_backend = self._make_failing_gpu_backend()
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

        cpu_backend.run.assert_called()

    def test_no_cpu_fallback_marks_job_failed(self, tmp_path: Path):
        """When cpu_pipeline is None and GPU fails, job should be FAILED."""
        src = _make_jpeg(tmp_path / "input.jpg")
        gpu_backend = self._make_failing_gpu_backend()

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
            cpu_pipeline=None,
        )
        worker.run()

        assert job.status == JobStatus.FAILED

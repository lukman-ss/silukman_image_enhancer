"""Integration test 15.2: Batch dengan satu file corrupt tidak menghentikan batch.

Validates:
- Requirements 18.5: Batch job tidak berhenti karena satu file gagal
- Requirements 9.5: Single job failure tidak menghentikan batch
- Job error handling dan error_message population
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
from app.queue_manager import QueueManager
from inference.base import BackendInterface
from pipeline.pipeline import Pipeline


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_jpeg(path: Path, h: int = 64, w: int = 64) -> Path:
    """Create a test JPEG file with random content."""
    arr = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
    Image.fromarray(arr).save(path, format="JPEG")
    return path


def _make_corrupt_file(path: Path) -> Path:
    """Create a corrupt file that cannot be opened as an image."""
    path.write_bytes(b"\x00\xFF\xFE garbage not an image")
    return path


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
# Test 15.2: Batch resilience with corrupt file
# ---------------------------------------------------------------------------

class TestBatchResilience:
    """Integration test: batch dengan satu file corrupt tidak menghentikan batch."""

    def test_batch_with_one_corrupt_file_continues(self, tmp_path: Path):
        """Test that batch continues processing when one file is corrupt."""
        # Create 2 good files and 1 corrupt file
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

        # Check that 2 jobs completed and 1 failed
        statuses = [j.status for j in jobs]
        completed = statuses.count(JobStatus.COMPLETED)
        failed = statuses.count(JobStatus.FAILED)

        assert completed == 2, f"Expected 2 COMPLETED, got {completed}. Statuses: {statuses}"
        assert failed == 1, f"Expected 1 FAILED, got {failed}. Statuses: {statuses}"

    def test_corrupt_file_first_does_not_stop_batch(self, tmp_path: Path):
        """Test that corrupt file as first item doesn't stop remaining jobs."""
        # Corrupt file is first in the batch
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

        # First job should fail, remaining should complete
        assert jobs[0].status == JobStatus.FAILED
        assert jobs[1].status == JobStatus.COMPLETED
        assert jobs[2].status == JobStatus.COMPLETED

    def test_corrupt_file_middle_does_not_stop_batch(self, tmp_path: Path):
        """Test that corrupt file in the middle doesn't stop remaining jobs."""
        # Corrupt file is in the middle
        src_good1 = _make_jpeg(tmp_path / "good1.jpg")
        src_corrupt = _make_corrupt_file(tmp_path / "corrupt.jpg")
        src_good2 = _make_jpeg(tmp_path / "good2.jpg")

        backend = _make_cpu_backend(scale=2)
        preset = PresetRegistry().get("Fast Upscale")
        export_config = _make_export_config(tmp_path)
        tile_config = TileConfig(auto_tile=False)

        jobs = [_make_job(src_good1), _make_job(src_corrupt), _make_job(src_good2)]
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

        # First and last should complete, middle should fail
        assert jobs[0].status == JobStatus.COMPLETED
        assert jobs[1].status == JobStatus.FAILED
        assert jobs[2].status == JobStatus.COMPLETED

    def test_failed_job_has_error_message(self, tmp_path: Path):
        """Test that failed job has a non-empty error_message."""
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
        # Error message should mention the problem
        assert "gambar" in job.error_message.lower() or "image" in job.error_message.lower()

    def test_multiple_corrupt_files_do_not_stop_batch(self, tmp_path: Path):
        """Test that multiple corrupt files don't stop the batch."""
        # 2 corrupt files and 2 good files
        src_corrupt1 = _make_corrupt_file(tmp_path / "corrupt1.jpg")
        src_good1 = _make_jpeg(tmp_path / "good1.jpg")
        src_corrupt2 = _make_corrupt_file(tmp_path / "corrupt2.jpg")
        src_good2 = _make_jpeg(tmp_path / "good2.jpg")

        backend = _make_cpu_backend(scale=2)
        preset = PresetRegistry().get("Fast Upscale")
        export_config = _make_export_config(tmp_path)
        tile_config = TileConfig(auto_tile=False)

        jobs = [
            _make_job(src_corrupt1),
            _make_job(src_good1),
            _make_job(src_corrupt2),
            _make_job(src_good2),
        ]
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

        # Check that 2 jobs completed and 2 failed
        statuses = [j.status for j in jobs]
        completed = statuses.count(JobStatus.COMPLETED)
        failed = statuses.count(JobStatus.FAILED)

        assert completed == 2, f"Expected 2 COMPLETED, got {completed}"
        assert failed == 2, f"Expected 2 FAILED, got {failed}"

    def test_all_good_files_complete_successfully(self, tmp_path: Path):
        """Test that batch with all good files completes successfully."""
        # All files are good
        src1 = _make_jpeg(tmp_path / "good1.jpg")
        src2 = _make_jpeg(tmp_path / "good2.jpg")
        src3 = _make_jpeg(tmp_path / "good3.jpg")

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

        # All jobs should complete
        for job in jobs:
            assert job.status == JobStatus.COMPLETED
            assert job.output_path is not None
            assert job.output_path.exists()

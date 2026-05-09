"""Unit tests untuk dimension validation logic (Task 3.2).

Tests specifically untuk validasi dimensi yang ditambahkan di Task 2.1.
Memastikan bahwa RuntimeError raised saat output dimensi tidak sesuai scale_factor.
"""
from __future__ import annotations

import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from app.models import (
    EnhancementMode,
    ExportConfig,
    Job,
    JobStatus,
    NamingMode,
    Operation,
    OperationType,
    OutputFormat,
    Preset,
    TileConfig,
)
from app.queue_manager import JobWorker, QueueManager


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_VALID_COMPLETION_STATUSES = {
    JobStatus.COMPLETED,
    JobStatus.COMPLETED_AI_STRONG,
    JobStatus.COMPLETED_AI_MODERATE,
    JobStatus.COMPLETED_AI_WEAK,
    JobStatus.COMPLETED_AI_NOT_BETTER_THAN_RESIZE,
    JobStatus.COMPLETED_AI_CLEANER_BUT_NOT_SHARPER,
    JobStatus.COMPLETED_AI_BEAUTIFY_ONLY,
    JobStatus.COMPLETED_AI_FACE_TOO_PLASTIC,
    JobStatus.COMPLETED_AI_FAILED_DUE_TO_INTERNAL_DOWNSCALE,
    JobStatus.SAFE_RESIZE_OUTPUT,
    JobStatus.COMPLETED_AI_MODEL_FALLBACK_USED,
}

def _make_preset(name: str = "Fast") -> Preset:
    return Preset(
        name=name,
        operations=[Operation(op_type=OperationType.UPSCALE)],
        model_id="test_model",
        enhancement_mode=EnhancementMode.PHOTO,
    )


def _make_job(scale_factor: int = 2, status: JobStatus = JobStatus.PENDING) -> Job:
    return Job(
        job_id=str(uuid.uuid4()),
        source_path=Path("test_image.jpg"),
        preset=_make_preset(),
        scale_factor=scale_factor,
        enhancement_mode=EnhancementMode.PHOTO,
        status=status,
    )


def _make_export_config(tmp_path: Path) -> ExportConfig:
    return ExportConfig(
        output_format=OutputFormat.PNG,
        output_folder=tmp_path,
        naming_mode=NamingMode.SUFFIX,
    )


@pytest.fixture
def qm():
    return QueueManager()


# ---------------------------------------------------------------------------
# Dimension Validation Tests
# ---------------------------------------------------------------------------

class TestDimensionValidation:
    """Test dimension validation logic dengan berbagai scale factors."""

    def test_scale_1x_no_validation_error(self, tmp_path, qm):
        """Scale 1x tidak perlu upscale, dimensi sama tidak raise error."""
        job = _make_job(scale_factor=1)
        job.source_path = tmp_path / "test.jpg"

        # Buat gambar dummy 100x100
        from PIL import Image as PILImage
        PILImage.new("RGB", (100, 100)).save(job.source_path)

        mock_pipeline = MagicMock()
        mock_pipeline.backend.backend_type = "onnx_cpu"
        
        # Pipeline return output dengan dimensi yang sama (100x100) untuk scale 1x
        input_shape = (100, 100, 3)
        output_shape = (100, 100, 3)  # Same dimensions for scale 1x
        mock_pipeline.process.return_value = np.zeros(output_shape, dtype=np.float32)

        export_config = _make_export_config(tmp_path)

        # Mock QualityScorer untuk tidak raise error
        mock_quality_report = MagicMock()
        mock_quality_report.verdict = "PASSED"

        with patch("app.quality_scorer.QualityScorer") as MockQS:
            MockQS.return_value.score.return_value = mock_quality_report
            with patch("pipeline.exporter.Exporter") as MockExporter:
                MockExporter.return_value.export.return_value = tmp_path / "out.png"
                
                worker = JobWorker(
                    job=job,
                    pipeline=mock_pipeline,
                    export_config=export_config,
                    queue_manager=qm,
                )
                
                # Tidak boleh raise error untuk scale 1x dengan dimensi sama
                worker.run()
        
        assert job.status in _VALID_COMPLETION_STATUSES

    def test_scale_2x_correct_dimensions_no_error(self, tmp_path, qm):
        """Scale 2x dengan correct dimensions (200x200) tidak raise error."""
        job = _make_job(scale_factor=2)
        job.source_path = tmp_path / "test.jpg"

        # Buat gambar dummy 100x100
        from PIL import Image as PILImage
        PILImage.new("RGB", (100, 100)).save(job.source_path)

        mock_pipeline = MagicMock()
        mock_pipeline.backend.backend_type = "onnx_cpu"
        
        # Pipeline return output dengan dimensi correct (200x200) untuk scale 2x
        output_shape = (200, 200, 3)  # 100 * 2 = 200
        mock_pipeline.process.return_value = np.zeros(output_shape, dtype=np.float32)

        export_config = _make_export_config(tmp_path)

        # Mock QualityScorer untuk tidak raise error
        mock_quality_report = MagicMock()
        mock_quality_report.verdict = "PASSED"

        with patch("app.quality_scorer.QualityScorer") as MockQS:
            MockQS.return_value.score.return_value = mock_quality_report
            with patch("pipeline.exporter.Exporter") as MockExporter:
                MockExporter.return_value.export.return_value = tmp_path / "out.png"
                
                worker = JobWorker(
                    job=job,
                    pipeline=mock_pipeline,
                    export_config=export_config,
                    queue_manager=qm,
                )
                
                # Tidak boleh raise error untuk scale 2x dengan dimensi correct
                worker.run()
        
        assert job.status in _VALID_COMPLETION_STATUSES

    def test_scale_4x_correct_dimensions_no_error(self, tmp_path, qm):
        """Scale 4x dengan correct dimensions (400x400) tidak raise error."""
        job = _make_job(scale_factor=4)
        job.source_path = tmp_path / "test.jpg"

        # Buat gambar dummy 100x100
        from PIL import Image as PILImage
        PILImage.new("RGB", (100, 100)).save(job.source_path)

        mock_pipeline = MagicMock()
        mock_pipeline.backend.backend_type = "onnx_cpu"
        
        # Pipeline return output dengan dimensi correct (400x400) untuk scale 4x
        output_shape = (400, 400, 3)  # 100 * 4 = 400
        mock_pipeline.process.return_value = np.zeros(output_shape, dtype=np.float32)

        export_config = _make_export_config(tmp_path)

        # Mock QualityScorer untuk tidak raise error
        mock_quality_report = MagicMock()
        mock_quality_report.verdict = "PASSED"

        with patch("app.quality_scorer.QualityScorer") as MockQS:
            MockQS.return_value.score.return_value = mock_quality_report
            with patch("pipeline.exporter.Exporter") as MockExporter:
                MockExporter.return_value.export.return_value = tmp_path / "out.png"
                
                worker = JobWorker(
                    job=job,
                    pipeline=mock_pipeline,
                    export_config=export_config,
                    queue_manager=qm,
                )
                
                # Tidak boleh raise error untuk scale 4x dengan dimensi correct
                worker.run()
        
        assert job.status in _VALID_COMPLETION_STATUSES

    def test_scale_4x_incorrect_dimensions_raises_runtime_error(self, tmp_path, qm):
        """Scale 4x dengan incorrect dimensions (100x100) raises RuntimeError."""
        failed = []
        qm.job_failed.connect(lambda jid, msg: failed.append((jid, msg)))

        job = _make_job(scale_factor=4)
        job.source_path = tmp_path / "test.jpg"

        # Buat gambar dummy 100x100
        from PIL import Image as PILImage
        PILImage.new("RGB", (100, 100)).save(job.source_path)

        mock_pipeline = MagicMock()
        mock_pipeline.backend.backend_type = "onnx_cpu"
        
        # Pipeline return output dengan dimensi INCORRECT (100x100) untuk scale 4x
        # Seharusnya 400x400, tapi return 100x100 (fake enhancement)
        output_shape = (100, 100, 3)  # WRONG! Should be 400x400
        mock_pipeline.process.return_value = np.zeros(output_shape, dtype=np.float32)

        export_config = _make_export_config(tmp_path)

        worker = JobWorker(
            job=job,
            pipeline=mock_pipeline,
            export_config=export_config,
            queue_manager=qm,
        )
        
        # Run worker - harus catch RuntimeError dan mark job as FAILED
        worker.run()
        
        # Verify job marked as FAILED
        assert job.status == JobStatus.FAILED
        
        # Verify error message contains "Fake enhancement detected"
        assert len(failed) == 1
        assert "Fake enhancement detected" in failed[0][1]
        assert "expected output 400×400" in failed[0][1]
        assert "got 100×100" in failed[0][1]

    def test_scale_2x_incorrect_dimensions_raises_runtime_error(self, tmp_path, qm):
        """Scale 2x dengan incorrect dimensions raises RuntimeError."""
        failed = []
        qm.job_failed.connect(lambda jid, msg: failed.append((jid, msg)))

        job = _make_job(scale_factor=2)
        job.source_path = tmp_path / "test.jpg"

        # Buat gambar dummy 907x2048 (dari bugfix.md example)
        from PIL import Image as PILImage
        PILImage.new("RGB", (2048, 907)).save(job.source_path)

        mock_pipeline = MagicMock()
        mock_pipeline.backend.backend_type = "onnx_cpu"
        
        # Pipeline return output dengan dimensi INCORRECT (907x2048) untuk scale 2x
        # Seharusnya 1814x4096, tapi return 907x2048 (fake enhancement)
        output_shape = (907, 2048, 3)  # WRONG! Should be 1814x4096
        mock_pipeline.process.return_value = np.zeros(output_shape, dtype=np.float32)

        export_config = _make_export_config(tmp_path)

        worker = JobWorker(
            job=job,
            pipeline=mock_pipeline,
            export_config=export_config,
            queue_manager=qm,
        )
        
        # Run worker - harus catch RuntimeError dan mark job as FAILED
        worker.run()
        
        # Verify job marked as FAILED
        assert job.status == JobStatus.FAILED
        
        # Verify error message contains "Fake enhancement detected"
        assert len(failed) == 1
        assert "Fake enhancement detected" in failed[0][1]
        assert "expected output 1814×4096" in failed[0][1]
        assert "got 907×2048" in failed[0][1]

    def test_non_square_image_dimension_validation(self, tmp_path, qm):
        """Test dimension validation untuk non-square images."""
        failed = []
        qm.job_failed.connect(lambda jid, msg: failed.append((jid, msg)))

        job = _make_job(scale_factor=4)
        job.source_path = tmp_path / "test.jpg"

        # Buat gambar dummy 150x200 (non-square)
        from PIL import Image as PILImage
        PILImage.new("RGB", (200, 150)).save(job.source_path)

        mock_pipeline = MagicMock()
        mock_pipeline.backend.backend_type = "onnx_cpu"
        
        # Pipeline return output dengan dimensi INCORRECT (150x200) untuk scale 4x
        # Seharusnya 600x800, tapi return 150x200 (fake enhancement)
        output_shape = (150, 200, 3)  # WRONG! Should be 600x800
        mock_pipeline.process.return_value = np.zeros(output_shape, dtype=np.float32)

        export_config = _make_export_config(tmp_path)

        worker = JobWorker(
            job=job,
            pipeline=mock_pipeline,
            export_config=export_config,
            queue_manager=qm,
        )
        
        # Run worker - harus catch RuntimeError dan mark job as FAILED
        worker.run()
        
        # Verify job marked as FAILED
        assert job.status == JobStatus.FAILED
        
        # Verify error message contains correct expected dimensions
        assert len(failed) == 1
        assert "Fake enhancement detected" in failed[0][1]
        assert "expected output 600×800" in failed[0][1]
        assert "got 150×200" in failed[0][1]

    def test_partial_scale_incorrect_dimensions(self, tmp_path, qm):
        """Test dimension validation saat hanya satu dimensi yang correct."""
        failed = []
        qm.job_failed.connect(lambda jid, msg: failed.append((jid, msg)))

        job = _make_job(scale_factor=2)
        job.source_path = tmp_path / "test.jpg"

        # Buat gambar dummy 100x100
        from PIL import Image as PILImage
        PILImage.new("RGB", (100, 100)).save(job.source_path)

        mock_pipeline = MagicMock()
        mock_pipeline.backend.backend_type = "onnx_cpu"
        
        # Pipeline return output dengan hanya height correct, width incorrect
        # Seharusnya 200x200, tapi return 200x100 (partial scale)
        output_shape = (200, 100, 3)  # WRONG! Height correct, width incorrect
        mock_pipeline.process.return_value = np.zeros(output_shape, dtype=np.float32)

        export_config = _make_export_config(tmp_path)

        worker = JobWorker(
            job=job,
            pipeline=mock_pipeline,
            export_config=export_config,
            queue_manager=qm,
        )
        
        # Run worker - harus catch RuntimeError dan mark job as FAILED
        worker.run()
        
        # Verify job marked as FAILED
        assert job.status == JobStatus.FAILED
        
        # Verify error message
        assert len(failed) == 1
        assert "Fake enhancement detected" in failed[0][1]
        assert "expected output 200×200" in failed[0][1]
        assert "got 200×100" in failed[0][1]

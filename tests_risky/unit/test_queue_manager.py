"""Unit tests untuk QueueManager (Tasks 4.1–4.6).

Mencakup:
- Signals dan state management (4.1)
- Job execution via worker (4.2)
- Queue actions: retry, clear, stop, cancel (4.3)
- State persistence dan restore (4.4)
- Resource estimation warning (4.5)
- Backend fallback GPU → CPU (4.6)
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from app.models import (
    EnhancementMode,
    ExportConfig,
    Job,
    JobStatus,
    MemoryEstimate,
    NamingMode,
    Operation,
    OperationType,
    OutputFormat,
    OverwriteMode,
    Preset,
    TileConfig,
)
from app.queue_manager import (
    JobWorker,
    QueueManager,
    _deserialize_job,
    _serialize_job,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_preset(name: str = "Fast") -> Preset:
    return Preset(
        name=name,
        operations=[Operation(op_type=OperationType.UPSCALE)],
        model_id="test_model",
        enhancement_mode=EnhancementMode.PHOTO,
    )


def _make_job(status: JobStatus = JobStatus.PENDING) -> Job:
    return Job(
        job_id=str(uuid.uuid4()),
        source_path=Path("test_image.jpg"),
        preset=_make_preset(),
        scale_factor=2,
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


@pytest.fixture
def job():
    return _make_job()


# ---------------------------------------------------------------------------
# Task 4.1 — Signals dan state
# ---------------------------------------------------------------------------

class TestQueueManagerSignals:
    def test_signals_exist(self, qm):
        assert hasattr(qm, "job_progress")
        assert hasattr(qm, "job_completed")
        assert hasattr(qm, "job_failed")
        assert hasattr(qm, "batch_progress")
        assert hasattr(qm, "resource_warning")
        assert hasattr(qm, "backend_fallback")

    def test_add_job_appends_to_list(self, qm, job):
        qm.add_job(job)
        assert job in qm.get_jobs()

    def test_get_jobs_returns_copy(self, qm, job):
        qm.add_job(job)
        jobs = qm.get_jobs()
        jobs.clear()
        assert len(qm.get_jobs()) == 1

    def test_signal_emit_job_progress(self, qm):
        received = []
        qm.job_progress.connect(lambda jid, pct: received.append((jid, pct)))
        qm.job_progress.emit("abc", 50)
        assert received == [("abc", 50)]

    def test_signal_emit_batch_progress(self, qm):
        received = []
        qm.batch_progress.connect(lambda c, t: received.append((c, t)))
        qm.batch_progress.emit(3, 10)
        assert received == [(3, 10)]


# ---------------------------------------------------------------------------
# Task 4.3 — Queue actions
# ---------------------------------------------------------------------------

class TestQueueActions:
    def test_cancel_pending_job(self, qm, job):
        qm.add_job(job)
        qm.cancel_job(job.job_id)
        assert job.status == JobStatus.CANCELLED
        assert job.job_id in qm._cancelled_jobs

    def test_cancel_nonexistent_job_no_error(self, qm):
        qm.cancel_job("nonexistent-id")  # tidak boleh raise

    def test_retry_failed_job(self, qm):
        job = _make_job(status=JobStatus.FAILED)
        job.error_message = "some error"
        qm.add_job(job)
        qm.retry_job(job.job_id)
        assert job.status == JobStatus.PENDING
        assert job.error_message is None

    def test_retry_completed_job_no_change(self, qm):
        job = _make_job(status=JobStatus.COMPLETED)
        qm.add_job(job)
        qm.retry_job(job.job_id)
        assert job.status == JobStatus.COMPLETED  # tidak berubah

    def test_clear_completed_removes_only_completed(self, qm):
        j1 = _make_job(status=JobStatus.COMPLETED)
        j2 = _make_job(status=JobStatus.FAILED)
        j3 = _make_job(status=JobStatus.PENDING)
        for j in (j1, j2, j3):
            qm.add_job(j)
        qm.clear_completed()
        remaining = qm.get_jobs()
        assert j1 not in remaining
        assert j2 in remaining
        assert j3 in remaining

    def test_stop_after_current_sets_flag(self, qm):
        assert qm._stop_flag is False
        qm.stop_after_current()
        assert qm._stop_flag is True

    def test_retry_removes_from_cancelled_set(self, qm):
        job = _make_job(status=JobStatus.FAILED)
        qm._cancelled_jobs.add(job.job_id)
        qm.add_job(job)
        qm.retry_job(job.job_id)
        assert job.job_id not in qm._cancelled_jobs


# ---------------------------------------------------------------------------
# Task 4.4 — Persistence
# ---------------------------------------------------------------------------

class TestQueuePersistence:
    def test_persist_and_restore_pending_job(self, tmp_path):
        state_file = tmp_path / "queue_state.json"
        preset = _make_preset("Fast")

        # Mock preset registry
        registry = MagicMock()
        registry.get.return_value = preset

        qm = QueueManager(state_path=state_file, preset_registry=registry)
        job = _make_job(status=JobStatus.PENDING)
        qm.add_job(job)
        qm.persist_state()

        assert state_file.exists()

        # Restore ke QueueManager baru
        qm2 = QueueManager(state_path=state_file, preset_registry=registry)
        qm2.restore_state()
        restored = qm2.get_jobs()
        assert len(restored) == 1
        assert restored[0].job_id == job.job_id
        assert restored[0].status == JobStatus.PENDING

    def test_persist_and_restore_failed_job(self, tmp_path):
        state_file = tmp_path / "queue_state.json"
        preset = _make_preset("Fast")
        registry = MagicMock()
        registry.get.return_value = preset

        qm = QueueManager(state_path=state_file, preset_registry=registry)
        job = _make_job(status=JobStatus.FAILED)
        job.error_message = "test error"
        qm.add_job(job)
        qm.persist_state()

        qm2 = QueueManager(state_path=state_file, preset_registry=registry)
        qm2.restore_state()
        restored = qm2.get_jobs()
        assert len(restored) == 1
        assert restored[0].status == JobStatus.FAILED

    def test_completed_jobs_not_restored(self, tmp_path):
        state_file = tmp_path / "queue_state.json"
        preset = _make_preset("Fast")
        registry = MagicMock()
        registry.get.return_value = preset

        qm = QueueManager(state_path=state_file, preset_registry=registry)
        j_completed = _make_job(status=JobStatus.COMPLETED)
        j_cancelled = _make_job(status=JobStatus.CANCELLED)
        j_pending = _make_job(status=JobStatus.PENDING)
        for j in (j_completed, j_cancelled, j_pending):
            qm.add_job(j)
        qm.persist_state()

        qm2 = QueueManager(state_path=state_file, preset_registry=registry)
        qm2.restore_state()
        restored = qm2.get_jobs()
        # Hanya PENDING yang di-restore
        assert len(restored) == 1
        assert restored[0].job_id == j_pending.job_id

    def test_restore_no_file_no_error(self, tmp_path):
        state_file = tmp_path / "nonexistent.json"
        qm = QueueManager(state_path=state_file)
        qm.restore_state()  # tidak boleh raise
        assert qm.get_jobs() == []

    def test_serialize_deserialize_roundtrip(self):
        preset = _make_preset("Balanced")
        registry = MagicMock()
        registry.get.return_value = preset

        job = _make_job()
        data = _serialize_job(job)
        restored = _deserialize_job(data, registry)

        assert restored is not None
        assert restored.job_id == job.job_id
        assert restored.scale_factor == job.scale_factor
        assert restored.enhancement_mode == job.enhancement_mode

    def test_serialize_contains_required_fields(self):
        job = _make_job()
        data = _serialize_job(job)
        for field in ("job_id", "source_path", "preset_name", "scale_factor",
                      "enhancement_mode", "status", "created_at"):
            assert field in data


# ---------------------------------------------------------------------------
# Task 4.5 — Resource estimation
# ---------------------------------------------------------------------------

class TestResourceEstimation:
    def test_resource_warning_emitted_when_exceeds_threshold(self, tmp_path):
        """Warning harus di-emit jika estimate.exceeds_threshold == True."""
        warnings = []
        qm = QueueManager()
        qm.resource_warning.connect(lambda jid, msg: warnings.append((jid, msg)))

        job = _make_job()
        mock_pipeline = MagicMock()
        mock_pipeline.backend.backend_type = "onnx_cpu"

        # Mock TileManager.estimate_memory untuk return exceeds_threshold=True
        mock_estimate = MemoryEstimate(
            estimated_ram_mb=8000.0,
            estimated_vram_mb=0.0,
            estimated_output_size_mb=500.0,
            exceeds_threshold=True,
            recommendation="Peringatan: RAM melebihi 80%",
        )

        worker = JobWorker(
            job=job,
            pipeline=mock_pipeline,
            export_config=_make_export_config(tmp_path),
            queue_manager=qm,
        )

        image_np = np.zeros((100, 100, 3), dtype=np.float32)
        with patch(
            "app.queue_manager.TileManager"
        ) as MockTM:
            MockTM.return_value.estimate_memory.return_value = mock_estimate
            worker._check_resources(image_np, job)

        assert len(warnings) == 1
        assert warnings[0][0] == job.job_id
        assert "80%" in warnings[0][1]

    def test_resource_warning_emitted_for_scale_8x(self, tmp_path):
        """Scale 8x selalu emit warning."""
        warnings = []
        qm = QueueManager()
        qm.resource_warning.connect(lambda jid, msg: warnings.append((jid, msg)))

        job = _make_job()
        job.scale_factor = 8
        mock_pipeline = MagicMock()
        mock_pipeline.backend.backend_type = "onnx_cpu"

        mock_estimate = MemoryEstimate(
            estimated_ram_mb=1000.0,
            estimated_vram_mb=0.0,
            estimated_output_size_mb=100.0,
            exceeds_threshold=False,
            recommendation="Scale 8x membutuhkan banyak memori.",
        )

        worker = JobWorker(
            job=job,
            pipeline=mock_pipeline,
            export_config=_make_export_config(tmp_path),
            queue_manager=qm,
        )

        image_np = np.zeros((50, 50, 3), dtype=np.float32)
        with patch(
            "app.queue_manager.TileManager"
        ) as MockTM:
            MockTM.return_value.estimate_memory.return_value = mock_estimate
            worker._check_resources(image_np, job)

        assert len(warnings) == 1

    def test_no_warning_for_normal_job(self, tmp_path):
        """Tidak ada warning jika resource cukup dan scale bukan 8x."""
        warnings = []
        qm = QueueManager()
        qm.resource_warning.connect(lambda jid, msg: warnings.append((jid, msg)))

        job = _make_job()
        job.scale_factor = 2
        mock_pipeline = MagicMock()
        mock_pipeline.backend.backend_type = "onnx_cpu"

        mock_estimate = MemoryEstimate(
            estimated_ram_mb=200.0,
            estimated_vram_mb=0.0,
            estimated_output_size_mb=20.0,
            exceeds_threshold=False,
            recommendation="Memori cukup.",
        )

        worker = JobWorker(
            job=job,
            pipeline=mock_pipeline,
            export_config=_make_export_config(tmp_path),
            queue_manager=qm,
        )

        image_np = np.zeros((50, 50, 3), dtype=np.float32)
        with patch(
            "app.queue_manager.TileManager"
        ) as MockTM:
            MockTM.return_value.estimate_memory.return_value = mock_estimate
            worker._check_resources(image_np, job)

        assert len(warnings) == 0


# ---------------------------------------------------------------------------
# Task 4.6 — Backend fallback
# ---------------------------------------------------------------------------

class TestBackendFallback:
    def test_fallback_signal_emitted_on_gpu_failure(self, tmp_path):
        """backend_fallback signal harus di-emit saat GPU pipeline gagal."""
        fallbacks = []
        qm = QueueManager()
        qm.backend_fallback.connect(lambda orig, fb: fallbacks.append((orig, fb)))

        job = _make_job()
        job.source_path = tmp_path / "test.jpg"

        # Buat gambar dummy
        from PIL import Image as PILImage
        PILImage.new("RGB", (10, 10)).save(job.source_path)

        # GPU pipeline yang selalu gagal
        gpu_pipeline = MagicMock()
        gpu_pipeline.backend.backend_type = "pytorch_cuda"
        gpu_pipeline.process.side_effect = RuntimeError("CUDA out of memory")

        # CPU pipeline yang berhasil
        cpu_pipeline = MagicMock()
        cpu_pipeline.backend.backend_type = "onnx_cpu"
        cpu_pipeline.process.return_value = np.zeros((20, 20, 3), dtype=np.float32)

        export_config = _make_export_config(tmp_path)

        with patch("pipeline.exporter.Exporter") as MockExporter:
            MockExporter.return_value.export.return_value = tmp_path / "out.png"
            worker = JobWorker(
                job=job,
                pipeline=gpu_pipeline,
                export_config=export_config,
                queue_manager=qm,
                cpu_pipeline=cpu_pipeline,
            )
            worker.run()

        assert len(fallbacks) == 1
        assert fallbacks[0][0] == "pytorch_cuda"
        assert fallbacks[0][1] == "onnx_cpu"

    def test_job_marked_failed_when_both_backends_fail(self, tmp_path):
        """Jika GPU dan CPU keduanya gagal, job harus FAILED."""
        failed = []
        qm = QueueManager()
        qm.job_failed.connect(lambda jid, msg: failed.append((jid, msg)))

        job = _make_job()
        job.source_path = tmp_path / "test.jpg"

        from PIL import Image as PILImage
        PILImage.new("RGB", (10, 10)).save(job.source_path)

        gpu_pipeline = MagicMock()
        gpu_pipeline.backend.backend_type = "pytorch_cuda"
        gpu_pipeline.process.side_effect = RuntimeError("GPU error")

        cpu_pipeline = MagicMock()
        cpu_pipeline.backend.backend_type = "onnx_cpu"
        cpu_pipeline.process.side_effect = RuntimeError("CPU error")

        worker = JobWorker(
            job=job,
            pipeline=gpu_pipeline,
            export_config=_make_export_config(tmp_path),
            queue_manager=qm,
            cpu_pipeline=cpu_pipeline,
        )
        worker.run()

        assert job.status == JobStatus.FAILED
        assert len(failed) == 1

    def test_job_failed_without_cpu_fallback(self, tmp_path):
        """Jika tidak ada cpu_pipeline dan GPU gagal, job harus FAILED."""
        failed = []
        qm = QueueManager()
        qm.job_failed.connect(lambda jid, msg: failed.append((jid, msg)))

        job = _make_job()
        job.source_path = tmp_path / "test.jpg"

        from PIL import Image as PILImage
        PILImage.new("RGB", (10, 10)).save(job.source_path)

        gpu_pipeline = MagicMock()
        gpu_pipeline.backend.backend_type = "pytorch_cuda"
        gpu_pipeline.process.side_effect = RuntimeError("GPU error")

        worker = JobWorker(
            job=job,
            pipeline=gpu_pipeline,
            export_config=_make_export_config(tmp_path),
            queue_manager=qm,
            cpu_pipeline=None,
        )
        worker.run()

        assert job.status == JobStatus.FAILED
        assert len(failed) == 1


# ---------------------------------------------------------------------------
# Task 4.2 — Batch execution
# ---------------------------------------------------------------------------

class TestBatchExecution:
    def test_start_batch_no_pending_jobs(self, qm):
        """start_batch dengan tidak ada PENDING job tidak raise."""
        qm.start_batch()  # tidak boleh raise

    def test_start_batch_skips_cancelled_jobs(self, qm):
        job = _make_job()
        qm.add_job(job)
        qm.cancel_job(job.job_id)
        qm.start_batch(pipeline_factory=lambda j: MagicMock())
        assert job.status == JobStatus.CANCELLED

    def test_batch_progress_updated_after_job_completed(self, qm):
        """batch_progress harus diupdate saat job selesai."""
        progress = []
        qm.batch_progress.connect(lambda c, t: progress.append((c, t)))
        qm._total_count = 3
        qm._completed_count = 0
        qm._on_job_done("some-job-id")
        assert (1, 3) in progress

    def test_batch_progress_updated_after_job_failed(self, qm):
        """batch_progress harus diupdate saat job gagal (Req 9.5)."""
        progress = []
        qm.batch_progress.connect(lambda c, t: progress.append((c, t)))
        qm._total_count = 5
        qm._completed_count = 2
        qm._on_job_done_with_error("some-job-id", "error msg")
        assert (3, 5) in progress

    def test_stop_flag_prevents_new_jobs(self, tmp_path):
        """stop_after_current harus mencegah job baru dimulai."""
        completed = []
        qm = QueueManager()
        qm.job_completed.connect(lambda jid: completed.append(jid))

        j1 = _make_job()
        j2 = _make_job()
        j1.source_path = tmp_path / "img1.jpg"
        j2.source_path = tmp_path / "img2.jpg"

        from PIL import Image as PILImage
        PILImage.new("RGB", (10, 10)).save(j1.source_path)
        PILImage.new("RGB", (10, 10)).save(j2.source_path)

        qm.add_job(j1)
        qm.add_job(j2)

        # Set stop_flag sebelum batch dimulai
        qm._stop_flag = True

        mock_pipeline = MagicMock()
        mock_pipeline.backend.backend_type = "onnx_cpu"
        mock_pipeline.process.return_value = np.zeros((20, 20, 3), dtype=np.float32)

        export_config = _make_export_config(tmp_path)

        with patch("pipeline.exporter.Exporter"):
            qm.start_batch(
                pipeline_factory=lambda j: mock_pipeline,
                export_config=export_config,
            )

        # Tidak ada job yang diproses karena stop_flag aktif dari awal
        assert len(completed) == 0

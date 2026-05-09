"""QueueManager — mengelola antrian Job dan mengeksekusinya via QThreadPool.

Tasks 4.1–4.6:
  4.1  QueueManager sebagai QObject dengan signals
  4.2  Job execution via QThreadPool dengan JobWorker (non-blocking UI)
  4.3  Queue actions: retry, clear completed, stop after current, cancel
  4.4  Queue state persistence (JSON) dan restore saat app restart
  4.5  Resource estimation sebelum processing (RAM/VRAM/output size, >80% warning)
  4.6  Backend fallback: GPU failure → log → notify user → switch ke CPU, retry

Req 9.3  — sequential/parallel berdasarkan hardware
Req 9.4  — per-file progress dan batch progress, update ≥ setiap 2 detik
Req 9.5  — single job failure tidak menghentikan batch
Req 9.6  — retry, clear completed, stop after current, cancel
Req 9.7  — persist queue state, restore saat restart
Req 2.4  — GPU backend failure → fallback ke ONNX CPU + notify user
Req 2.5  — GPU failure mid-job → retry dengan CPU backend
"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from app.models import (
    EnhancementMode,
    Job,
    JobStatus,
    MemoryEstimate,
    ProcessingMode,
    TileConfig,
)
from app.model_resolver import AIModelUnavailableError, BackendProviderError
from pipeline.tile_manager import TileManager
from pipeline.exporter import ExportValidationError, Exporter

if TYPE_CHECKING:
    from pipeline.pipeline import Pipeline
    from app.models import ExportConfig

logger = logging.getLogger(__name__)

COMPLETED_STATUSES = {
    JobStatus.COMPLETED_AI,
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
    JobStatus.COMPLETED_RESIZE_ONLY,
    JobStatus.COMPLETED_WITH_FALLBACK,
}

FAILED_STATUSES = {
    JobStatus.FAILED,
    JobStatus.FAILED_MODEL_UNAVAILABLE,
    JobStatus.FAILED_BACKEND_ERROR,
    JobStatus.FAILED_EXPORT_VALIDATION,
    JobStatus.FAILED_RUNTIME_ERROR,
    JobStatus.LEGACY_FAILED,
}

# ---------------------------------------------------------------------------
# PySide6 stub — agar modul dapat diimport di lingkungan tanpa PySide6
# ---------------------------------------------------------------------------
if True:
    from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal, Qt
    _PYSIDE6_AVAILABLE = True  # always True
if False:
    _PYSIDE6_AVAILABLE = False

    class Signal:  # type: ignore[no-redef]
        """Stub Signal untuk lingkungan tanpa PySide6."""

        def __init__(self, *args: object) -> None:
            self._callbacks: list = []

        def emit(self, *args: object) -> None:
            for cb in self._callbacks:
                try:
                    cb(*args)
                except Exception:  # noqa: BLE001
                    pass

        def connect(self, callback: object) -> None:
            self._callbacks.append(callback)  # type: ignore[arg-type]

    class QObject:  # type: ignore[no-redef]
        """Stub QObject."""

        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

    class QRunnable:  # type: ignore[no-redef]
        """Stub QRunnable."""

        def __init__(self) -> None:
            pass

        def run(self) -> None:  # pragma: no cover
            pass

    class QThreadPool:  # type: ignore[no-redef]
        """Stub QThreadPool — jalankan task secara synchronous untuk testing."""

        _global_instance: Optional["QThreadPool"] = None

        def __init__(self) -> None:
            self._max_threads = 1

        @classmethod
        def globalInstance(cls) -> "QThreadPool":
            if cls._global_instance is None:
                cls._global_instance = cls()
            return cls._global_instance

        def start(self, runnable: QRunnable) -> None:
            runnable.run()

        def maxThreadCount(self) -> int:
            return self._max_threads

        def setMaxThreadCount(self, n: int) -> None:
            self._max_threads = n


# ---------------------------------------------------------------------------
# Persistence helpers
# ---------------------------------------------------------------------------

def _resolve_state_path() -> Path:
    """Resolve path untuk queue_state.json.

    Prioritas: %APPDATA%/ImageEnchanter/ → ./queue_state.json
    """
    app_data = os.environ.get("APPDATA") or os.environ.get("XDG_DATA_HOME")
    if app_data:
        state_dir = Path(app_data) / "ImageEnchanter"
        state_dir.mkdir(parents=True, exist_ok=True)
        return state_dir / "queue_state.json"
    return Path("queue_state.json")


def _serialize_job(job: Job) -> dict:
    """Serialisasi Job ke dict yang bisa di-JSON-encode."""
    return {
        "job_id": job.job_id,
        "source_path": str(job.source_path),
        "preset_name": job.preset.name,
        "scale_factor": job.scale_factor,
        "enhancement_mode": job.enhancement_mode.value,
        "status": job.status.value,
        "error_message": job.error_message,
        "output_path": str(job.output_path) if job.output_path else None,
        "created_at": job.created_at.isoformat(),
        "processing_mode": job.processing_mode.value,
        "strict_ai_mode": job.strict_ai_mode,
        "backend_selected": job.backend_selected,
        "model_requested": job.model_requested,
    }


def _deserialize_job(data: dict, preset_registry: object) -> Optional[Job]:
    """Deserialisasi dict ke Job.

    Hanya restore PENDING dan FAILED (skip COMPLETED/CANCELLED).
    Mengembalikan None jika status tidak perlu di-restore.
    """
    status_aliases = {
        "completed_resize_only": JobStatus.FALLBACK_RESIZE.value,
        "completed_with_fallback": JobStatus.FALLBACK_RESIZE.value,
        "failed_model_unavailable": JobStatus.FAILED_MODEL_UNAVAILABLE.value,
        "failed_backend_error": JobStatus.FAILED_BACKEND_ERROR.value,
    }
    status_str = status_aliases.get(data.get("status", "pending"), data.get("status", "pending"))
    restore_statuses = {JobStatus.PENDING.value} | {status.value for status in FAILED_STATUSES}
    if status_str not in restore_statuses:
        return None

    try:
        # Coba ambil preset dari registry
        preset_name = data.get("preset_name", "")
        preset = None
        if preset_registry is not None and hasattr(preset_registry, "get"):
            preset = preset_registry.get(preset_name)

        if preset is None:
            logger.warning("Preset '%s' tidak ditemukan saat restore job %s", preset_name, data.get("job_id"))
            return None

        return Job(
            job_id=data["job_id"],
            source_path=Path(data["source_path"]),
            preset=preset,
            scale_factor=int(data.get("scale_factor", 2)),
            enhancement_mode=EnhancementMode(data.get("enhancement_mode", "photo")),
            status=JobStatus(status_str),
            error_message=data.get("error_message"),
            output_path=Path(data["output_path"]) if data.get("output_path") else None,
            created_at=datetime.fromisoformat(data["created_at"]),
            processing_mode=ProcessingMode(data.get("processing_mode", ProcessingMode.AI_ENHANCE.value)),
            strict_ai_mode=bool(data.get("strict_ai_mode", True)),
            backend_selected=str(data.get("backend_selected") or "auto"),
            model_requested=str(data.get("model_requested") or "auto"),
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Gagal deserialize job: %s — %s", data.get("job_id"), exc)
        return None


# ---------------------------------------------------------------------------
# JobWorker — QRunnable yang berjalan di worker thread
# ---------------------------------------------------------------------------

class JobWorker(QRunnable):
    """
    Menjalankan satu Job di worker thread via QThreadPool.

    Tidak memblokir UI thread (Task 4.2).
    Mendukung backend fallback GPU → CPU (Task 4.6).
    """

    def __init__(
        self,
        job: Job,
        pipeline: "Pipeline",
        export_config: "ExportConfig",
        queue_manager: "QueueManager",
        tile_config: Optional[TileConfig] = None,
        cpu_pipeline: Optional["Pipeline"] = None,
    ) -> None:
        super().__init__()
        self.job = job
        self.pipeline = pipeline
        self.export_config = export_config
        self.queue_manager = queue_manager
        self.tile_config = tile_config or TileConfig()
        self.cpu_pipeline = cpu_pipeline  # fallback pipeline (CPU backend)

    def run(self) -> None:
        """Entry point worker thread."""
        job = self.job
        qm = self.queue_manager

        # Cek apakah job sudah di-cancel sebelum mulai
        if job.job_id in qm._cancelled_jobs:
            job.status = JobStatus.CANCELLED
            logger.info("Job %s di-cancel sebelum dimulai.", job.job_id)
            return

        job.status = JobStatus.RUNNING
        qm.job_progress.emit(job.job_id, 0)

        try:
            self._execute(job, self.pipeline)
        except Exception as gpu_exc:  # noqa: BLE001
            logger.error(f"[ERROR] Pipeline execution failed: {type(gpu_exc).__name__}: {gpu_exc}")
            logger.error(f"[ERROR] Job ID: {job.job_id}")
            logger.error(f"[ERROR] Preset: {job.preset.name}")
            logger.error(f"[ERROR] Backend: {job.backend_selected}")
            logger.error(f"[ERROR] Model requested: {job.model_requested}")
            
            if isinstance(gpu_exc, AIModelUnavailableError):
                logger.error("[ERROR] AIModelUnavailableError detected")
                self._mark_failed(job, str(gpu_exc), JobStatus.FAILED_MODEL_UNAVAILABLE)
                return
            if isinstance(gpu_exc, BackendProviderError):
                logger.error("[ERROR] BackendProviderError detected")
                self._mark_failed(job, str(gpu_exc), JobStatus.FAILED_BACKEND_ERROR)
                return
            if isinstance(gpu_exc, ExportValidationError):
                logger.error("[ERROR] ExportValidationError detected")
                self._mark_failed(job, str(gpu_exc), JobStatus.FAILED_EXPORT_VALIDATION)
                return
            # Task 4.6: GPU failure → log → notify → retry dengan CPU
            original_backend = getattr(self.pipeline.backend, "backend_type", "unknown")

            # Jangan fallback ke diri sendiri jika sudah di CPU
            if original_backend == "onnx_cpu" or self.cpu_pipeline is None:
                self._mark_failed(job, str(gpu_exc), JobStatus.FAILED_RUNTIME_ERROR)
                return

            if job.strict_ai_mode and job.processing_mode != ProcessingMode.RESIZE_ONLY:
                cpu_backend = getattr(self.cpu_pipeline, "backend", None)
                raw_cpu_is_real = getattr(cpu_backend, "is_real_enhancer", True)
                cpu_is_real = raw_cpu_is_real if isinstance(raw_cpu_is_real, bool) else True
                raw_cpu_fallback = getattr(cpu_backend, "fallback_used", False)
                cpu_fallback = raw_cpu_fallback if isinstance(raw_cpu_fallback, bool) else False
                if not cpu_is_real or cpu_fallback:
                    logger.error("[FALLBACK] Disabled because Strict AI Mode is ON")
                    logger.error("[STATUS] failed_model_unavailable")
                    self._mark_failed(
                        job,
                        "AI enhancer model failed. Resize fallback disabled for High Quality.",
                        JobStatus.FAILED_MODEL_UNAVAILABLE,
                    )
                    return

            logger.warning(
                "Backend %s gagal untuk job %s: %s. Mencoba fallback ke CPU.",
                original_backend,
                job.job_id,
                gpu_exc,
            )

            fallback_backend = str(getattr(self.cpu_pipeline.backend, "backend_type", "opencv_sr"))

            # Log via Logger singleton jika tersedia
            try:
                from utils.logger import get_logger
                get_logger().log_backend_fallback(
                    original=str(original_backend),
                    fallback=fallback_backend,
                    reason=str(gpu_exc),
                )
            except Exception:  # noqa: BLE001
                pass

            # Emit backend_fallback signal untuk notifikasi user
            qm.backend_fallback.emit(str(original_backend), fallback_backend)

            try:
                self._execute(job, self.cpu_pipeline)
            except Exception as cpu_exc:  # noqa: BLE001
                if isinstance(cpu_exc, AIModelUnavailableError):
                    self._mark_failed(job, str(cpu_exc), JobStatus.FAILED_MODEL_UNAVAILABLE)
                elif isinstance(cpu_exc, BackendProviderError):
                    self._mark_failed(job, str(cpu_exc), JobStatus.FAILED_BACKEND_ERROR)
                elif isinstance(cpu_exc, ExportValidationError):
                    self._mark_failed(job, str(cpu_exc), JobStatus.FAILED_EXPORT_VALIDATION)
                else:
                    self._mark_failed(job, str(cpu_exc), JobStatus.FAILED_RUNTIME_ERROR)

    def _execute(self, job: Job, pipeline: "Pipeline") -> None:
        """Jalankan pipeline dan export untuk satu job.
        
        Flow:
        1. Read image dari source_path
        2. Check resources (memory estimation)
        3. Process image dengan pipeline
        4. Validate output dimensions (raise RuntimeError jika fake enhancement)
        5. Call QualityScorer untuk generate quality report
        6. Build enhancement metadata
        7. Export dengan quality_report dan enhancement_meta
        8. Mark job as COMPLETED
        
        Raises:
            RuntimeError: Jika output dimensions tidak sesuai scale_factor (fake enhancement)
            RuntimeError: Jika QualityScorer verdict == "FAILED_FAKE_ENHANCEMENT"
            RuntimeError: Jika file tersimpan di disk tidak sesuai scale_factor
        """
        import numpy as np

        # Baca gambar input
        try:
            from PIL import Image as PILImage
            pil_img = PILImage.open(job.source_path)
            image_np = np.array(pil_img).astype(np.float32) / 255.0
        except Exception as exc:
            raise RuntimeError(f"Gagal membaca gambar: {exc}") from exc

        # Task 4.5: Resource estimation sebelum processing
        self._check_resources(image_np, job)

        backend_meta = pipeline.backend
        raw_backend_model_type = getattr(backend_meta, "model_type", "")
        backend_model_type = raw_backend_model_type if isinstance(raw_backend_model_type, str) else ""
        raw_backend_is_real = getattr(backend_meta, "is_real_enhancer", True)
        backend_is_real = raw_backend_is_real if isinstance(raw_backend_is_real, bool) else True
        raw_backend_fallback = getattr(backend_meta, "fallback_used", False)
        backend_fallback = raw_backend_fallback if isinstance(raw_backend_fallback, bool) else False
        if (
            job.strict_ai_mode
            and job.processing_mode != ProcessingMode.RESIZE_ONLY
            and (backend_fallback or backend_model_type == "resize" or not backend_is_real)
        ):
            logger.error("[FALLBACK] Disabled because Strict AI Mode is ON")
            logger.error("[STATUS] failed_model_unavailable")
            raise AIModelUnavailableError(
                "AI enhancer model failed. Resize fallback disabled for High Quality."
            )

        # Emit progress 10% setelah baca gambar
        self.queue_manager.job_progress.emit(job.job_id, 10)

        # Log scale factor dan input dimensions untuk tracing
        logger.info(
            "Processing job %s: scale_factor=%d, input_shape=%s",
            job.job_id,
            job.scale_factor,
            image_np.shape,
        )
        logger.info("[ONNX] Selected provider: %s", getattr(backend_meta, "provider_used", None) or getattr(backend_meta, "backend_type", "unknown"))
        logger.info("[INFERENCE] Tile size: %s", self.tile_config.tile_size)
        logger.info("[INFERENCE] Overlap: %s", self.tile_config.overlap)
        logger.info("[INFERENCE] Scale: %sx", job.scale_factor)

        # Jalankan pipeline. During tiled processing, surface per-tile progress
        # so large OpenCV SR jobs do not look stuck at 10%.
        def _on_tile_progress(done: int, total: int) -> None:
            if total <= 0:
                return
            percent = 10 + int((done / total) * 55)
            self.queue_manager.job_progress.emit(job.job_id, min(percent, 65))

        result_np = pipeline.process(
            image_np,
            self.tile_config,
            progress_callback=_on_tile_progress,
        )

        # Hard validation: dimensi output harus sesuai scale_factor
        expected_h = image_np.shape[0] * job.scale_factor
        expected_w = image_np.shape[1] * job.scale_factor

        if result_np.shape[0] != expected_h or result_np.shape[1] != expected_w:
            raise RuntimeError(
                f"Fake enhancement detected: expected output {expected_h}×{expected_w}, "
                f"got {result_np.shape[0]}×{result_np.shape[1]}. "
                f"Backend may not be applying scale factor correctly."
            )

        # Call QualityScorer untuk generate quality report
        from app.quality_scorer import QualityScorer

        raw_model_type = getattr(pipeline.backend, "model_type", "")
        scorer_model_type = raw_model_type if isinstance(raw_model_type, str) else "super_resolution"
        raw_is_real = getattr(pipeline.backend, "is_real_enhancer", True)
        scorer_is_real = raw_is_real if isinstance(raw_is_real, bool) else True
        raw_fallback = getattr(pipeline.backend, "fallback_used", False)
        scorer_fallback = raw_fallback if isinstance(raw_fallback, bool) else False
        raw_score_requested = getattr(pipeline.backend, "model_requested", None)
        raw_score_actual = getattr(pipeline.backend, "model_actual", None)
        score_requested = raw_score_requested if isinstance(raw_score_requested, str) else ""
        score_actual = raw_score_actual if isinstance(raw_score_actual, str) else ""
        ai_model_switched = bool(score_requested and score_actual and score_requested != score_actual)

        quality_report = QualityScorer().score(
            before=image_np,
            after=result_np,
            scale_factor=job.scale_factor,
            model_type=scorer_model_type,
            is_real_enhancer=scorer_is_real,
            fallback_used=scorer_fallback,
            ai_model_switched=ai_model_switched,
            processing_mode=job.processing_mode,
        )

        # Jika QualityScorer mendeteksi fake enhancement, gagalkan job
        if quality_report.verdict == "FAILED_FAKE_ENHANCEMENT":
            raise RuntimeError(
                f"Quality check failed: {quality_report.verdict}. "
                f"Notes: {', '.join(quality_report.notes)}"
            )

        # Emit progress 70% setelah quality check
        self.queue_manager.job_progress.emit(job.job_id, 70)

        # Log quality report untuk debugging
        logger.info(
            "Quality check job %s: verdict=%s, enhancement_score=%.2f",
            job.job_id,
            quality_report.verdict,
            quality_report.enhancement_score,
        )

        raw_model_id = getattr(pipeline.backend, "model_id", None)
        if not isinstance(raw_model_id, str) or not raw_model_id:
            raw_model_id = job.preset.model_id if hasattr(job.preset, "model_id") else None
        raw_model_type = getattr(pipeline.backend, "model_type", "")
        model_type = raw_model_type if isinstance(raw_model_type, str) else ""
        raw_is_real = getattr(pipeline.backend, "is_real_enhancer", True)
        is_real_enhancer = raw_is_real if isinstance(raw_is_real, bool) else True
        raw_fallback = getattr(pipeline.backend, "fallback_used", False)
        fallback_used = raw_fallback if isinstance(raw_fallback, bool) else False
        raw_provider = getattr(pipeline.backend, "provider_used", None)
        provider_used = raw_provider if isinstance(raw_provider, str) else None
        raw_requested = getattr(pipeline.backend, "model_requested", None)
        model_requested = raw_requested if isinstance(raw_requested, str) and raw_requested else job.model_requested
        raw_actual = getattr(pipeline.backend, "model_actual", None)
        model_actual = raw_actual if isinstance(raw_actual, str) and raw_actual else raw_model_id
        raw_fallback_reason = getattr(pipeline.backend, "fallback_reason", None)
        fallback_reason = raw_fallback_reason if isinstance(raw_fallback_reason, str) else None
        model_strategy = str(getattr(job.preset, "model_strategy", "") or "")
        model_candidates = list(getattr(job.preset, "model_candidates", []) or [])
        raw_routing_reason = getattr(pipeline.backend, "model_routing_reason", None)
        model_routing_reason = raw_routing_reason if isinstance(raw_routing_reason, str) else fallback_reason
        raw_model_fallback_used = getattr(pipeline.backend, "model_fallback_used", False)
        model_fallback_used = raw_model_fallback_used if isinstance(raw_model_fallback_used, bool) else False
        raw_model_fallback_reason = getattr(pipeline.backend, "model_fallback_reason", None)
        model_fallback_reason = raw_model_fallback_reason if isinstance(raw_model_fallback_reason, str) else None
        missing_models = list(getattr(pipeline.backend, "missing_models", []) or [])
        raw_scale_adapter = getattr(pipeline.backend, "scale_adapter", None)
        scale_adapter = raw_scale_adapter if isinstance(raw_scale_adapter, dict) else {"used": False}
        raw_performance_adapter = getattr(pipeline, "last_performance_adapter", None)
        performance_adapter = (
            raw_performance_adapter
            if isinstance(raw_performance_adapter, dict)
            else {"used": False}
        )
        raw_tiling = getattr(pipeline, "last_tiling", None)
        tiling = raw_tiling if isinstance(raw_tiling, dict) else {"used": False}

        # Build enhancement metadata (will be updated after export with actual file dimensions)
        enhancement_meta = {
            "scale_factor": job.scale_factor,
            "preset": job.preset.name,
            "enhancement_mode": job.enhancement_mode.value,
            "processing_mode": job.processing_mode.value,
            "processing_profile": "Quality Mode" if not performance_adapter.get("used") else "Fast Mode",
            "backend_selected": job.backend_selected,
            "backend": getattr(pipeline.backend, "backend_type", None),
            "provider_used": provider_used,
            "model": model_actual,
            "model_requested": model_requested,
            "model_actual": model_actual,
            "model_type": model_type,
            "model_strategy": model_strategy,
            "model_candidates": model_candidates,
            "model_routing_reason": model_routing_reason,
            "model_fallback_used": model_fallback_used,
            "model_fallback_reason": model_fallback_reason,
            "scale_adapter": scale_adapter,
            "performance_adapter": performance_adapter,
            "tiling": tiling,
            "detected_image_type": getattr(job, "detected_image_type", None),
            "resolved_preset": getattr(job, "resolved_preset", job.preset.name),
            "resolved_model": model_actual,
            "portrait_safe_mode": bool(getattr(job, "portrait_safe_mode", getattr(job.preset, "face_safe", False))),
            "face_safe_pipeline_used": bool(getattr(job, "face_safe_pipeline_used", getattr(job.preset, "face_safe", False))),
            "face_detection": getattr(job, "face_detection", None),
            "rejected_candidates": list(getattr(job, "rejected_candidates", []) or []),
            "manual_zoom_warning": bool(getattr(job, "portrait_safe_mode", getattr(job.preset, "face_safe", False))),
            "auto_best": getattr(job, "auto_best", None),
            "missing_models": missing_models,
            "download_attempted": bool(getattr(pipeline.backend, "download_attempted", False)),
            "download_success": bool(getattr(pipeline.backend, "download_success", False)),
            "download_failed_reason": getattr(pipeline.backend, "download_failed_reason", None),
            "is_real_enhancer": is_real_enhancer,
            "fallback_used": fallback_used,
            "fallback_reason": fallback_reason,
            "input_size": {
                "width": int(image_np.shape[1]),
                "height": int(image_np.shape[0])
            },
            "output_size": {
                "width": int(result_np.shape[1]),
                "height": int(result_np.shape[0])
            },
        }

        success_status = self._status_for_success(
            job=job,
            model_type=model_type,
            is_real_enhancer=is_real_enhancer,
            fallback_used=fallback_used,
            quality_report=quality_report,
        )
        enhancement_meta["status"] = success_status.value

        # Export hasil. Exporter reopens the physical file and validates it
        # before the job can be marked successful.
        try:
            exporter = Exporter()
            output_path = exporter.export(
                result_np,
                job.source_path,
                self.export_config,
                quality_report=quality_report,
                enhancement_meta=enhancement_meta,
                enforce_saved_validation=True,
            )
            job.output_path = output_path
        except ExportValidationError:
            raise
        except Exception as exc:
            raise RuntimeError(f"Gagal export: {exc}") from exc

        logger.info("Exported and validated output path: %s", output_path)
        self.queue_manager.job_progress.emit(job.job_id, 80)
        final_status_value = str(enhancement_meta.get("status") or success_status.value)
        try:
            job.status = JobStatus(final_status_value)
        except ValueError:
            job.status = success_status
        self.queue_manager.job_progress.emit(job.job_id, 100)
        self.queue_manager.job_completed.emit(job.job_id)
        logger.info("Job %s selesai. Output: %s", job.job_id, job.output_path)
        return

    def _status_for_success(
        self,
        job: Job,
        model_type: str,
        is_real_enhancer: bool,
        fallback_used: bool,
        quality_report: object = None,
    ) -> JobStatus:
        """Map successful execution to explicit, user-visible queue status."""
        if fallback_used:
            return JobStatus.FALLBACK_RESIZE
        if model_type == "resize" and job.processing_mode == ProcessingMode.RESIZE_ONLY:
            return JobStatus.COMPLETED_RESIZE_ONLY
        if is_real_enhancer:
            deltas = [
                getattr(quality_report, "sharpness_delta", None),
                getattr(quality_report, "edge_detail_delta", None),
                getattr(quality_report, "texture_delta", None),
            ]
            if all(isinstance(delta, (int, float)) for delta in deltas):
                avg_delta = sum(float(delta) for delta in deltas) / len(deltas)
                if avg_delta < 10.0:
                    return JobStatus.COMPLETED_AI_MODERATE
            verdict = str(getattr(quality_report, "verdict", ""))
            if verdict in {"WEAK", "MODERATE", "AI_ENHANCED_LOW_QUALITY"}:
                return JobStatus.COMPLETED_AI_MODERATE
            return JobStatus.COMPLETED_AI
        return JobStatus.FALLBACK_RESIZE

    def _check_resources(self, image_np: "np.ndarray", job: Job) -> None:
        """Task 4.5: Estimasi resource dan emit warning jika > 80% threshold."""
        try:
            backend_type = getattr(self.pipeline.backend, "backend_type", "onnx_cpu")
            estimate: MemoryEstimate = TileManager().estimate_memory(
                image_shape=image_np.shape,
                scale=job.scale_factor,
                backend=str(backend_type),
            )

            # Selalu warn untuk scale 8x
            if job.scale_factor == 8 or estimate.exceeds_threshold:
                msg = estimate.recommendation
                self.queue_manager.resource_warning.emit(job.job_id, msg)
                logger.warning("Resource warning job %s: %s", job.job_id, msg)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Resource estimation gagal: %s", exc)

    def _mark_failed(
        self,
        job: Job,
        error_message: str,
        status: JobStatus = JobStatus.FAILED,
    ) -> None:
        """Tandai job sebagai FAILED dan emit signal."""
        job.status = status
        job.error_message = error_message

        # Log via Logger singleton
        try:
            from utils.logger import get_logger
            get_logger().log_error(
                job_id=job.job_id,
                filename=str(job.source_path.name),
                error_type=status.value,
                message=error_message,
                backend=str(getattr(self.pipeline.backend, "backend_type", "unknown")),
                preset=job.preset.name,
            )
        except Exception:  # noqa: BLE001
            pass

        self.queue_manager.job_failed.emit(job.job_id, error_message)
        logger.error("[STATUS] %s", status.value)
        logger.error("Job %s gagal: %s", job.job_id, error_message)


# ---------------------------------------------------------------------------
# QueueManager
# ---------------------------------------------------------------------------

class QueueManager(QObject):
    """
    Mengelola antrian Job dan mengeksekusinya via QThreadPool.

    Signals (Task 4.1):
        job_progress(job_id, percent)   — progress per-file
        job_completed(job_id)           — job selesai
        job_failed(job_id, error_msg)   — job gagal
        batch_progress(completed, total)— progress keseluruhan batch
        resource_warning(job_id, msg)   — peringatan resource (Task 4.5)
        backend_fallback(orig, fallback)— notifikasi fallback backend (Task 4.6)

    Req 9.3: sequential atau parallel berdasarkan hardware (via QThreadPool)
    Req 9.4: progress diupdate per-job dan per-batch
    Req 9.5: job failure tidak menghentikan batch
    Req 9.6: retry, clear completed, stop after current, cancel
    Req 9.7: persist dan restore queue state
    """

    # Signals — Task 4.1
    job_progress = Signal(str, int)        # job_id, percent
    job_completed = Signal(str)            # job_id
    job_failed = Signal(str, str)          # job_id, error_message
    batch_progress = Signal(int, int)      # completed, total
    resource_warning = Signal(str, str)    # job_id, message  (Task 4.5)
    backend_fallback = Signal(str, str)    # original_backend, fallback_backend (Task 4.6)

    def __init__(
        self,
        state_path: Optional[Path] = None,
        preset_registry: object = None,
    ) -> None:
        super().__init__()
        self._jobs: list[Job] = []
        self._stop_flag: bool = False
        self._cancelled_jobs: set[str] = set()
        self._state_path: Path = state_path or _resolve_state_path()
        self._preset_registry = preset_registry

        # Counters untuk batch_progress
        self._completed_count: int = 0
        self._total_count: int = 0

        # Hubungkan internal signals untuk update batch_progress
        self.job_completed.connect(self._on_job_done)
        self.job_failed.connect(self._on_job_done_with_error)

    # ------------------------------------------------------------------
    # Task 4.1 — Queue management
    # ------------------------------------------------------------------

    def add_job(self, job: Job) -> None:
        """Tambahkan job ke antrian."""
        self._jobs.append(job)
        logger.debug("Job ditambahkan: %s (%s)", job.job_id, job.source_path.name)

    def get_jobs(self) -> list[Job]:
        """Kembalikan salinan list semua job."""
        return list(self._jobs)

    # ------------------------------------------------------------------
    # Task 4.2 — Batch execution via QThreadPool
    # ------------------------------------------------------------------

    def start_batch(
        self,
        pipeline_factory=None,
        export_config: Optional["ExportConfig"] = None,
        tile_config: Optional[TileConfig] = None,
        cpu_pipeline_factory=None,
    ) -> None:
        """
        Mulai eksekusi batch — submit semua PENDING jobs ke QThreadPool.

        Args:
            pipeline_factory: callable(job) → Pipeline; jika None, job dilewati.
            export_config: konfigurasi export untuk semua job.
            tile_config: konfigurasi tiling; default TileConfig().
            cpu_pipeline_factory: callable(job) → Pipeline untuk CPU fallback.
        """
        self._stop_flag = False
        pending = [j for j in self._jobs if j.status == JobStatus.PENDING]
        self._total_count = len(pending)
        self._completed_count = 0

        if not pending:
            logger.info("Tidak ada job PENDING untuk diproses.")
            return

        pool = QThreadPool.globalInstance()
        
        # BUGFIX: Optimize thread count untuk CPU backend processing
        # Kurangi QThreadPool threads untuk menghindari resource contention dengan ONNX threads
        # QThreadPool: 2-3 concurrent jobs optimal untuk CPU-bound tasks
        # ONNX Runtime: cpu_count - 1 threads untuk inference
        # Total: 2-3 job workers × (cpu_count - 1) ONNX threads = optimal tanpa over-subscription
        import os
        cpu_count = os.cpu_count() or 4
        
        # Gunakan 2-3 concurrent jobs untuk CPU backend (optimal untuk CPU-bound)
        # Untuk GPU backend, bisa lebih banyak karena GPU processing tidak compete untuk CPU
        optimal_threads = min(3, max(1, cpu_count // 4))
        pool.setMaxThreadCount(optimal_threads)
        
        logger.info(
            "Memulai batch: %d job, max threads: %d (CPU cores: %d)",
            len(pending),
            pool.maxThreadCount(),
            cpu_count,
        )

        for job in pending:
            if self._stop_flag:
                logger.info("stop_flag aktif, batch dihentikan setelah job saat ini.")
                break

            if job.job_id in self._cancelled_jobs:
                job.status = JobStatus.CANCELLED
                continue

            if pipeline_factory is None:
                logger.warning("pipeline_factory tidak disediakan, job %s dilewati.", job.job_id)
                continue

            if export_config is None:
                job.status = JobStatus.FAILED
                job.error_message = "export_config tidak disediakan"
                self.job_failed.emit(job.job_id, job.error_message)
                logger.error("Job %s dilewati: export_config tidak disediakan.", job.job_id)
                continue

            self.job_progress.emit(job.job_id, 0)

            try:
                pipeline = pipeline_factory(job)
                cpu_pipeline = None
                if cpu_pipeline_factory:
                    try:
                        cpu_pipeline = cpu_pipeline_factory(job)
                    except Exception as cpu_factory_exc:  # noqa: BLE001
                        logger.warning(
                            "CPU fallback pipeline unavailable for job %s: %s",
                            job.job_id,
                            cpu_factory_exc,
                        )
            except Exception as exc:  # noqa: BLE001
                if isinstance(exc, AIModelUnavailableError):
                    job.status = JobStatus.FAILED_MODEL_UNAVAILABLE
                elif isinstance(exc, BackendProviderError):
                    job.status = JobStatus.FAILED_BACKEND_ERROR
                else:
                    job.status = JobStatus.FAILED_RUNTIME_ERROR
                job.error_message = f"Gagal membuat pipeline: {exc}"
                self.job_failed.emit(job.job_id, job.error_message)
                logger.error("[STATUS] %s", job.status.value)
                logger.error("Job %s gagal sebelum worker mulai: %s", job.job_id, exc)
                continue

            worker = JobWorker(
                job=job,
                pipeline=pipeline,
                export_config=export_config,
                queue_manager=self,
                tile_config=tile_config or TileConfig(),
                cpu_pipeline=cpu_pipeline,
            )
            pool.start(worker)

        self.batch_progress.emit(self._completed_count, self._total_count)

    # ------------------------------------------------------------------
    # Task 4.3 — Queue actions
    # ------------------------------------------------------------------

    def stop_after_current(self) -> None:
        """Set stop_flag: job saat ini selesai, tidak ada job baru yang dimulai."""
        self._stop_flag = True
        logger.info("stop_after_current: batch akan berhenti setelah job saat ini.")

    def cancel_job(self, job_id: str) -> None:
        """Tandai job sebagai CANCELLED. Jika belum mulai, tidak akan diproses."""
        self._cancelled_jobs.add(job_id)
        for job in self._jobs:
            if job.job_id == job_id and job.status == JobStatus.PENDING:
                job.status = JobStatus.CANCELLED
                logger.info("Job %s di-cancel.", job_id)
                break

    def retry_job(self, job_id: str) -> None:
        """Reset job FAILED ke PENDING agar bisa diproses ulang."""
        for job in self._jobs:
            if job.job_id == job_id and job.status in FAILED_STATUSES:
                job.status = JobStatus.PENDING
                job.error_message = None
                # Hapus dari cancelled set jika ada
                self._cancelled_jobs.discard(job_id)
                logger.info("Job %s di-reset ke PENDING untuk retry.", job_id)
                break

    def clear_completed(self) -> None:
        """Hapus semua job dengan status COMPLETED dari antrian."""
        before = len(self._jobs)
        self._jobs = [j for j in self._jobs if j.status not in COMPLETED_STATUSES]
        removed = before - len(self._jobs)
        logger.info("clear_completed: %d job dihapus.", removed)

    # ------------------------------------------------------------------
    # Task 4.4 — Queue state persistence
    # ------------------------------------------------------------------

    def persist_state(self) -> None:
        """Simpan queue state ke JSON file.

        Serialisasi semua job (semua status) agar bisa di-restore.
        """
        try:
            data = [_serialize_job(j) for j in self._jobs]
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._state_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            logger.info("Queue state disimpan ke %s (%d job).", self._state_path, len(data))
        except Exception as exc:  # noqa: BLE001
            logger.error("Gagal menyimpan queue state: %s", exc)

    def restore_state(self) -> None:
        """Load queue state dari JSON file.

        Hanya restore job dengan status PENDING atau FAILED.
        Job COMPLETED/CANCELLED dilewati.
        """
        if not self._state_path.exists():
            logger.debug("Tidak ada queue state file di %s.", self._state_path)
            return

        try:
            with open(self._state_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            restored = 0
            for item in data:
                job = _deserialize_job(item, self._preset_registry)
                if job is not None:
                    self._jobs.append(job)
                    restored += 1

            logger.info(
                "Queue state di-restore dari %s: %d job di-restore.",
                self._state_path,
                restored,
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("Gagal me-restore queue state: %s", exc)

    # ------------------------------------------------------------------
    # Internal signal handlers
    # ------------------------------------------------------------------

    def _on_job_done(self, job_id: str) -> None:
        """Dipanggil saat job_completed emit — update batch_progress."""
        self._completed_count += 1
        self.batch_progress.emit(self._completed_count, self._total_count)

    def _on_job_done_with_error(self, job_id: str, error_msg: str) -> None:
        """Dipanggil saat job_failed emit — update batch_progress (Req 9.5)."""
        self._completed_count += 1
        self.batch_progress.emit(self._completed_count, self._total_count)

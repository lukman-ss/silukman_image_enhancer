"""MainWindow — top-level application window for Image Enchanter.

Task 5.1: toolbar, batch panel, preview panel, settings panel, status bar
Task 5.5: progress bar and job status updated at least every 2 seconds via Qt signals
Task 5.6: "View Log" button opens log file in default text editor
Task 5.7: non-blocking warnings via NotificationBar
Task 5.8: Analyzer result display before processing starts

Layout:
┌─────────────────────────────────────────────────────────────┐
│  Toolbar (Start Batch, Stop, View Log)                      │
├──────────────────────┬──────────────────────────────────────┤
│  BatchPanel          │  PreviewPanel                        │
│  (left, 40% width)   │  (right, 60% width)                  │
├──────────────────────┴──────────────────────────────────────┤
│  SettingsPanel (bottom, collapsible)                        │
├─────────────────────────────────────────────────────────────┤
│  NotificationBar                                            │
│  Status Bar (progress bar + status text)                    │
└─────────────────────────────────────────────────────────────┘

Req 15.1: UI thread must remain responsive during processing
Req 15.2: Progress bar and job status updated at least every 2 seconds
Req 15.4: App startup and main window display within 5 seconds
Req 14.4: "View Log" button opens log file in default text editor
"""
from __future__ import annotations

import json
import logging
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Optional, TYPE_CHECKING

from app.models import (
    EnhancementMode,
    Job,
    JobStatus,
    ProcessingMode,
    TileConfig,
)
from app.preset_registry import PresetRegistry
from app.queue_manager import QueueManager
from utils.logger import get_logger

if TYPE_CHECKING:
    from app.models import AnalysisResult

logger = logging.getLogger(__name__)

if True:
    from PySide6.QtWidgets import (
        QMainWindow,
        QWidget,
        QVBoxLayout,
        QHBoxLayout,
        QSplitter,
        QToolBar,
        QStatusBar,
        QProgressBar,
        QLabel,
        QPushButton,
        QSizePolicy,
        QMessageBox,
        QDialog,
        QDialogButtonBox,
        QFormLayout,
    )
    from PySide6.QtCore import Qt, QTimer, Signal, QObject
    from PySide6.QtGui import QIcon, QKeySequence, QAction, QPixmap

    _PYSIDE6_AVAILABLE = True  # always True
if False:
    _PYSIDE6_AVAILABLE = False

    class Signal:  # type: ignore[no-redef]
        def __init__(self, *args: object) -> None:
            self._callbacks: list = []

        def emit(self, *args: object) -> None:
            for cb in self._callbacks:
                try:
                    cb(*args)
                except Exception:
                    pass

        def connect(self, callback: object) -> None:
            self._callbacks.append(callback)

    class QMainWindow:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            pass


if _PYSIDE6_AVAILABLE:
    from ui.batch_panel import BatchPanel
    from ui.preview_panel import PreviewPanel
    from ui.settings_panel import SettingsPanel
    from ui.notification_bar import NotificationBar, NotificationLevel
    from ui.enhancement_report_panel import EnhancementReportPanel

    class _AnalyzerResultDialog(QDialog):
        """Dialog showing Analyzer recommended mode and preset (Task 5.8, Req 4.3)."""

        def __init__(self, result: "AnalysisResult", parent=None):
            super().__init__(parent)
            self.setWindowTitle("Analyzer Recommendation")
            self.setMinimumWidth(380)
            self._accepted_override = False

            layout = QVBoxLayout(self)

            info = QLabel(
                "Analyzer telah menganalisis gambar dan merekomendasikan konfigurasi berikut:"
            )
            info.setWordWrap(True)
            layout.addWidget(info)

            form = QFormLayout()
            form.addRow("Enhancement Mode:", QLabel(result.recommended_mode.value.replace("_", " ").title()))
            form.addRow("Preset:", QLabel(result.recommended_preset.name))
            form.addRow("Noise Level:", QLabel(f"{result.noise_level:.2f}"))
            form.addRow("Blur Level:", QLabel(f"{result.blur_level:.2f}"))
            form.addRow("Artifact Level:", QLabel(f"{result.artifact_level:.2f}"))
            form.addRow("Image Type:", QLabel(result.image_type))
            layout.addLayout(form)

            buttons = QDialogButtonBox()
            self._accept_btn = buttons.addButton("Gunakan Rekomendasi", QDialogButtonBox.ButtonRole.AcceptRole)
            self._override_btn = buttons.addButton("Override Manual", QDialogButtonBox.ButtonRole.RejectRole)
            buttons.accepted.connect(self.accept)
            buttons.rejected.connect(self._on_override)
            layout.addWidget(buttons)

        def _on_override(self) -> None:
            self._accepted_override = True
            self.reject()

        def user_wants_override(self) -> bool:
            return self._accepted_override

    class MainWindow(QMainWindow):
        """Main application window.

        Req 15.1: UI thread stays responsive (all processing in QThreadPool workers)
        Req 15.2: Progress updated via Qt signals (at least every 2 seconds)
        Req 15.4: Startup within 5 seconds (lazy loading, no model pre-load)
        Req 14.4: View Log button opens log file in default text editor
        """

        def __init__(self, parent=None):
            super().__init__(parent)
            self._preset_registry = PresetRegistry()
            self._queue_manager = QueueManager(preset_registry=self._preset_registry)
            self._logger = get_logger()
            from inference.registry import BackendRegistry
            self._backend_registry = BackendRegistry()

            self.setWindowTitle("Image Enchanter")
            self.setMinimumSize(1024, 680)

            self._setup_ui()
            self._connect_queue_signals()

        # ------------------------------------------------------------------
        # UI construction
        # ------------------------------------------------------------------

        def _setup_ui(self) -> None:
            # Central widget
            central = QWidget()
            self.setCentralWidget(central)
            main_layout = QVBoxLayout(central)
            main_layout.setContentsMargins(4, 4, 4, 4)
            main_layout.setSpacing(4)

            # Toolbar
            self._build_toolbar()

            # Main content splitter (horizontal: batch | preview+report)
            h_splitter = QSplitter(Qt.Orientation.Horizontal)

            self._batch_panel = BatchPanel(queue_manager=self._queue_manager)
            
            # Right side: preview and report in vertical splitter
            right_splitter = QSplitter(Qt.Orientation.Vertical)
            self._preview_panel = PreviewPanel()
            self._report_panel = EnhancementReportPanel()
            self._report_panel.setMaximumHeight(350)
            
            right_splitter.addWidget(self._preview_panel)
            right_splitter.addWidget(self._report_panel)
            right_splitter.setSizes([500, 250])
            right_splitter.setStretchFactor(0, 3)
            right_splitter.setStretchFactor(1, 1)

            h_splitter.addWidget(self._batch_panel)
            h_splitter.addWidget(right_splitter)
            # 40% / 60% split
            h_splitter.setSizes([400, 600])
            h_splitter.setStretchFactor(0, 2)
            h_splitter.setStretchFactor(1, 3)

            # Vertical splitter (top: batch+preview | bottom: settings)
            v_splitter = QSplitter(Qt.Orientation.Vertical)
            v_splitter.addWidget(h_splitter)

            self._settings_panel = SettingsPanel(preset_registry=self._preset_registry)
            self._settings_panel.setMaximumHeight(280)
            v_splitter.addWidget(self._settings_panel)
            v_splitter.setSizes([500, 220])
            v_splitter.setStretchFactor(0, 3)
            v_splitter.setStretchFactor(1, 1)

            main_layout.addWidget(v_splitter)

            # Notification bar (non-blocking, Task 5.7)
            self._notification_bar = NotificationBar()
            main_layout.addWidget(self._notification_bar)

            # Status bar with progress (Task 5.5)
            self._build_status_bar()

            # Connect panel signals
            self._connect_panel_signals()

        def _build_toolbar(self) -> None:
            toolbar = QToolBar("Main Toolbar")
            toolbar.setMovable(False)
            self.addToolBar(toolbar)

            # Start Batch
            self._action_start = QAction("Start Batch", self)
            self._action_start.setToolTip("Start processing all pending jobs")
            self._action_start.triggered.connect(self._on_start_batch)
            toolbar.addAction(self._action_start)

            # Stop
            self._action_stop = QAction("Stop", self)
            self._action_stop.setToolTip("Stop after current job completes")
            self._action_stop.triggered.connect(self._on_stop_batch)
            toolbar.addAction(self._action_stop)

            toolbar.addSeparator()

            # View Log (Task 5.6, Req 14.4)
            self._action_view_log = QAction("View Log", self)
            self._action_view_log.setToolTip("Open log file in default text editor")
            self._action_view_log.triggered.connect(self._on_view_log)
            toolbar.addAction(self._action_view_log)

            toolbar.addSeparator()

            # Settings toggle
            self._action_settings = QAction("Settings", self)
            self._action_settings.setToolTip("Toggle settings panel")
            self._action_settings.setCheckable(True)
            self._action_settings.setChecked(True)
            toolbar.addAction(self._action_settings)

        def _build_status_bar(self) -> None:
            """Build status bar with progress bar and status text (Task 5.5)."""
            status_bar = QStatusBar()
            self.setStatusBar(status_bar)

            self._status_label = QLabel("Ready")
            self._status_label.setMinimumWidth(200)

            self._progress_bar = QProgressBar()
            self._progress_bar.setRange(0, 100)
            self._progress_bar.setValue(0)
            self._progress_bar.setFixedWidth(200)
            self._progress_bar.setTextVisible(True)
            self._progress_bar.setVisible(False)

            status_bar.addWidget(self._status_label)
            status_bar.addPermanentWidget(self._progress_bar)

        # ------------------------------------------------------------------
        # Signal connections
        # ------------------------------------------------------------------

        def _connect_queue_signals(self) -> None:
            """Connect QueueManager signals to UI updates (Req 15.2)."""
            qm = self._queue_manager
            qm.batch_progress.connect(self._on_batch_progress)
            qm.job_completed.connect(self._on_job_completed)
            qm.job_failed.connect(self._on_job_failed)
            qm.backend_fallback.connect(self._on_backend_fallback)
            qm.resource_warning.connect(self._on_resource_warning)

        def _connect_panel_signals(self) -> None:
            """Connect BatchPanel and SettingsPanel signals."""
            bp = self._batch_panel
            bp.files_dropped.connect(self._on_files_dropped)
            bp.start_requested.connect(self._on_start_batch)
            bp.stop_requested.connect(self._on_stop_batch)
            bp.cancel_selected_requested.connect(self._on_cancel_selected)
            bp.retry_failed_requested.connect(self._on_retry_failed)
            bp.clear_completed_requested.connect(self._on_clear_completed)

            sp = self._settings_panel
            sp.scale_8x_selected.connect(self._on_scale_8x_selected)
            sp.scale_changed.connect(self._on_processing_settings_changed)
            sp.mode_changed.connect(self._on_processing_settings_changed)
            sp.processing_mode_changed.connect(self._on_processing_settings_changed)
            sp.strict_ai_mode_changed.connect(self._on_processing_settings_changed)
            sp.preset_changed.connect(self._on_processing_settings_changed)

        # ------------------------------------------------------------------
        # Toolbar / button handlers
        # ------------------------------------------------------------------

        def _on_start_batch(self) -> None:
            """Start batch processing (Req 15.1 — non-blocking via QThreadPool)."""
            self._status_label.setText("Processing batch…")
            self._progress_bar.setVisible(True)
            self._progress_bar.setValue(0)
            self._sync_pending_jobs_with_current_settings()
            export_config = self._settings_panel.get_export_config()
            tile_config = self._settings_panel.get_tile_config()
            
            backend_type = self._settings_panel.get_backend_type()

            def pipeline_factory(job: Job):
                return self._create_pipeline(job, backend_type)

            def cpu_pipeline_factory(job: Job):
                return self._create_pipeline(job, "onnx_cpu")
            cpu_pipeline_factory = None if backend_type == "onnx_cpu" else cpu_pipeline_factory
            
            self._queue_manager.start_batch(
                pipeline_factory=pipeline_factory,
                export_config=export_config,
                tile_config=tile_config,
                cpu_pipeline_factory=cpu_pipeline_factory,
            )

        def _on_processing_settings_changed(self, *args: object) -> None:
            """Keep queued-but-not-started jobs aligned with the active settings."""
            self._sync_pending_jobs_with_current_settings()

        def _sync_pending_jobs_with_current_settings(self) -> None:
            """Apply current processing settings to every pending job in the queue."""
            preset_name = self._settings_panel.get_preset_name()
            preset = self._preset_registry.get(preset_name)
            scale = self._settings_panel.get_scale_factor()
            mode = self._settings_panel.get_enhancement_mode()
            processing_mode = self._settings_panel.get_processing_mode()
            strict_ai_mode = self._settings_panel.get_strict_ai_mode()
            backend_selected = self._settings_panel.get_backend_type()

            for job in self._queue_manager.get_jobs():
                if job.status != JobStatus.PENDING:
                    continue
                changed = (
                    job.preset.name != preset.name
                    or job.scale_factor != scale
                    or job.enhancement_mode != mode
                    or job.processing_mode != processing_mode
                    or job.strict_ai_mode != strict_ai_mode
                    or job.backend_selected != backend_selected
                )
                if not changed:
                    continue

                logger.info(
                    "Updating pending job %s settings: preset=%s scale=%sx mode=%s",
                    job.job_id,
                    preset.name,
                    scale,
                    mode.value,
                )
                job.preset = preset
                job.scale_factor = scale
                job.enhancement_mode = mode
                job.processing_mode = processing_mode
                job.strict_ai_mode = strict_ai_mode
                job.backend_selected = backend_selected
                job.model_requested = preset.model_id
                self._batch_panel.update_job_preset(job.job_id, preset.name)

        def _create_pipeline(self, job: Job, backend_type: str):
            """Create a pipeline using the same backend name shown in the UI/report."""
            from app.model_resolver import select_model
            from app.core.routing import choose_preset_for_image
            from app.preset_compatibility import normalize_image_type
            from app.preset_compatibility import IncompatiblePresetError, validate_preset_compatibility
            from pipeline.pipeline import Pipeline
            import numpy as np
            from PIL import Image as PILImage

            effective_preset = job.preset
            rejected_candidates = []
            try:
                from app.analyzer import Analyzer

                with PILImage.open(job.source_path) as pil_img:
                    analysis_image = np.array(pil_img.convert("RGB")).astype(np.float32) / 255.0
                analysis_result = Analyzer().analyze(analysis_image)
                resolved_name = choose_preset_for_image(
                    analysis_result.image_type,
                    None if job.preset.name == "Auto Best" else job.preset.name,
                    has_faces=analysis_result.has_faces,
                )
                auto_best_requested = job.preset.name == "Auto Best"
                if resolved_name != job.preset.name:
                    rejected_candidates.append({
                        "preset": job.preset.name,
                        "model": job.preset.model_id,
                        "reason": "portrait-safe routing selected a safer preset",
                    })
                    effective_preset = self._preset_registry.get(resolved_name)
                    job.preset = effective_preset
                    job.enhancement_mode = analysis_result.recommended_mode
                    job.model_requested = effective_preset.model_id
                validate_preset_compatibility(
                    effective_preset.name,
                    analysis_result.image_type,
                    has_faces=analysis_result.has_faces,
                )
                image_type_for_model = analysis_result.image_type
                job.detected_image_type = normalize_image_type(
                    analysis_result.image_type,
                    has_faces=analysis_result.has_faces,
                )
                job.portrait_safe_mode = bool(getattr(effective_preset, "face_safe", False))
                job.face_safe_pipeline_used = job.portrait_safe_mode
                job.face_detection = {
                    "detector_used": "haar_cascade",
                    "fallback_used": True,
                    "landmarks_detected": False,
                    "face_count": int(getattr(analysis_result, "face_count", 0) or 0),
                }
                job.rejected_candidates = rejected_candidates
                if job.preset.name == effective_preset.name:
                    job.resolved_preset = effective_preset.name
                if auto_best_requested:
                    job.auto_best = {
                        "enabled": True,
                        "detected_image_type": job.detected_image_type,
                        "tested_presets": ["Portrait Natural", "Portrait HD", "Photo Detail"] if analysis_result.has_faces else [effective_preset.name],
                        "selected_preset": effective_preset.name,
                        "selected_model": effective_preset.model_id,
                        "rejected_candidates": rejected_candidates,
                    }
            except IncompatiblePresetError:
                raise
            except Exception as exc:
                logger.warning("Image analysis for routing failed on %s: %s", job.source_path, exc)
                image_type_for_model = job.enhancement_mode.value

            model_path, actual_backend_type, model_config = select_model(
                preset=effective_preset,
                backend=backend_type,
                scale=job.scale_factor,
                model=effective_preset.model_id,
                image_type=image_type_for_model,
                allow_fallback=(
                    job.processing_mode in {ProcessingMode.RESIZE_ONLY, ProcessingMode.PREVIEW}
                    or not job.strict_ai_mode
                ),
                processing_mode=job.processing_mode,
                strict_ai_mode=job.strict_ai_mode,
            )

            model_backend = model_config.get("backend")
            actual_backend_type = str(model_backend or actual_backend_type)
            if actual_backend_type != backend_type:
                logger.warning(
                    "Selected backend %s unavailable for strict AI; using real enhancer backend %s.",
                    backend_type,
                    actual_backend_type,
                )

            class LazyBackend:
                def __init__(self, selected_backend: str, path: str, config: dict) -> None:
                    self._selected_backend = selected_backend
                    self._path = path
                    self._config = config
                    self._backend = None

                @property
                def backend_type(self) -> str:
                    return self._selected_backend

                @property
                def model_id(self) -> str:
                    if self._backend is not None and hasattr(self._backend, "model_id"):
                        return str(self._backend.model_id)
                    return str(self._config.get("model_id") or "")

                @property
                def model_type(self) -> str:
                    return str(self._config.get("model_type") or "")

                @property
                def is_real_enhancer(self) -> bool:
                    return bool(self._config.get("is_real_enhancer", False))

                @property
                def fallback_used(self) -> bool:
                    return bool(self._config.get("fallback", False))

                @property
                def provider_used(self) -> str:
                    if self._backend is not None and hasattr(self._backend, "provider_used"):
                        return str(self._backend.provider_used)
                    return str(self._config.get("provider_used") or self._selected_backend)

                @property
                def model_requested(self) -> str:
                    return str(self._config.get("model_requested") or self.model_id)

                @property
                def model_actual(self) -> str:
                    if self._backend is not None and hasattr(self._backend, "model_actual"):
                        return str(self._backend.model_actual)
                    return str(self._config.get("model_actual") or self.model_id)

                @property
                def fallback_reason(self) -> str | None:
                    value = self._config.get("fallback_reason")
                    return str(value) if value else None

                @property
                def model_routing_reason(self) -> str | None:
                    value = self._config.get("model_routing_reason")
                    return str(value) if value else None

                @property
                def model_fallback_used(self) -> bool:
                    return bool(self._config.get("model_fallback_used", False))

                @property
                def model_fallback_reason(self) -> str | None:
                    value = self._config.get("model_fallback_reason")
                    return str(value) if value else None

                @property
                def missing_models(self) -> list[str]:
                    value = self._config.get("missing_models") or []
                    return [str(item) for item in value]

                @property
                def download_attempted(self) -> bool:
                    return bool(self._config.get("download_attempted", False))

                @property
                def download_success(self) -> bool:
                    return bool(self._config.get("download_success", False))

                @property
                def download_failed_reason(self) -> str | None:
                    value = self._config.get("download_failed_reason")
                    return str(value) if value else None

                @property
                def preferred_tile_size(self) -> int:
                    return int(self._config.get("preferred_tile_size") or 0)

                @property
                def preferred_overlap(self) -> int:
                    return int(self._config.get("preferred_overlap") or 0)

                @property
                def post_sharpen_strength(self) -> float:
                    return float(self._config.get("post_sharpen_strength") or 0.0)

                @property
                def post_sharpen_radius(self) -> float:
                    return float(self._config.get("post_sharpen_radius") or 0.9)

                @property
                def post_detail_strength(self) -> float:
                    return float(self._config.get("post_detail_strength") or 0.0)

                @property
                def post_noise_control(self) -> float:
                    return float(self._config.get("post_noise_control") or 0.0)

                @property
                def scale(self) -> int:
                    return int(self._config.get("scale") or 2)

                @property
                def output_scale(self) -> int:
                    return int(self._config.get("output_scale") or self.scale)

                @property
                def native_scale(self) -> int:
                    return int(self._config.get("model_native_scale") or self.scale)

                @property
                def scale_adapter(self) -> dict:
                    value = self._config.get("scale_adapter") or {}
                    return dict(value) if isinstance(value, dict) else {"used": False}

                @property
                def scale_adapter_used(self) -> bool:
                    return bool(self.scale_adapter.get("used", False))

                @property
                def model_path(self) -> str:
                    return self._path

                def run(self, input_array):
                    if self._backend is None:
                        if self._selected_backend == "opencv_sr":
                            from inference.opencv_sr import OpenCVSRBackend

                            backend = OpenCVSRBackend()
                            backend.initialize(self._path, self._config)
                            self._backend = backend
                        else:
                            from inference.registry import BackendRegistry, BackendType

                            try:
                                backend_enum = BackendType(self._selected_backend)
                            except ValueError as exc:
                                raise RuntimeError(
                                    f"Backend tidak dikenal: {self._selected_backend}"
                                ) from exc
                            self._backend = BackendRegistry().get_or_initialize(
                                backend_enum,
                                self._path,
                                self._config,
                            )
                    return self._backend.run(input_array)

            backend = LazyBackend(
                actual_backend_type,
                model_path,
                model_config,
            )
            return Pipeline(effective_preset, backend)

        def _on_stop_batch(self) -> None:
            self._queue_manager.stop_after_current()
            self._status_label.setText("Stopping after current job…")

        def _on_view_log(self) -> None:
            """Open log file in default text editor (Task 5.6, Req 14.4)."""
            log_path = self._logger.get_log_file_path()
            if not log_path.exists():
                # Create empty log file so it can be opened
                log_path.parent.mkdir(parents=True, exist_ok=True)
                log_path.touch()

            try:
                if sys.platform == "win32":
                    import os
                    os.startfile(str(log_path))
                elif sys.platform == "darwin":
                    subprocess.Popen(["open", str(log_path)])
                else:
                    subprocess.Popen(["xdg-open", str(log_path)])
            except Exception as exc:
                QMessageBox.warning(
                    self,
                    "Cannot Open Log",
                    f"Tidak dapat membuka log file:\n{log_path}\n\nError: {exc}",
                )

        # ------------------------------------------------------------------
        # BatchPanel signal handlers
        # ------------------------------------------------------------------

        def _on_files_dropped(self, paths: list) -> None:
            """Add dropped files to queue (Req 9.1, 9.2)."""
            preset_name = self._settings_panel.get_preset_name()
            preset = self._preset_registry.get(preset_name)
            scale = self._settings_panel.get_scale_factor()
            mode = self._settings_panel.get_enhancement_mode()
            processing_mode = self._settings_panel.get_processing_mode()
            strict_ai_mode = self._settings_panel.get_strict_ai_mode()
            backend_selected = self._settings_panel.get_backend_type()

            for path in paths:
                job_id = str(uuid.uuid4())
                job = Job(
                    job_id=job_id,
                    source_path=Path(path),
                    preset=preset,
                    scale_factor=scale,
                    enhancement_mode=mode,
                    processing_mode=processing_mode,
                    strict_ai_mode=strict_ai_mode,
                    backend_selected=backend_selected,
                    model_requested=preset.model_id,
                )
                self._queue_manager.add_job(job)
                self._batch_panel.add_job_row(job_id, Path(path).name, preset_name)

            count = len(paths)
            self._status_label.setText(f"{count} file(s) added to queue.")
            if paths:
                pixmap = QPixmap(str(paths[0]))
                if not pixmap.isNull():
                    self._preview_panel.set_before_image(pixmap)
                self._report_panel.clear()

        def _on_cancel_selected(self, job_ids: list) -> None:
            for job_id in job_ids:
                self._queue_manager.cancel_job(job_id)

        def _on_retry_failed(self) -> None:
            for job in self._queue_manager.get_jobs():
                if job.status.value.startswith("failed"):
                    self._queue_manager.retry_job(job.job_id)
            self._status_label.setText("Failed jobs reset to pending.")

        def _on_clear_completed(self) -> None:
            self._queue_manager.clear_completed()
            self._batch_panel.remove_completed_rows()
            self._status_label.setText("Completed jobs cleared.")

        # ------------------------------------------------------------------
        # QueueManager signal handlers (Req 15.2)
        # ------------------------------------------------------------------

        def _on_batch_progress(self, completed: int, total: int) -> None:
            """Update overall progress bar (Req 15.2)."""
            if total > 0:
                pct = int(completed / total * 100)
                self._progress_bar.setValue(pct)
                self._status_label.setText(f"Processing: {completed}/{total} jobs")
            if completed == total and total > 0:
                self._progress_bar.setVisible(False)
                self._status_label.setText(f"Batch complete: {completed} job(s) processed.")

        def _on_job_completed(self, job_id: str) -> None:
            job = next((item for item in self._queue_manager.get_jobs() if item.job_id == job_id), None)
            if job is None or job.output_path is None:
                return

            logger.info("UI selected output file: %s", job.output_path)

            if job.source_path.exists():
                before_pixmap = QPixmap(str(job.source_path))
                if not before_pixmap.isNull():
                    self._preview_panel.set_before_image(before_pixmap)

            if job.output_path.exists():
                after_pixmap = QPixmap(str(job.output_path))
                if not after_pixmap.isNull():
                    self._preview_panel.set_after_image(after_pixmap)

            self._load_report_for_output(job.output_path)

        def _load_report_for_output(self, output_path: Path) -> None:
            """Load report sidecar tied to the exact output path shown in preview."""
            report_path = Path(str(output_path) + ".report.json")
            if not report_path.exists():
                logger.warning("Report sidecar not found for output file: %s", output_path)
                return

            try:
                report = json.loads(report_path.read_text(encoding="utf-8"))
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not load report sidecar %s: %s", report_path, exc)
                return

            input_size = report.get("input_size") or {}
            output_size = report.get("output_size") or {}
            self._report_panel.set_metadata(
                input_size=(int(input_size.get("width", 0)), int(input_size.get("height", 0))),
                output_size=(int(output_size.get("width", 0)), int(output_size.get("height", 0))),
                scale_factor=int(report.get("scale_factor") or 0),
                backend=str(report.get("backend") or ""),
                model=str(report.get("model") or ""),
                preset=str(report.get("preset") or ""),
                processing_time=0.0,
                model_type=str(report.get("model_type") or ""),
                is_real_enhancer=report.get("is_real_enhancer"),
                fallback_used=report.get("fallback_used"),
                provider=str(report.get("provider_used") or ""),
                model_requested=str(report.get("model_requested") or ""),
                model_actual=str(report.get("model_actual") or report.get("model") or ""),
                fallback_reason=report.get("fallback_reason"),
                saved_file_validation=report.get("saved_file_validation"),
                model_switch_reason=(
                    report.get("model_routing_reason")
                    or report.get("model_switch_reason")
                ),
            )

            quality_score = report.get("quality_score")
            if quality_score:
                from app.models import QualityReport

                notes = list(quality_score.get("notes") or [])
                final_verdict = report.get("final_verdict") or {}
                if isinstance(final_verdict, dict):
                    for key in ("label", "recommended_action"):
                        value = final_verdict.get(key)
                        if value and value not in notes:
                            notes.append(str(value))

                self._report_panel.set_quality_report(
                    QualityReport(
                        detail_score=float(quality_score.get("detail_score", 0.0)),
                        sharpness_score=float(quality_score.get("sharpness_score", 0.0)),
                        noise_score=float(quality_score.get("noise_score", 0.0)),
                        artifact_score=float(quality_score.get("artifact_score", 0.0)),
                        naturalness_score=float(quality_score.get("naturalness_score", 0.0)),
                        color_score=float(quality_score.get("color_score", 0.0)),
                        enhancement_score=float(quality_score.get("enhancement_score", 0.0)),
                        verdict=str(quality_score.get("verdict", "")),
                        notes=notes,
                    )
                )

        def _on_job_failed(self, job_id: str, error_msg: str) -> None:
            logger.error("UI job failed: %s - %s", job_id, error_msg)
            self._notification_bar.show_notification(
                f"Job gagal: {error_msg[:80]}",
                level=NotificationLevel.ERROR,
            )
            self._report_panel.set_error(error_msg)
            self._status_label.setText(f"Failed: {error_msg[:140]}")
            jobs = self._queue_manager.get_jobs()
            active = [job for job in jobs if job.status in (JobStatus.PENDING, JobStatus.RUNNING)]
            if not active:
                self._progress_bar.setVisible(False)
                self._status_label.setText("Batch finished with errors.")

        def _on_backend_fallback(self, original: str, fallback: str) -> None:
            """Show GPU fallback notification (Task 5.7, Req 2.4)."""
            self._notification_bar.show_gpu_fallback(original, fallback)

        def _on_resource_warning(self, job_id: str, message: str) -> None:
            """Show resource threshold warning (Task 5.7, Req 11.2)."""
            self._notification_bar.show_resource_warning(message)

        def _on_scale_8x_selected(self) -> None:
            """Show 8x scale warning (Task 5.7, Req 5.4)."""
            self._notification_bar.show_scale_8x_warning(
                ram_mb=0, vram_mb=0, output_mb=0
            )

        # ------------------------------------------------------------------
        # Task 5.8 — Analyzer result display
        # ------------------------------------------------------------------

        def show_analyzer_result(self, result: "AnalysisResult") -> bool:
            """Show Analyzer recommendation dialog before processing.

            Returns True if user accepted recommendation, False if they want to override.
            Req 4.3: display recommended mode and preset before processing begins.
            Req 4.4: user can override.
            """
            dialog = _AnalyzerResultDialog(result, parent=self)
            dialog.exec()
            if dialog.user_wants_override():
                return False
            # Apply recommendation to settings panel
            mode = result.recommended_mode
            preset_name = result.recommended_preset.name
            # Find and set mode in combo
            mode_combo = self._settings_panel._mode_combo
            for i in range(mode_combo.count()):
                if mode_combo.itemData(i) == mode:
                    mode_combo.setCurrentIndex(i)
                    break
            # Find and set preset in combo
            preset_combo = self._settings_panel._preset_combo
            for i in range(preset_combo.count()):
                if preset_combo.itemData(i) == preset_name:
                    preset_combo.setCurrentIndex(i)
                    break
            return True

        # ------------------------------------------------------------------
        # Window lifecycle
        # ------------------------------------------------------------------

        def closeEvent(self, event) -> None:
            """Persist queue state on close (Req 9.7)."""
            self._queue_manager.persist_state()
            super().closeEvent(event)

else:
    class MainWindow:  # type: ignore[no-redef]
        """Stub MainWindow for environments without PySide6."""

        def __init__(self, parent=None):
            self._preset_registry = PresetRegistry()
            self._queue_manager = QueueManager(preset_registry=self._preset_registry)
            self._logger = get_logger()

        def show(self) -> None:
            pass

        def show_analyzer_result(self, result) -> bool:
            return True

        def closeEvent(self, event) -> None:
            self._queue_manager.persist_state()

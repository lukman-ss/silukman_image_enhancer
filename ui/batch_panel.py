"""BatchPanel — drag-and-drop queue table with per-job status and progress.

Task 5.2:
  - QTableWidget: File, Status, Progress, Preset columns
  - Drag-and-drop: accept file/folder drops, add to queue
  - Buttons: Start, Stop After Current, Cancel Selected, Retry Failed, Clear Completed
  - Connect to QueueManager signals for live updates

Req 9.1: drag-and-drop files/folders
Req 9.2: queue table with per-job status
Req 15.2: progress updated at least every 2 seconds
"""
from __future__ import annotations

import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from app.queue_manager import QueueManager
    from app.models import Preset

if True:
    from PySide6.QtWidgets import (
        QWidget,
        QVBoxLayout,
        QHBoxLayout,
        QTableWidget,
        QTableWidgetItem,
        QPushButton,
        QHeaderView,
        QAbstractItemView,
        QProgressBar,
        QLabel,
        QSizePolicy,
        QMessageBox,
    )
    from PySide6.QtCore import Qt, Signal, QUrl
    from PySide6.QtGui import QDragEnterEvent, QDropEvent, QColor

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

    class QWidget:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            pass


# Supported image extensions (Req 17.1)
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif"}

# Table column indices
COL_FILE = 0
COL_STATUS = 1
COL_PROGRESS = 2
COL_PRESET = 3

# Status color map
_STATUS_COLORS = {
    "pending": "#888888",
    "running": "#42a5f5",
    "completed": "#66bb6a",
    "completed_ai": "#43a047",
    "completed_ai_strong": "#1976d2",
    "completed_ai_moderate": "#fbc02d",
    "completed_ai_weak": "#f57c00",
    "completed_ai_not_better_than_resize": "#ef6c00",
    "fallback_resize": "#795548",
    "completed_resize_only": "#795548",
    "completed_with_fallback": "#f57c00",
    "failed": "#ef5350",
    "failed_export_validation": "#ef5350",
    "failed_model_load": "#ef5350",
    "failed_provider": "#ef5350",
    "failed_model_unavailable": "#ef5350",
    "failed_backend_error": "#ef5350",
    "failed_runtime_error": "#ef5350",
    "cancelled": "#bdbdbd",
}


if _PYSIDE6_AVAILABLE:
    class BatchPanel(QWidget):
        """Batch queue panel with drag-and-drop and per-job status.

        Signals:
            files_dropped(list[Path]): emitted when files are dropped onto the panel
            start_requested(): user clicked Start
            stop_requested(): user clicked Stop After Current
            cancel_selected_requested(list[str]): user clicked Cancel Selected (job_ids)
            retry_failed_requested(): user clicked Retry Failed
            clear_completed_requested(): user clicked Clear Completed
        """

        files_dropped = Signal(list)
        start_requested = Signal()
        stop_requested = Signal()
        cancel_selected_requested = Signal(list)
        retry_failed_requested = Signal()
        clear_completed_requested = Signal()

        def __init__(self, queue_manager: Optional["QueueManager"] = None, parent=None):
            super().__init__(parent)
            self._queue_manager = queue_manager
            # job_id → row index mapping
            self._job_row: dict[str, int] = {}
            self._setup_ui()
            self.setAcceptDrops(True)
            if queue_manager is not None:
                self._connect_signals(queue_manager)

        def _setup_ui(self) -> None:
            layout = QVBoxLayout(self)
            layout.setContentsMargins(4, 4, 4, 4)
            layout.setSpacing(4)

            # Header label
            header = QLabel("Batch Queue")
            header.setStyleSheet("font-weight: bold; font-size: 13px;")
            layout.addWidget(header)

            # Drop hint
            self._drop_hint = QLabel("Drag & drop files or folders here")
            self._drop_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self._drop_hint.setStyleSheet(
                "color: #888; border: 2px dashed #555; border-radius: 4px; padding: 8px;"
            )
            self._drop_hint.setFixedHeight(36)
            layout.addWidget(self._drop_hint)

            # Table
            self._table = QTableWidget(0, 4)
            self._table.setHorizontalHeaderLabels(["File", "Status", "Progress", "Preset"])
            self._table.horizontalHeader().setSectionResizeMode(COL_FILE, QHeaderView.ResizeMode.Stretch)
            self._table.horizontalHeader().setSectionResizeMode(COL_STATUS, QHeaderView.ResizeMode.ResizeToContents)
            self._table.horizontalHeader().setSectionResizeMode(COL_PROGRESS, QHeaderView.ResizeMode.Fixed)
            self._table.setColumnWidth(COL_PROGRESS, 100)
            self._table.horizontalHeader().setSectionResizeMode(COL_PRESET, QHeaderView.ResizeMode.ResizeToContents)
            self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
            self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
            self._table.setAlternatingRowColors(True)
            self._table.verticalHeader().setVisible(False)
            layout.addWidget(self._table)

            # Action buttons
            btn_layout = QHBoxLayout()
            btn_layout.setSpacing(4)

            self._btn_start = QPushButton("Start")
            self._btn_start.setToolTip("Start batch processing")
            self._btn_start.clicked.connect(self.start_requested.emit)

            self._btn_stop = QPushButton("Stop After Current")
            self._btn_stop.setToolTip("Finish current job then stop")
            self._btn_stop.clicked.connect(self.stop_requested.emit)

            self._btn_cancel = QPushButton("Cancel Selected")
            self._btn_cancel.setToolTip("Cancel selected jobs")
            self._btn_cancel.clicked.connect(self._on_cancel_selected)

            self._btn_retry = QPushButton("Retry Failed")
            self._btn_retry.setToolTip("Retry all failed jobs")
            self._btn_retry.clicked.connect(self.retry_failed_requested.emit)

            self._btn_clear = QPushButton("Clear Completed")
            self._btn_clear.setToolTip("Remove completed jobs from list")
            self._btn_clear.clicked.connect(self.clear_completed_requested.emit)

            for btn in (
                self._btn_start,
                self._btn_stop,
                self._btn_cancel,
                self._btn_retry,
                self._btn_clear,
            ):
                btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
                btn_layout.addWidget(btn)

            layout.addLayout(btn_layout)

        def _connect_signals(self, qm: "QueueManager") -> None:
            """Connect QueueManager signals for live updates (Req 15.2)."""
            qm.job_progress.connect(self._on_job_progress)
            qm.job_completed.connect(self._on_job_completed)
            qm.job_failed.connect(self._on_job_failed)

        # ------------------------------------------------------------------
        # Public API
        # ------------------------------------------------------------------

        def add_job_row(self, job_id: str, filename: str, preset_name: str) -> None:
            """Add a new row to the table for a job."""
            row = self._table.rowCount()
            self._table.insertRow(row)
            self._job_row[job_id] = row

            self._table.setItem(row, COL_FILE, QTableWidgetItem(filename))
            self._table.item(row, COL_FILE).setData(Qt.ItemDataRole.UserRole, job_id)
            status_item = QTableWidgetItem("pending")
            status_item.setForeground(QColor(_STATUS_COLORS["pending"]))
            self._table.setItem(row, COL_STATUS, status_item)

            # Progress bar in cell
            progress_bar = QProgressBar()
            progress_bar.setRange(0, 100)
            progress_bar.setValue(0)
            progress_bar.setTextVisible(True)
            self._table.setCellWidget(row, COL_PROGRESS, progress_bar)

            self._table.setItem(row, COL_PRESET, QTableWidgetItem(preset_name))

        def update_job_preset(self, job_id: str, preset_name: str) -> None:
            """Update the preset text for an existing job row."""
            row = self._job_row.get(job_id)
            if row is None:
                return
            item = self._table.item(row, COL_PRESET)
            if item is None:
                self._table.setItem(row, COL_PRESET, QTableWidgetItem(preset_name))
            else:
                item.setText(preset_name)

        def clear_all_rows(self) -> None:
            """Remove all rows from the table."""
            self._table.setRowCount(0)
            self._job_row.clear()

        def remove_completed_rows(self) -> None:
            """Remove rows whose status is 'completed'."""
            rows_to_remove = []
            for job_id, row in list(self._job_row.items()):
                item = self._table.item(row, COL_STATUS)
                if item and item.text().startswith("completed"):
                    rows_to_remove.append((job_id, row))

            # Remove in reverse order to preserve indices
            for job_id, row in sorted(rows_to_remove, key=lambda x: x[1], reverse=True):
                self._table.removeRow(row)
                del self._job_row[job_id]

            # Rebuild row index
            self._rebuild_row_index()

        def _rebuild_row_index(self) -> None:
            """Rebuild job_id → row mapping after row removals."""
            new_index: dict[str, int] = {}
            for job_id, _ in self._job_row.items():
                # Find the row by scanning the table (fallback)
                pass
            # Simpler: rebuild from scratch by scanning table items
            # We store job_id in item data
            self._job_row.clear()
            for row in range(self._table.rowCount()):
                item = self._table.item(row, COL_FILE)
                if item:
                    job_id = item.data(Qt.ItemDataRole.UserRole)
                    if job_id:
                        self._job_row[job_id] = row

        # ------------------------------------------------------------------
        # Drag-and-drop (Req 9.1, 9.2)
        # ------------------------------------------------------------------

        def dragEnterEvent(self, event: "QDragEnterEvent") -> None:
            if event.mimeData().hasUrls():
                event.acceptProposedAction()
                self._drop_hint.setStyleSheet(
                    "color: #42a5f5; border: 2px dashed #42a5f5; border-radius: 4px; padding: 8px;"
                )
            else:
                event.ignore()

        def dragLeaveEvent(self, event) -> None:
            self._drop_hint.setStyleSheet(
                "color: #888; border: 2px dashed #555; border-radius: 4px; padding: 8px;"
            )

        def dropEvent(self, event: "QDropEvent") -> None:
            self._drop_hint.setStyleSheet(
                "color: #888; border: 2px dashed #555; border-radius: 4px; padding: 8px;"
            )
            paths: list[Path] = []
            for url in event.mimeData().urls():
                local = url.toLocalFile()
                if not local:
                    continue
                p = Path(local)
                if p.is_dir():
                    # Add all supported files in folder (Req 9.2)
                    for child in sorted(p.rglob("*")):
                        if child.is_file() and child.suffix.lower() in SUPPORTED_EXTENSIONS:
                            paths.append(child)
                elif p.is_file():
                    if p.suffix.lower() in SUPPORTED_EXTENSIONS:
                        paths.append(p)
                    else:
                        # Unsupported format — show error (Req 17.2)
                        QMessageBox.warning(
                            self,
                            "Format Tidak Didukung",
                            f"Format '{p.suffix}' tidak didukung.\n"
                            "Format yang diterima: JPEG, PNG, WEBP, BMP, TIFF",
                        )

            if paths:
                self.files_dropped.emit(paths)
            event.acceptProposedAction()

        # ------------------------------------------------------------------
        # Signal handlers from QueueManager
        # ------------------------------------------------------------------

        def _on_job_progress(self, job_id: str, percent: int) -> None:
            """Update progress bar for a job (Req 15.2)."""
            row = self._job_row.get(job_id)
            if row is None:
                return
            widget = self._table.cellWidget(row, COL_PROGRESS)
            if isinstance(widget, QProgressBar):
                widget.setValue(percent)
            # Update status to running
            item = self._table.item(row, COL_STATUS)
            if item and item.text() == "pending":
                item.setText("running")
                item.setForeground(QColor(_STATUS_COLORS["running"]))

        def _on_job_completed(self, job_id: str) -> None:
            """Mark job row as completed."""
            row = self._job_row.get(job_id)
            if row is None:
                return
            status_text = "completed"
            if self._queue_manager is not None:
                for job in self._queue_manager.get_jobs():
                    if job.job_id == job_id:
                        status_text = job.status.value
                        break
            item = self._table.item(row, COL_STATUS)
            if item:
                item.setText(status_text)
                item.setForeground(QColor(_STATUS_COLORS.get(status_text, _STATUS_COLORS["completed"])))
            widget = self._table.cellWidget(row, COL_PROGRESS)
            if isinstance(widget, QProgressBar):
                widget.setValue(100)

        def _on_job_failed(self, job_id: str, error_msg: str) -> None:
            """Mark job row as failed."""
            row = self._job_row.get(job_id)
            if row is None:
                return
            status_text = "failed"
            if self._queue_manager is not None:
                for job in self._queue_manager.get_jobs():
                    if job.job_id == job_id:
                        status_text = job.status.value
                        break
            item = self._table.item(row, COL_STATUS)
            if item:
                item.setText(status_text)
                item.setForeground(QColor(_STATUS_COLORS.get(status_text, _STATUS_COLORS["failed"])))
                item.setToolTip(error_msg)
                item.setText(f"{status_text}: {error_msg[:60]}")
            file_item = self._table.item(row, COL_FILE)
            if file_item:
                file_item.setToolTip(error_msg)

        def _on_cancel_selected(self) -> None:
            """Collect selected job IDs and emit cancel signal."""
            selected_rows = {idx.row() for idx in self._table.selectedIndexes()}
            job_ids = [
                jid for jid, row in self._job_row.items() if row in selected_rows
            ]
            if job_ids:
                self.cancel_selected_requested.emit(job_ids)

else:
    class BatchPanel:  # type: ignore[no-redef]
        """Stub BatchPanel for environments without PySide6."""

        files_dropped = Signal(list)
        start_requested = Signal()
        stop_requested = Signal()
        cancel_selected_requested = Signal(list)
        retry_failed_requested = Signal()
        clear_completed_requested = Signal()

        def __init__(self, queue_manager=None, parent=None):
            self._queue_manager = queue_manager
            self._job_row: dict[str, int] = {}

        def add_job_row(self, job_id: str, filename: str, preset_name: str) -> None:
            pass

        def update_job_preset(self, job_id: str, preset_name: str) -> None:
            pass

        def clear_all_rows(self) -> None:
            pass

        def remove_completed_rows(self) -> None:
            pass

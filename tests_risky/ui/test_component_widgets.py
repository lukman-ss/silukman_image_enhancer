"""Direct component/widget tests that do not require pytest-qt."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

QtCore = pytest.importorskip("PySide6.QtCore")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from app.models import JobStatus, QualityReport
from ui.batch_panel import COL_PRESET, COL_PROGRESS, COL_STATUS, BatchPanel
from ui.enhancement_report_panel import EnhancementReportPanel
from ui.preview_panel import PreviewPanel
from ui.settings_panel import SettingsPanel


@pytest.fixture
def qapp():
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication(sys.argv)
    return app


def _combo_item_enabled(combo, value: str) -> bool:
    index = combo.findData(value)
    assert index >= 0, f"Missing combo item: {value}"
    return combo.model().item(index).isEnabled()


def test_settings_panel_release_options_are_selectable_or_disabled(qapp):
    panel = SettingsPanel()

    assert _combo_item_enabled(panel._backend_combo, "opencv_sr")
    assert _combo_item_enabled(panel._backend_combo, "onnx_directml")
    assert _combo_item_enabled(panel._backend_combo, "onnx_cpu")
    assert not _combo_item_enabled(panel._backend_combo, "pytorch_cuda")

    assert _combo_item_enabled(panel._preset_combo, "Fast Upscale")
    assert _combo_item_enabled(panel._preset_combo, "High Quality")
    assert _combo_item_enabled(panel._preset_combo, "Auto Best")
    assert not _combo_item_enabled(panel._preset_combo, "Anime Clean")
    assert not _combo_item_enabled(panel._preset_combo, "Text Safe")
    assert not _combo_item_enabled(panel._preset_combo, "Portrait Natural")


def test_settings_panel_getters_return_expected_defaults(qapp):
    panel = SettingsPanel()

    assert panel.get_backend_type() == "opencv_sr"
    assert panel.get_scale_factor() == 2
    assert panel.get_preset_name() == "Fast Upscale"
    assert panel.get_strict_ai_mode() is True
    assert panel.get_export_config().output_folder is None


def test_batch_panel_row_progress_failure_and_clear_completed(qapp):
    panel = BatchPanel()
    panel.add_job_row("job-1", "input-a.jpg", "Fast Upscale")
    panel.add_job_row("job-2", "input-b.jpg", "High Quality")

    assert panel._table.rowCount() == 2
    assert panel._table.item(0, COL_PRESET).text() == "Fast Upscale"

    panel.update_job_preset("job-1", "High Quality")
    assert panel._table.item(0, COL_PRESET).text() == "High Quality"

    panel._on_job_progress("job-1", 45)
    assert panel._table.item(0, COL_STATUS).text() == "running"
    assert panel._table.cellWidget(0, COL_PROGRESS).value() == 45

    panel._on_job_completed("job-1")
    assert panel._table.item(0, COL_STATUS).text() == "completed"
    assert panel._table.cellWidget(0, COL_PROGRESS).value() == 100

    panel._on_job_failed("job-2", "model missing")
    assert panel._table.item(1, COL_STATUS).text().startswith("failed")
    assert "model missing" in panel._table.item(1, COL_STATUS).toolTip()

    panel.remove_completed_rows()
    assert panel._table.rowCount() == 1
    assert panel._table.item(0, COL_PRESET).text() == "High Quality"
    assert panel._job_row == {"job-2": 0}


def test_batch_panel_uses_queue_job_status_on_completion(qapp):
    class Queue:
        def get_jobs(self):
            return [type("Job", (), {"job_id": "job-1", "status": JobStatus.COMPLETED_AI_STRONG})()]

    panel = BatchPanel()
    panel._queue_manager = Queue()
    panel.add_job_row("job-1", "input.jpg", "Fast Upscale")

    panel._on_job_completed("job-1")

    assert panel._table.item(0, COL_STATUS).text() == "completed_ai_strong"


def test_preview_panel_sets_arrays_zoom_and_crop_mode(qapp):
    panel = PreviewPanel()
    image = np.zeros((16, 24, 3), dtype=np.float32)

    panel.set_before_image_from_array(image)
    panel.set_after_image_from_array(image)

    assert panel._before_canvas._pixmap is not None
    assert panel._after_canvas._pixmap is not None

    panel._set_zoom(4.0)
    assert panel._before_canvas._zoom == 4.0
    assert panel._after_canvas._zoom == 4.0

    panel._btn_crop.setChecked(True)
    panel._on_crop_toggle(True)
    assert panel._before_canvas._mode == "crop"

    panel._before_canvas._crop_rect = QtCore.QRect(1, 2, 8, 9)
    panel._on_clear_crop()
    assert panel._before_canvas.get_crop_rect() is None
    assert panel._before_canvas._mode == "pan"
    assert not panel._btn_crop.isChecked()


def test_enhancement_report_panel_metadata_quality_and_clear(qapp):
    panel = EnhancementReportPanel()
    panel.show()
    panel.set_metadata(
        input_size=(100, 80),
        output_size=(200, 160),
        scale_factor=2,
        backend="onnx_directml",
        model="swinir_realworld_x2_onnx",
        preset="High Quality",
        processing_time=1.25,
        provider="DmlExecutionProvider",
    )

    assert panel._backend_label.text() == "onnx_directml"
    assert panel._provider_label.text() == "DmlExecutionProvider"
    assert panel._preset_label.text() == "High Quality"

    report = QualityReport(
        detail_score=8.0,
        sharpness_score=7.0,
        noise_score=6.0,
        artifact_score=5.0,
        naturalness_score=8.0,
        color_score=9.0,
        enhancement_score=8.5,
        verdict="FAILED_FAKE_ENHANCEMENT",
        notes=["dimension mismatch"],
    )
    panel.set_quality_report(report)

    assert panel._verdict_label.text() == "FAILED_FAKE_ENHANCEMENT"
    assert panel._warning_banner.isVisible()
    assert "dimension mismatch" in panel._notes_label.text()

    panel.clear()
    assert panel._backend_label.text() == "—"
    assert panel._provider_label.text() == "—"
    assert not panel._warning_banner.isVisible()

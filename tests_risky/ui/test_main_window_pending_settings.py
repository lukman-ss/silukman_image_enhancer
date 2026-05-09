"""Tests for syncing pending queue jobs with active processing settings."""
from __future__ import annotations

import os
import sys

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from app.models import EnhancementMode, Job
from ui.batch_panel import COL_PRESET
from ui.main_window import MainWindow


@pytest.fixture
def qapp():
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication(sys.argv)
    return app


def test_pending_job_uses_preset_selected_after_queueing(qapp, tmp_path):
    """Changing preset after queueing must update pending jobs before run."""
    window = MainWindow()
    try:
        fast = window._preset_registry.get("Fast Upscale")
        job = Job(
            job_id="job-1",
            source_path=tmp_path / "input.jpg",
            preset=fast,
            scale_factor=2,
            enhancement_mode=EnhancementMode.PHOTO,
        )
        window._queue_manager.add_job(job)
        window._batch_panel.add_job_row(job.job_id, "input.jpg", fast.name)

        preset_combo = window._settings_panel._preset_combo
        index = preset_combo.findData("High Quality")
        assert index >= 0

        preset_combo.setCurrentIndex(index)

        row = window._batch_panel._job_row[job.job_id]
        assert job.preset.name == "High Quality"
        assert job.preset.model_id == "swinir_realworld_x2_onnx"
        assert window._batch_panel._table.item(row, COL_PRESET).text() == "High Quality"
    finally:
        window.close()

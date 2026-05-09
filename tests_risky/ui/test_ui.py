"""UI tests (pytest-qt) — task 9.9.

Tests are skipped when PySide6 or pytest-qt is not installed.
"""
from __future__ import annotations

import uuid
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

try:
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication
    _PYSIDE6_AVAILABLE = True
except ImportError:
    _PYSIDE6_AVAILABLE = False

try:
    import pytestqt  # noqa: F401
    _PYTESTQT_AVAILABLE = True
except ImportError:
    _PYTESTQT_AVAILABLE = False

_QT_AVAILABLE = _PYSIDE6_AVAILABLE and _PYTESTQT_AVAILABLE
_skip_reason = "PySide6 and pytest-qt required for UI tests"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_jpeg(path: Path, h: int = 32, w: int = 32) -> Path:
    from PIL import Image as PILImage
    arr = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
    PILImage.fromarray(arr).save(path, format="JPEG")
    return path


# ---------------------------------------------------------------------------
# Task 9.9 — Progress update timing
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _QT_AVAILABLE, reason=_skip_reason)
def test_progress_signal_emitted_during_batch(qtbot, tmp_path):  # type: ignore[name-defined]
    """job_progress signal must be emitted at least once per job."""
    from app.models import (
        EnhancementMode, ExportConfig, Job, JobStatus,
        NamingMode, OutputFormat, OverwriteMode, TileConfig,
    )
    from app.preset_registry import PresetRegistry
    from app.queue_manager import QueueManager, JobWorker
    from pipeline.pipeline import Pipeline

    src = _make_jpeg(tmp_path / "input.jpg")
    backend = MagicMock()
    backend.backend_type = "onnx_cpu"
    backend.run.side_effect = lambda arr: arr.copy()

    preset = PresetRegistry().get("Fast Upscale")
    pipeline = Pipeline(preset=preset, backend=backend)
    export_config = ExportConfig(
        output_format=OutputFormat.PNG,
        output_folder=tmp_path / "out",
        naming_mode=NamingMode.SUFFIX,
        overwrite_mode=OverwriteMode.SUFFIX,
        preserve_exif=False,
    )
    tile_config = TileConfig(auto_tile=False)

    job = Job(
        job_id=str(uuid.uuid4()),
        source_path=src,
        preset=preset,
        scale_factor=1,
        enhancement_mode=EnhancementMode.PHOTO,
    )

    qm = QueueManager()
    progress_events: list[tuple[str, int]] = []
    qm.job_progress.connect(lambda jid, pct: progress_events.append((jid, pct)))

    worker = JobWorker(
        job=job,
        pipeline=pipeline,
        export_config=export_config,
        queue_manager=qm,
        tile_config=tile_config,
    )
    worker.run()

    assert len(progress_events) >= 1, "Expected at least one progress signal"
    assert job.status == JobStatus.COMPLETED


# ---------------------------------------------------------------------------
# Task 9.9 — Cancel job
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _QT_AVAILABLE, reason=_skip_reason)
def test_cancelled_job_is_not_processed(qtbot, tmp_path):  # type: ignore[name-defined]
    """A job cancelled before start_batch should not be executed."""
    from app.models import (
        EnhancementMode, ExportConfig, Job, JobStatus,
        NamingMode, OutputFormat, OverwriteMode, TileConfig,
    )
    from app.preset_registry import PresetRegistry
    from app.queue_manager import QueueManager
    from pipeline.pipeline import Pipeline

    src = _make_jpeg(tmp_path / "input.jpg")
    backend = MagicMock()
    backend.backend_type = "onnx_cpu"
    backend.run.side_effect = lambda arr: arr.copy()

    preset = PresetRegistry().get("Fast Upscale")
    export_config = ExportConfig(
        output_format=OutputFormat.PNG,
        output_folder=tmp_path / "out",
        naming_mode=NamingMode.SUFFIX,
        overwrite_mode=OverwriteMode.SUFFIX,
        preserve_exif=False,
    )
    tile_config = TileConfig(auto_tile=False)

    job = Job(
        job_id=str(uuid.uuid4()),
        source_path=src,
        preset=preset,
        scale_factor=1,
        enhancement_mode=EnhancementMode.PHOTO,
    )

    qm = QueueManager()
    qm.add_job(job)
    qm.cancel_job(job.job_id)

    def pipeline_factory(j):
        return Pipeline(preset=preset, backend=backend)

    qm.start_batch(
        pipeline_factory=pipeline_factory,
        export_config=export_config,
        tile_config=tile_config,
    )

    assert job.status == JobStatus.CANCELLED
    backend.run.assert_not_called()


# ---------------------------------------------------------------------------
# Task 9.9 — Drag-and-drop (structural test)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _QT_AVAILABLE, reason=_skip_reason)
def test_batch_panel_accepts_drops(qtbot):  # type: ignore[name-defined]
    """BatchPanel should have AcceptDrops enabled."""
    from ui.batch_panel import BatchPanel
    panel = BatchPanel()
    qtbot.addWidget(panel)
    assert panel.acceptDrops(), "BatchPanel must accept drag-and-drop"


# ---------------------------------------------------------------------------
# Task 9.9 — UI responsiveness
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _QT_AVAILABLE, reason=_skip_reason)
def test_settings_output_folder_blank_means_same_as_input(qtbot, tmp_path):  # type: ignore[name-defined]
    """Blank Output Folder should be exported as None for source-folder fallback."""
    from ui.settings_panel import SettingsPanel

    panel = SettingsPanel()
    qtbot.addWidget(panel)

    assert panel.get_export_config().output_folder is None

    panel._output_folder_edit.setText(str(tmp_path))
    assert panel.get_export_config().output_folder == tmp_path

    panel._same_input_btn.click()
    assert panel.get_export_config().output_folder is None


@pytest.mark.skipif(not _QT_AVAILABLE, reason=_skip_reason)
def test_settings_disables_skipped_backend_and_incompatible_presets(qtbot):  # type: ignore[name-defined]
    from ui.settings_panel import SettingsPanel

    panel = SettingsPanel()
    qtbot.addWidget(panel)

    backend_index = panel._backend_combo.findData("pytorch_cuda")
    assert backend_index >= 0
    assert not panel._backend_combo.model().item(backend_index).isEnabled()

    for preset_name in ("Anime Clean", "Text Safe", "Portrait Natural", "Product Detail"):
        preset_index = panel._preset_combo.findData(preset_name)
        assert preset_index >= 0
        assert not panel._preset_combo.model().item(preset_index).isEnabled()


@pytest.mark.skipif(not _QT_AVAILABLE, reason=_skip_reason)
def test_main_window_is_visible_and_responsive(qtbot):  # type: ignore[name-defined]
    """MainWindow should be visible and not blocked after show()."""
    from ui.main_window import MainWindow
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    qtbot.waitExposed(window)
    assert window.isVisible()
    QApplication.processEvents()

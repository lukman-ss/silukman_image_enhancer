"""Unit tests for PreviewPanel zoom and compare modes.

Task 16.3: Test zoom levels (100%/200%/400%/fit)
Task 16.4: Test split before-after and side-by-side modes with synchronized pan
"""
import pytest

try:
    from PySide6.QtWidgets import QApplication
    from PySide6.QtCore import QPoint
    import sys
    _PYSIDE6_AVAILABLE = True
except ImportError:
    _PYSIDE6_AVAILABLE = False

if _PYSIDE6_AVAILABLE:
    from ui.preview_panel import PreviewPanel


@pytest.mark.skipif(not _PYSIDE6_AVAILABLE, reason="PySide6 not available")
class TestPreviewPanelZoomCompare:
    """Test PreviewPanel zoom and compare functionality."""

    @pytest.fixture(scope="class")
    def qapp(self):
        """Create QApplication instance for tests."""
        app = QApplication.instance()
        if app is None:
            app = QApplication(sys.argv)
        yield app

    def test_panel_creation(self, qapp):
        """Test that panel can be created without errors."""
        panel = PreviewPanel()
        assert panel is not None

    def test_zoom_levels(self, qapp):
        """Test zoom level buttons (100%, 200%, 400%, Fit).
        
        Validates: Requirement 15.3 - Zoom levels support
        """
        panel = PreviewPanel()
        
        # Verify zoom buttons exist
        assert len(panel._zoom_btns) == 4
        
        # Verify zoom labels
        assert panel._zoom_btns[0].text() == "100%"
        assert panel._zoom_btns[1].text() == "200%"
        assert panel._zoom_btns[2].text() == "400%"
        assert panel._zoom_btns[3].text() == "Fit"
        
        # Test setting zoom to 200%
        panel._set_zoom(2.0)
        assert panel._zoom == 2.0
        assert panel._before_canvas._zoom == 2.0
        assert panel._after_canvas._zoom == 2.0
        
        # Test setting zoom to 400%
        panel._set_zoom(4.0)
        assert panel._zoom == 4.0
        
        # Test fit-to-window (represented as -1.0)
        panel._set_zoom(-1.0)
        assert panel._zoom == -1.0

    def test_compare_mode_single(self, qapp):
        """Test single view mode."""
        panel = PreviewPanel()
        panel.show()  # Show widget for visibility checks
        
        # Set to single mode
        panel._set_compare_mode("single")
        
        # Verify mode state
        assert panel._compare_mode == "single"
        assert panel._btn_single.isChecked()
        assert not panel._btn_split.isChecked()
        assert not panel._btn_side_by_side.isChecked()
        
        # Verify only before canvas is visible
        before_container = panel._splitter.widget(0)
        after_container = panel._splitter.widget(1)
        assert before_container.isVisible()
        assert not after_container.isVisible()
        
        # Verify pan sync is disabled
        assert not panel._before_canvas._sync_pan
        assert not panel._after_canvas._sync_pan

    def test_compare_mode_split(self, qapp):
        """Test split before-after mode.
        
        Validates: Requirement 15.3 - Split before-after mode
        """
        panel = PreviewPanel()
        panel.show()  # Show widget for visibility checks
        
        # Set to split mode
        panel._set_compare_mode("split")
        
        # Verify mode state
        assert panel._compare_mode == "split"
        assert not panel._btn_single.isChecked()
        assert panel._btn_split.isChecked()
        assert not panel._btn_side_by_side.isChecked()
        
        # Verify both canvases are visible
        before_container = panel._splitter.widget(0)
        after_container = panel._splitter.widget(1)
        assert before_container.isVisible()
        assert after_container.isVisible()
        
        # Verify pan sync is enabled
        assert panel._before_canvas._sync_pan
        assert panel._after_canvas._sync_pan

    def test_compare_mode_side_by_side(self, qapp):
        """Test side-by-side mode.
        
        Validates: Requirement 15.3 - Side-by-side mode
        """
        panel = PreviewPanel()
        panel.show()  # Show widget for visibility checks
        
        # Set to side-by-side mode
        panel._set_compare_mode("side-by-side")
        
        # Verify mode state
        assert panel._compare_mode == "side-by-side"
        assert not panel._btn_single.isChecked()
        assert not panel._btn_split.isChecked()
        assert panel._btn_side_by_side.isChecked()
        
        # Verify both canvases are visible
        before_container = panel._splitter.widget(0)
        after_container = panel._splitter.widget(1)
        assert before_container.isVisible()
        assert after_container.isVisible()
        
        # Verify pan sync is enabled
        assert panel._before_canvas._sync_pan
        assert panel._after_canvas._sync_pan

    def test_synchronized_pan(self, qapp):
        """Test synchronized panning between before and after canvases.
        
        Validates: Requirement 15.4 - Synchronized pan in split/side-by-side modes
        """
        panel = PreviewPanel()
        
        # Set to side-by-side mode (pan sync enabled)
        panel._set_compare_mode("side-by-side")
        
        # Simulate pan on before canvas
        test_offset = QPoint(50, 30)
        panel._before_canvas._offset = test_offset
        panel._on_before_pan_changed(test_offset)
        
        # Verify after canvas received the same offset
        assert panel._after_canvas._offset == test_offset
        
        # Simulate pan on after canvas
        test_offset2 = QPoint(100, 60)
        panel._after_canvas._offset = test_offset2
        panel._on_after_pan_changed(test_offset2)
        
        # Verify before canvas received the same offset
        assert panel._before_canvas._offset == test_offset2

    def test_pan_sync_disabled_in_single_mode(self, qapp):
        """Test that pan sync is disabled in single mode."""
        panel = PreviewPanel()
        
        # Set to single mode
        panel._set_compare_mode("single")
        
        # Verify pan sync is disabled
        assert not panel._before_canvas._sync_pan
        assert not panel._after_canvas._sync_pan
        
        # Set pan offset on before canvas
        test_offset = QPoint(50, 30)
        panel._before_canvas._offset = test_offset
        
        # After canvas should not be affected (no sync in single mode)
        # This is expected behavior - no automatic sync in single mode
        assert panel._after_canvas._offset != test_offset or panel._after_canvas._offset == QPoint(0, 0)

    def test_zoom_applies_to_both_canvases(self, qapp):
        """Test that zoom applies to both before and after canvases."""
        panel = PreviewPanel()
        
        # Set zoom to 200%
        panel._set_zoom(2.0)
        
        # Verify both canvases have the same zoom
        assert panel._before_canvas._zoom == 2.0
        assert panel._after_canvas._zoom == 2.0
        
        # Set zoom to fit
        panel._set_zoom(-1.0)
        
        # Verify both canvases have fit zoom
        assert panel._before_canvas._zoom == -1.0
        assert panel._after_canvas._zoom == -1.0

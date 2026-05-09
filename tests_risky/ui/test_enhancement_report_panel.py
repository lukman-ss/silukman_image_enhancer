"""Unit tests for EnhancementReportPanel.

Task 16.1: Test EnhancementReportPanel displays all QualityReport fields
Task 16.2: Test warning banner for FAILED_FAKE_ENHANCEMENT verdict
"""
import pytest

try:
    from PySide6.QtWidgets import QApplication
    import sys
    _PYSIDE6_AVAILABLE = True
except ImportError:
    _PYSIDE6_AVAILABLE = False

from app.models import QualityReport

if _PYSIDE6_AVAILABLE:
    from ui.enhancement_report_panel import EnhancementReportPanel


@pytest.mark.skipif(not _PYSIDE6_AVAILABLE, reason="PySide6 not available")
class TestEnhancementReportPanel:
    """Test EnhancementReportPanel widget."""

    @pytest.fixture(scope="class")
    def qapp(self):
        """Create QApplication instance for tests."""
        app = QApplication.instance()
        if app is None:
            app = QApplication(sys.argv)
        yield app

    def test_panel_creation(self, qapp):
        """Test that panel can be created without errors."""
        panel = EnhancementReportPanel()
        assert panel is not None

    def test_set_metadata(self, qapp):
        """Test setting enhancement metadata."""
        panel = EnhancementReportPanel()
        
        panel.set_metadata(
            input_size=(1920, 1080),
            output_size=(3840, 2160),
            scale_factor=2,
            backend="opencv_sr",
            model="opencv_edsr_x2",
            preset="Photo Natural",
            processing_time=5.42,
        )
        
        # Verify labels are updated
        assert panel._input_size_label.text() == "1920 × 1080"
        assert panel._output_size_label.text() == "3840 × 2160"
        assert panel._scale_label.text() == "2×"
        assert panel._backend_label.text() == "opencv_sr"
        assert panel._model_label.text() == "opencv_edsr_x2"
        assert panel._preset_label.text() == "Photo Natural"
        assert panel._time_label.text() == "5.42s"

    def test_set_quality_report_good(self, qapp):
        """Test setting quality report with GOOD verdict."""
        panel = EnhancementReportPanel()
        panel.show()  # Show widget for visibility checks
        
        report = QualityReport(
            detail_score=7.5,
            sharpness_score=8.2,
            noise_score=7.8,
            artifact_score=8.0,
            naturalness_score=7.6,
            color_score=9.1,
            enhancement_score=7.9,
            verdict="GOOD",
            notes=["Enhancement successful"],
        )
        
        panel.set_quality_report(report)
        
        # Verify scores are displayed
        assert panel._detail_score_label.text() == "7.50/10"
        assert panel._sharpness_score_label.text() == "8.20/10"
        assert panel._noise_score_label.text() == "7.80/10"
        assert panel._artifact_score_label.text() == "8.00/10"
        assert panel._naturalness_score_label.text() == "7.60/10"
        assert panel._color_score_label.text() == "9.10/10"
        assert panel._enhancement_score_label.text() == "7.90/10"
        
        # Verify verdict
        assert panel._verdict_label.text() == "GOOD"
        
        # Verify warning banner is hidden for GOOD verdict
        assert not panel._warning_banner.isVisible()
        
        # Verify notes text contains the note
        assert "Enhancement successful" in panel._notes_label.text()

    def test_set_quality_report_failed_fake_enhancement(self, qapp):
        """Test setting quality report with FAILED_FAKE_ENHANCEMENT verdict.
        
        Validates: Requirement 15.2 - Warning banner for FAILED_FAKE_ENHANCEMENT
        """
        panel = EnhancementReportPanel()
        panel.show()  # Show widget for visibility checks
        
        report = QualityReport(
            detail_score=2.0,
            sharpness_score=2.5,
            noise_score=5.0,
            artifact_score=5.0,
            naturalness_score=3.0,
            color_score=5.0,
            enhancement_score=0.1,
            verdict="FAILED_FAKE_ENHANCEMENT",
            notes=["Output dimensions did not increase according to scale factor"],
        )
        
        panel.set_quality_report(report)
        
        # Verify verdict
        assert panel._verdict_label.text() == "FAILED_FAKE_ENHANCEMENT"
        
        # Verify warning banner is visible
        assert panel._warning_banner.isVisible()
        assert "FAKE ENHANCEMENT DETECTED" in panel._warning_text.text()

    def test_set_quality_report_weak(self, qapp):
        """Test setting quality report with WEAK verdict."""
        panel = EnhancementReportPanel()
        
        report = QualityReport(
            detail_score=3.0,
            sharpness_score=3.5,
            noise_score=6.0,
            artifact_score=5.5,
            naturalness_score=4.0,
            color_score=6.0,
            enhancement_score=0.15,
            verdict="WEAK",
            notes=[],
        )
        
        panel.set_quality_report(report)
        
        # Verify verdict
        assert panel._verdict_label.text() == "WEAK"
        
        # Verify warning banner is hidden for WEAK verdict
        assert not panel._warning_banner.isVisible()

    def test_set_quality_report_excellent(self, qapp):
        """Test setting quality report with EXCELLENT verdict."""
        panel = EnhancementReportPanel()
        
        report = QualityReport(
            detail_score=9.2,
            sharpness_score=9.5,
            noise_score=9.0,
            artifact_score=9.3,
            naturalness_score=9.1,
            color_score=9.8,
            enhancement_score=9.3,
            verdict="EXCELLENT",
            notes=["Outstanding enhancement quality"],
        )
        
        panel.set_quality_report(report)
        
        # Verify verdict
        assert panel._verdict_label.text() == "EXCELLENT"
        
        # Verify warning banner is hidden
        assert not panel._warning_banner.isVisible()

    def test_clear(self, qapp):
        """Test clearing panel data."""
        panel = EnhancementReportPanel()
        
        # Set some data
        panel.set_metadata(
            input_size=(1920, 1080),
            output_size=(3840, 2160),
            scale_factor=2,
            backend="opencv_sr",
            model="opencv_edsr_x2",
            preset="Photo Natural",
            processing_time=5.42,
        )
        
        report = QualityReport(
            detail_score=7.5,
            sharpness_score=8.2,
            noise_score=7.8,
            artifact_score=8.0,
            naturalness_score=7.6,
            color_score=9.1,
            enhancement_score=7.9,
            verdict="GOOD",
            notes=["Test note"],
        )
        panel.set_quality_report(report)
        
        # Clear
        panel.clear()
        
        # Verify all fields are reset
        assert panel._input_size_label.text() == "—"
        assert panel._output_size_label.text() == "—"
        assert panel._scale_label.text() == "—"
        assert panel._detail_score_label.text() == "—"
        assert panel._verdict_label.text() == "—"
        assert not panel._warning_banner.isVisible()
        assert not panel._notes_label.isVisible()

"""UI Layer — PySide6 components for Image Enchanter.

All components use a lazy import pattern (try/except) so this package
can be imported in test environments without PySide6 installed.
"""
from __future__ import annotations

from ui.notification_bar import NotificationBar, NotificationLevel
from ui.batch_panel import BatchPanel
from ui.preview_panel import PreviewPanel
from ui.settings_panel import SettingsPanel
from ui.enhancement_report_panel import EnhancementReportPanel
from ui.main_window import MainWindow

__all__ = [
    "MainWindow",
    "BatchPanel",
    "PreviewPanel",
    "SettingsPanel",
    "NotificationBar",
    "NotificationLevel",
    "EnhancementReportPanel",
]

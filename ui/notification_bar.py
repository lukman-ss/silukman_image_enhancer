"""NotificationBar — non-blocking warning/notification widget.

Task 5.7: GPU fallback, resource threshold exceeded, 8x scale warning.
Auto-dismiss after 5 seconds or user click.
"""
from __future__ import annotations

if True:
    from PySide6.QtWidgets import QWidget, QHBoxLayout, QLabel, QPushButton, QSizePolicy
    from PySide6.QtCore import Qt, QTimer, Signal
    from PySide6.QtGui import QColor, QPalette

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

    class QTimer:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            pass

        def setSingleShot(self, v):
            pass

        def start(self, ms):
            pass

        def stop(self):
            pass

        @property
        def timeout(self):
            class _Sig:
                def connect(self, cb):
                    pass
            return _Sig()


_AUTO_DISMISS_MS = 5000  # 5 seconds


class NotificationLevel:
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


_LEVEL_STYLES = {
    NotificationLevel.INFO: "background-color: #1e3a5f; color: #90caf9; border: 1px solid #42a5f5;",
    NotificationLevel.WARNING: "background-color: #4a3000; color: #ffcc02; border: 1px solid #ffa000;",
    NotificationLevel.ERROR: "background-color: #4a0000; color: #ef9a9a; border: 1px solid #e53935;",
}


if _PYSIDE6_AVAILABLE:
    class NotificationBar(QWidget):
        """Non-blocking notification bar that auto-dismisses after 5 seconds.

        Req 2.4: GPU fallback notification
        Req 11.2: Resource threshold warning
        Req 5.4: 8x scale warning
        """

        dismissed = Signal()

        def __init__(self, parent=None):
            super().__init__(parent)
            self._timer = QTimer(self)
            self._timer.setSingleShot(True)
            self._timer.timeout.connect(self.hide_notification)
            self._setup_ui()
            self.hide()

        def _setup_ui(self):
            layout = QHBoxLayout(self)
            layout.setContentsMargins(8, 4, 8, 4)

            self._icon_label = QLabel("⚠")
            self._icon_label.setFixedWidth(20)

            self._message_label = QLabel()
            self._message_label.setWordWrap(True)
            self._message_label.setSizePolicy(
                QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
            )

            self._close_btn = QPushButton("X")
            self._close_btn.setFixedSize(20, 20)
            self._close_btn.setFlat(True)
            self._close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            self._close_btn.clicked.connect(self.hide_notification)

            layout.addWidget(self._icon_label)
            layout.addWidget(self._message_label)
            layout.addWidget(self._close_btn)

        def show_notification(
            self,
            message: str,
            level: str = NotificationLevel.WARNING,
            auto_dismiss: bool = True,
        ) -> None:
            """Display a notification message.

            Args:
                message: Text to display.
                level: NotificationLevel.INFO / WARNING / ERROR
                auto_dismiss: If True, auto-hide after 5 seconds.
            """
            icons = {
                NotificationLevel.INFO: "ℹ",
                NotificationLevel.WARNING: "⚠",
                NotificationLevel.ERROR: "✖",
            }
            self._icon_label.setText(icons.get(level, "⚠"))
            self._message_label.setText(message)
            style = _LEVEL_STYLES.get(level, _LEVEL_STYLES[NotificationLevel.WARNING])
            self.setStyleSheet(f"NotificationBar {{ {style} border-radius: 4px; padding: 2px; }}")
            self.show()
            self._timer.stop()
            if auto_dismiss:
                self._timer.start(_AUTO_DISMISS_MS)

        def show_gpu_fallback(self, original: str, fallback: str) -> None:
            """Show GPU → CPU fallback notification (Req 2.4)."""
            self.show_notification(
                f"GPU backend '{original}' tidak tersedia. Beralih ke '{fallback}'.",
                level=NotificationLevel.WARNING,
            )

        def show_resource_warning(self, message: str) -> None:
            """Show resource threshold exceeded warning (Req 11.2)."""
            self.show_notification(message, level=NotificationLevel.WARNING)

        def show_scale_8x_warning(self, ram_mb: float, vram_mb: float, output_mb: float) -> None:
            """Show 8x scale factor warning (Req 5.4)."""
            self.show_notification(
                f"Peringatan 8x Scale: estimasi RAM {ram_mb:.0f}MB, "
                f"VRAM {vram_mb:.0f}MB, output {output_mb:.0f}MB. "
                "Pastikan hardware mencukupi.",
                level=NotificationLevel.WARNING,
                auto_dismiss=False,
            )

        def hide_notification(self) -> None:
            """Hide the notification bar."""
            self._timer.stop()
            self.hide()
            self.dismissed.emit()

else:
    class NotificationBar:  # type: ignore[no-redef]
        """Stub NotificationBar for environments without PySide6."""

        dismissed = Signal()

        def __init__(self, parent=None):
            pass

        def show_notification(self, message: str, level: str = "warning", auto_dismiss: bool = True) -> None:
            pass

        def show_gpu_fallback(self, original: str, fallback: str) -> None:
            pass

        def show_resource_warning(self, message: str) -> None:
            pass

        def show_scale_8x_warning(self, ram_mb: float, vram_mb: float, output_mb: float) -> None:
            pass

        def hide_notification(self) -> None:
            pass

        def hide(self) -> None:
            pass

        def show(self) -> None:
            pass

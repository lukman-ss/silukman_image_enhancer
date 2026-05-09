"""PreviewPanel — image preview with crop selection, before/after split, zoom, pan.

Task 5.3:
  - Crop rectangle selection via mouse drag
  - Before/After split view
  - Zoom 100% / 200% / 400%
  - Pan navigation when zoomed

Req 8.1: crop rectangle selection
Req 8.3: before/after split view
Req 8.5: zoom 100%, 200%, 400%
Req 8.6: pan navigation
"""
from __future__ import annotations

from typing import Optional, Tuple

if True:
    from PySide6.QtWidgets import (
        QWidget,
        QVBoxLayout,
        QHBoxLayout,
        QPushButton,
        QLabel,
        QSizePolicy,
        QScrollArea,
        QButtonGroup,
        QSplitter,
        QFrame,
    )
    from PySide6.QtCore import Qt, Signal, QRect, QPoint, QSize
    from PySide6.QtGui import (
        QPixmap,
        QPainter,
        QPen,
        QColor,
        QImage,
        QCursor,
        QMouseEvent,
    )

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


_ZOOM_LEVELS = [1.0, 2.0, 4.0, -1.0]  # -1.0 = fit-to-window
_ZOOM_LABELS = ["100%", "200%", "400%", "Fit"]


if _PYSIDE6_AVAILABLE:
    class _ImageCanvas(QWidget):
        """Canvas widget that displays an image with zoom, pan, and crop selection.

        Signals:
            crop_selected(QRect): emitted when user finishes drawing a crop rectangle
            pan_changed(QPoint): emitted when pan offset changes (for synchronization)
        """

        crop_selected = Signal(object)  # QRect in image coordinates
        pan_changed = Signal(object)  # QPoint offset

        def __init__(self, parent=None):
            super().__init__(parent)
            self._pixmap: Optional[QPixmap] = None
            self._zoom: float = 1.0
            self._offset = QPoint(0, 0)
            self._drag_start: Optional[QPoint] = None
            self._pan_start: Optional[QPoint] = None
            self._pan_offset_start = QPoint(0, 0)
            self._crop_rect: Optional[QRect] = None
            self._drawing_crop = False
            self._crop_start: Optional[QPoint] = None
            self._mode = "pan"  # "pan" or "crop"
            self._sync_pan = False  # whether to emit pan_changed signals
            self.setMouseTracking(True)
            self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
            self.setMinimumSize(200, 200)

        def set_pixmap(self, pixmap: QPixmap) -> None:
            self._pixmap = pixmap
            self._crop_rect = None
            self.update()

        def set_zoom(self, zoom: float) -> None:
            self._zoom = zoom
            self._offset = QPoint(0, 0)
            self.update()

        def set_pan_sync(self, enabled: bool) -> None:
            """Enable/disable pan synchronization."""
            self._sync_pan = enabled

        def set_pan_offset(self, offset: QPoint) -> None:
            """Set pan offset (for synchronization from another canvas)."""
            self._offset = offset
            self.update()

        def set_mode(self, mode: str) -> None:
            """Set interaction mode: 'pan' or 'crop'."""
            self._mode = mode
            if mode == "crop":
                self.setCursor(QCursor(Qt.CursorShape.CrossCursor))
            else:
                self.setCursor(QCursor(Qt.CursorShape.OpenHandCursor))

        def get_crop_rect(self) -> Optional[QRect]:
            """Return current crop rect in image coordinates."""
            return self._crop_rect

        def clear_crop(self) -> None:
            self._crop_rect = None
            self.update()

        def paintEvent(self, event) -> None:
            painter = QPainter(self)
            painter.fillRect(self.rect(), QColor("#1a1a2e"))

            if self._pixmap is None:
                painter.setPen(QColor("#555"))
                painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No image loaded")
                return

            # Handle fit-to-window zoom
            zoom = self._zoom
            if zoom < 0:  # fit-to-window mode
                w_ratio = self.width() / self._pixmap.width()
                h_ratio = self.height() / self._pixmap.height()
                zoom = min(w_ratio, h_ratio)

            # Compute scaled size
            scaled_w = int(self._pixmap.width() * zoom)
            scaled_h = int(self._pixmap.height() * zoom)

            # Center image if smaller than canvas
            x = max(0, (self.width() - scaled_w) // 2) + self._offset.x()
            y = max(0, (self.height() - scaled_h) // 2) + self._offset.y()

            scaled = self._pixmap.scaled(
                scaled_w, scaled_h,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            painter.drawPixmap(x, y, scaled)

            # Draw crop rectangle
            if self._crop_rect is not None:
                # Convert image coords to screen coords
                screen_rect = self._image_to_screen_rect(self._crop_rect, x, y, zoom)
                pen = QPen(QColor("#42a5f5"), 2, Qt.PenStyle.DashLine)
                painter.setPen(pen)
                painter.drawRect(screen_rect)

        def _image_to_screen_rect(self, img_rect: QRect, img_x: int, img_y: int, zoom: float = None) -> QRect:
            if zoom is None:
                zoom = self._zoom
            if zoom < 0:  # fit-to-window
                if self._pixmap:
                    w_ratio = self.width() / self._pixmap.width()
                    h_ratio = self.height() / self._pixmap.height()
                    zoom = min(w_ratio, h_ratio)
                else:
                    zoom = 1.0
            return QRect(
                img_x + int(img_rect.x() * zoom),
                img_y + int(img_rect.y() * zoom),
                int(img_rect.width() * zoom),
                int(img_rect.height() * zoom),
            )

        def _screen_to_image_point(self, screen_pt: QPoint) -> QPoint:
            if self._pixmap is None:
                return screen_pt
            
            zoom = self._zoom
            if zoom < 0:  # fit-to-window
                w_ratio = self.width() / self._pixmap.width()
                h_ratio = self.height() / self._pixmap.height()
                zoom = min(w_ratio, h_ratio)
            
            scaled_w = int(self._pixmap.width() * zoom)
            scaled_h = int(self._pixmap.height() * zoom)
            x = max(0, (self.width() - scaled_w) // 2) + self._offset.x()
            y = max(0, (self.height() - scaled_h) // 2) + self._offset.y()
            img_x = int((screen_pt.x() - x) / zoom)
            img_y = int((screen_pt.y() - y) / zoom)
            # Clamp to image bounds
            img_x = max(0, min(img_x, self._pixmap.width() - 1))
            img_y = max(0, min(img_y, self._pixmap.height() - 1))
            return QPoint(img_x, img_y)

        def mousePressEvent(self, event: QMouseEvent) -> None:
            if event.button() == Qt.MouseButton.LeftButton:
                if self._mode == "crop":
                    self._drawing_crop = True
                    self._crop_start = self._screen_to_image_point(event.position().toPoint())
                    self._crop_rect = None
                else:
                    self._pan_start = event.position().toPoint()
                    self._pan_offset_start = QPoint(self._offset.x(), self._offset.y())
                    self.setCursor(QCursor(Qt.CursorShape.ClosedHandCursor))

        def mouseMoveEvent(self, event: QMouseEvent) -> None:
            if self._drawing_crop and self._crop_start is not None:
                current = self._screen_to_image_point(event.position().toPoint())
                x1 = min(self._crop_start.x(), current.x())
                y1 = min(self._crop_start.y(), current.y())
                x2 = max(self._crop_start.x(), current.x())
                y2 = max(self._crop_start.y(), current.y())
                self._crop_rect = QRect(x1, y1, x2 - x1, y2 - y1)
                self.update()
            elif self._pan_start is not None:
                delta = event.position().toPoint() - self._pan_start
                self._offset = self._pan_offset_start + delta
                self.update()
                # Emit pan change for synchronization
                if self._sync_pan:
                    self.pan_changed.emit(self._offset)

        def mouseReleaseEvent(self, event: QMouseEvent) -> None:
            if event.button() == Qt.MouseButton.LeftButton:
                if self._drawing_crop:
                    self._drawing_crop = False
                    if self._crop_rect and self._crop_rect.width() > 4 and self._crop_rect.height() > 4:
                        self.crop_selected.emit(self._crop_rect)
                elif self._pan_start is not None:
                    self._pan_start = None
                    self.setCursor(QCursor(Qt.CursorShape.OpenHandCursor))

    class PreviewPanel(QWidget):
        """Preview panel with before/after split view, zoom, pan, and crop selection.

        Signals:
            crop_region_selected(QRect): crop rectangle in image coordinates
            zoom_changed(float): new zoom level
        """

        crop_region_selected = Signal(object)  # QRect
        zoom_changed = Signal(float)

        def __init__(self, parent=None):
            super().__init__(parent)
            self._zoom = 1.0
            self._before_pixmap: Optional[QPixmap] = None
            self._after_pixmap: Optional[QPixmap] = None
            self._compare_mode = "single"  # "single", "split", "side-by-side"
            self._setup_ui()

        def _setup_ui(self) -> None:
            layout = QVBoxLayout(self)
            layout.setContentsMargins(4, 4, 4, 4)
            layout.setSpacing(4)

            # Toolbar row
            toolbar = QHBoxLayout()
            toolbar.setSpacing(4)

            # Compare mode buttons
            self._btn_single = QPushButton("Single")
            self._btn_split = QPushButton("Split Before/After")
            self._btn_side_by_side = QPushButton("Side-by-Side")
            self._btn_single.setCheckable(True)
            self._btn_split.setCheckable(True)
            self._btn_side_by_side.setCheckable(True)
            self._btn_single.setChecked(True)
            self._btn_single.clicked.connect(lambda: self._set_compare_mode("single"))
            self._btn_split.clicked.connect(lambda: self._set_compare_mode("split"))
            self._btn_side_by_side.clicked.connect(lambda: self._set_compare_mode("side-by-side"))

            # Crop mode toggle
            self._btn_crop = QPushButton("Crop Select")
            self._btn_crop.setCheckable(True)
            self._btn_crop.setToolTip("Draw a crop rectangle for preview region")
            self._btn_crop.clicked.connect(self._on_crop_toggle)

            self._btn_clear_crop = QPushButton("Clear Crop")
            self._btn_clear_crop.clicked.connect(self._on_clear_crop)

            # Zoom buttons
            zoom_label = QLabel("Zoom:")
            self._zoom_group = QButtonGroup(self)
            self._zoom_btns = []
            for i, (level, label) in enumerate(zip(_ZOOM_LEVELS, _ZOOM_LABELS)):
                btn = QPushButton(label)
                btn.setCheckable(True)
                btn.setFixedWidth(52)
                if i == 0:
                    btn.setChecked(True)
                btn.clicked.connect(lambda checked, z=level: self._set_zoom(z))
                self._zoom_group.addButton(btn)
                self._zoom_btns.append(btn)

            toolbar.addWidget(self._btn_single)
            toolbar.addWidget(self._btn_split)
            toolbar.addWidget(self._btn_side_by_side)
            toolbar.addWidget(self._btn_crop)
            toolbar.addWidget(self._btn_clear_crop)
            toolbar.addStretch()
            toolbar.addWidget(zoom_label)
            for btn in self._zoom_btns:
                toolbar.addWidget(btn)

            layout.addLayout(toolbar)

            # Canvas area with splitter
            self._splitter = QSplitter(Qt.Orientation.Horizontal)

            self._before_canvas = _ImageCanvas()
            self._before_canvas.set_mode("pan")
            self._before_label = QLabel("Before")
            self._before_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self._before_label.setStyleSheet("color: #aaa; font-size: 11px;")

            before_container = QWidget()
            before_layout = QVBoxLayout(before_container)
            before_layout.setContentsMargins(0, 0, 0, 0)
            before_layout.addWidget(self._before_label)
            before_layout.addWidget(self._before_canvas)

            self._after_canvas = _ImageCanvas()
            self._after_canvas.set_mode("pan")
            self._after_label = QLabel("After")
            self._after_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self._after_label.setStyleSheet("color: #aaa; font-size: 11px;")

            after_container = QWidget()
            after_layout = QVBoxLayout(after_container)
            after_layout.setContentsMargins(0, 0, 0, 0)
            after_layout.addWidget(self._after_label)
            after_layout.addWidget(self._after_canvas)

            self._splitter.addWidget(before_container)
            self._splitter.addWidget(after_container)
            self._splitter.setSizes([500, 500])

            layout.addWidget(self._splitter)

            # Connect signals
            self._before_canvas.crop_selected.connect(self._on_crop_selected)
            self._before_canvas.pan_changed.connect(self._on_before_pan_changed)
            self._after_canvas.pan_changed.connect(self._on_after_pan_changed)

            # Initially show only single view
            self._set_compare_mode("single")

        # ------------------------------------------------------------------
        # Public API
        # ------------------------------------------------------------------

        def set_before_image(self, pixmap: QPixmap) -> None:
            """Set the 'before' (original) image."""
            self._before_pixmap = pixmap
            self._before_canvas.set_pixmap(pixmap)

        def set_after_image(self, pixmap: QPixmap) -> None:
            """Set the 'after' (enhanced) image."""
            self._after_pixmap = pixmap
            self._after_canvas.set_pixmap(pixmap)

        def set_before_image_from_array(self, arr) -> None:
            """Set before image from numpy array (H, W, C) float32 [0,1]."""
            pixmap = self._array_to_pixmap(arr)
            if pixmap:
                self.set_before_image(pixmap)

        def set_after_image_from_array(self, arr) -> None:
            """Set after image from numpy array (H, W, C) float32 [0,1]."""
            pixmap = self._array_to_pixmap(arr)
            if pixmap:
                self.set_after_image(pixmap)

        def get_crop_rect(self) -> Optional[QRect]:
            """Return current crop rect in image coordinates."""
            return self._before_canvas.get_crop_rect()

        # ------------------------------------------------------------------
        # Private helpers
        # ------------------------------------------------------------------

        def _array_to_pixmap(self, arr) -> Optional[QPixmap]:
            """Convert numpy float32 HWC array to QPixmap."""
            try:
                import numpy as np
                arr_u8 = (arr * 255).clip(0, 255).astype(np.uint8)
                h, w = arr_u8.shape[:2]
                if arr_u8.ndim == 2:
                    arr_u8 = np.stack([arr_u8] * 3, axis=-1)
                channels = arr_u8.shape[2]
                if channels == 3:
                    fmt = QImage.Format.Format_RGB888
                elif channels == 4:
                    fmt = QImage.Format.Format_RGBA8888
                else:
                    return None
                img = QImage(arr_u8.data, w, h, arr_u8.strides[0], fmt)
                return QPixmap.fromImage(img.copy())
            except Exception:
                return None

        def _set_compare_mode(self, mode: str) -> None:
            """Set compare mode: 'single', 'split', or 'side-by-side'."""
            self._compare_mode = mode
            self._btn_single.setChecked(mode == "single")
            self._btn_split.setChecked(mode == "split")
            self._btn_side_by_side.setChecked(mode == "side-by-side")
            
            before_container = self._splitter.widget(0)
            after_container = self._splitter.widget(1)
            
            if mode == "single":
                # Show only before canvas
                if before_container:
                    before_container.setVisible(True)
                if after_container:
                    after_container.setVisible(False)
                # Disable pan sync
                self._before_canvas.set_pan_sync(False)
                self._after_canvas.set_pan_sync(False)
            elif mode == "split":
                # Show both canvases in vertical split
                if before_container:
                    before_container.setVisible(True)
                if after_container:
                    after_container.setVisible(True)
                self._splitter.setOrientation(Qt.Orientation.Vertical)
                self._splitter.setSizes([500, 500])
                # Enable pan sync
                self._before_canvas.set_pan_sync(True)
                self._after_canvas.set_pan_sync(True)
            elif mode == "side-by-side":
                # Show both canvases side-by-side
                if before_container:
                    before_container.setVisible(True)
                if after_container:
                    after_container.setVisible(True)
                self._splitter.setOrientation(Qt.Orientation.Horizontal)
                self._splitter.setSizes([500, 500])
                # Enable pan sync
                self._before_canvas.set_pan_sync(True)
                self._after_canvas.set_pan_sync(True)

        def _on_before_pan_changed(self, offset: QPoint) -> None:
            """Synchronize pan from before canvas to after canvas."""
            if self._compare_mode in ("split", "side-by-side"):
                # Temporarily disable sync to avoid feedback loop
                self._after_canvas.set_pan_sync(False)
                self._after_canvas.set_pan_offset(offset)
                self._after_canvas.set_pan_sync(True)

        def _on_after_pan_changed(self, offset: QPoint) -> None:
            """Synchronize pan from after canvas to before canvas."""
            if self._compare_mode in ("split", "side-by-side"):
                # Temporarily disable sync to avoid feedback loop
                self._before_canvas.set_pan_sync(False)
                self._before_canvas.set_pan_offset(offset)
                self._before_canvas.set_pan_sync(True)

        def _set_zoom(self, zoom: float) -> None:
            self._zoom = zoom
            self._before_canvas.set_zoom(zoom)
            self._after_canvas.set_zoom(zoom)
            self.zoom_changed.emit(zoom)

        def _on_crop_toggle(self, checked: bool) -> None:
            mode = "crop" if checked else "pan"
            self._before_canvas.set_mode(mode)

        def _on_clear_crop(self) -> None:
            self._before_canvas.clear_crop()
            self._btn_crop.setChecked(False)
            self._before_canvas.set_mode("pan")

        def _on_crop_selected(self, rect: QRect) -> None:
            self.crop_region_selected.emit(rect)
            # Switch back to pan mode after selection
            self._btn_crop.setChecked(False)
            self._before_canvas.set_mode("pan")

else:
    class PreviewPanel:  # type: ignore[no-redef]
        """Stub PreviewPanel for environments without PySide6."""

        crop_region_selected = Signal(object)
        zoom_changed = Signal(float)

        def __init__(self, parent=None):
            self._zoom = 1.0

        def set_before_image(self, pixmap) -> None:
            pass

        def set_after_image(self, pixmap) -> None:
            pass

        def set_before_image_from_array(self, arr) -> None:
            pass

        def set_after_image_from_array(self, arr) -> None:
            pass

        def get_crop_rect(self):
            return None

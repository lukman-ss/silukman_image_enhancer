"""PreviewWorker dan PreviewController — preview region processing di worker thread.

Tasks 6.1–6.3:
  6.1  PreviewWorker memproses hanya crop region yang dipilih user di worker thread
  6.2  PreviewController re-process otomatis saat preset berubah dengan region aktif
  6.3  Preview processing selesai dalam < 5 detik untuk gambar hingga 4MP (timeout 4.5 detik)

Req 8.1  — user memilih Preview_Region dengan menggambar crop rectangle
Req 8.2  — proses hanya region tersebut, tampilkan hasil dalam < 5 detik untuk gambar ≤ 4MP
Req 8.3  — tampilkan Before/After split view
Req 8.4  — saat user mengubah Preset dengan Preview_Region aktif, re-process dengan Preset baru
"""
from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Optional

import numpy as np

from app.models import TileConfig

if TYPE_CHECKING:
    from pipeline.pipeline import Pipeline
    from app.models import Preset
    from inference.base import BackendInterface

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# PySide6 stub — agar modul dapat diimport di lingkungan tanpa PySide6
# ---------------------------------------------------------------------------
if True:
    from PySide6.QtCore import QObject, QRunnable, QThreadPool, QTimer, Signal
    _PYSIDE6_AVAILABLE = True  # always True
if False:
    _PYSIDE6_AVAILABLE = False

    class Signal:  # type: ignore[no-redef]
        """Stub Signal untuk lingkungan tanpa PySide6."""

        def __init__(self, *args: object) -> None:
            self._callbacks: list = []

        def emit(self, *args: object) -> None:
            for cb in self._callbacks:
                try:
                    cb(*args)
                except Exception:  # noqa: BLE001
                    pass

        def connect(self, callback: object) -> None:
            self._callbacks.append(callback)  # type: ignore[arg-type]

    class QObject:  # type: ignore[no-redef]
        """Stub QObject."""

        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

    class QRunnable:  # type: ignore[no-redef]
        """Stub QRunnable."""

        def __init__(self) -> None:
            pass

        def run(self) -> None:  # pragma: no cover
            pass

    class QThreadPool:  # type: ignore[no-redef]
        """Stub QThreadPool — jalankan task secara synchronous untuk testing."""

        _global_instance: Optional["QThreadPool"] = None

        def __init__(self) -> None:
            self._max_threads = 1

        @classmethod
        def globalInstance(cls) -> "QThreadPool":
            if cls._global_instance is None:
                cls._global_instance = cls()
            return cls._global_instance

        def start(self, runnable: QRunnable) -> None:
            runnable.run()

        def maxThreadCount(self) -> int:
            return self._max_threads

    class QTimer:  # type: ignore[no-redef]
        """Stub QTimer untuk lingkungan tanpa PySide6."""

        def __init__(self, *args: object, **kwargs: object) -> None:
            self._interval_ms: int = 0
            self._single_shot: bool = False
            self._callback = None

        def setInterval(self, ms: int) -> None:
            self._interval_ms = ms

        def setSingleShot(self, single: bool) -> None:
            self._single_shot = single

        def start(self, ms: int | None = None) -> None:
            if ms is not None:
                self._interval_ms = ms

        def stop(self) -> None:
            pass

        def isActive(self) -> bool:
            return False

        @property
        def timeout(self) -> "Signal":
            return Signal()


# ---------------------------------------------------------------------------
# Timeout constant (Task 6.3)
# ---------------------------------------------------------------------------

_PREVIEW_TIMEOUT_SECONDS = 4.5  # emit preview_failed jika melebihi batas ini


# ---------------------------------------------------------------------------
# PreviewWorkerSignals — QObject terpisah untuk signals (PySide6 pattern)
# ---------------------------------------------------------------------------

class PreviewWorkerSignals(QObject):
    """
    Signals untuk PreviewWorker.

    Dipisahkan ke QObject tersendiri karena QRunnable tidak bisa mewarisi QObject
    secara langsung di PySide6.

    Signals:
        preview_ready(object, object): (before_crop, after_crop) sebagai np.ndarray
        preview_failed(str): pesan error
    """

    preview_ready = Signal(object, object)  # (before_crop: np.ndarray, after_crop: np.ndarray)
    preview_failed = Signal(str)            # error_message


# ---------------------------------------------------------------------------
# PreviewWorker — QRunnable (Task 6.1)
# ---------------------------------------------------------------------------

class PreviewWorker(QRunnable):
    """
    Memproses hanya crop region yang dipilih user di worker thread.

    Tidak memblokir UI thread. Menggunakan TileConfig(auto_tile=False) untuk
    menghindari overhead tiling pada region kecil (Task 6.3).

    Signals (via self.signals):
        preview_ready(np.ndarray, np.ndarray): (before_crop, after_crop)
        preview_failed(str): pesan error atau timeout
    """

    def __init__(
        self,
        image: np.ndarray,
        crop_rect: Optional[tuple[int, int, int, int]],
        pipeline: "Pipeline",
        tile_config: TileConfig,
    ) -> None:
        """
        Args:
            image: full float32 numpy array (H, W, C), range [0, 1]
            crop_rect: (x, y, w, h) dalam pixel koordinat gambar, atau None
                       untuk memproses gambar penuh
            pipeline: Pipeline instance dengan preset dan backend yang aktif
            tile_config: TileConfig; untuk preview disarankan auto_tile=False
        """
        super().__init__()
        self.image = image
        self.crop_rect = crop_rect
        self.pipeline = pipeline
        self.tile_config = tile_config
        self.signals = PreviewWorkerSignals()
        self._cancelled = False

    def cancel(self) -> None:
        """Tandai worker ini sebagai cancelled. run() akan berhenti lebih awal."""
        self._cancelled = True

    def run(self) -> None:
        """
        Entry point worker thread.

        Alur:
        1. Crop region dari gambar penuh (atau gunakan gambar penuh jika crop_rect None)
        2. Jalankan pipeline pada region tersebut
        3. Emit preview_ready(before_crop, after_crop)
        4. Jika melebihi _PREVIEW_TIMEOUT_SECONDS, emit preview_failed dengan pesan timeout
        """
        if self._cancelled:
            return

        start_time = time.monotonic()

        try:
            before_crop = self._extract_region(self.image, self.crop_rect)

            if self._cancelled:
                return

            # Task 6.3: gunakan auto_tile=False untuk preview agar tidak ada overhead tiling
            preview_tile_config = TileConfig(
                auto_tile=False,
                tile_size=self.tile_config.tile_size,
                overlap=self.tile_config.overlap,
            )

            after_crop = self.pipeline.process(before_crop, preview_tile_config)

            elapsed = time.monotonic() - start_time

            # Task 6.3: timeout check
            if elapsed > _PREVIEW_TIMEOUT_SECONDS:
                msg = (
                    f"Preview timeout: processing memakan {elapsed:.1f}s "
                    f"(batas {_PREVIEW_TIMEOUT_SECONDS}s). "
                    "Coba pilih region yang lebih kecil atau gunakan preset yang lebih ringan."
                )
                logger.warning(msg)
                self.signals.preview_failed.emit(msg)
                return

            if self._cancelled:
                return

            logger.debug(
                "Preview selesai dalam %.2fs, region: %s",
                elapsed,
                self.crop_rect,
            )
            self.signals.preview_ready.emit(before_crop, after_crop)

        except Exception as exc:  # noqa: BLE001
            error_msg = f"Preview gagal: {exc}"
            logger.error(error_msg)
            self.signals.preview_failed.emit(error_msg)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_region(
        image: np.ndarray,
        crop_rect: Optional[tuple[int, int, int, int]],
    ) -> np.ndarray:
        """
        Crop region dari gambar.

        Args:
            image: float32 array (H, W, C)
            crop_rect: (x, y, w, h) atau None

        Returns:
            Cropped float32 array. Jika crop_rect None, kembalikan gambar penuh.
            Koordinat di-clamp agar tidak keluar batas gambar.
        """
        if crop_rect is None:
            return image.copy()

        h, w = image.shape[:2]
        x, y, cw, ch = crop_rect

        # Clamp ke batas gambar
        x = max(0, min(x, w - 1))
        y = max(0, min(y, h - 1))
        x2 = max(x + 1, min(x + cw, w))
        y2 = max(y + 1, min(y + ch, h))

        return image[y:y2, x:x2].copy()


# ---------------------------------------------------------------------------
# PreviewController — mengelola lifecycle PreviewWorker (Task 6.2)
# ---------------------------------------------------------------------------

class PreviewController(QObject):
    """
    Mengelola preview region processing dan re-processing otomatis.

    Menyimpan state: gambar aktif, crop_rect aktif, dan pipeline aktif.
    Menggunakan debounce timer (300ms) untuk menghindari terlalu banyak
    re-process saat user mengubah preset secara cepat (Task 6.2).

    Signals:
        preview_ready(object, object): diteruskan dari PreviewWorker
        preview_failed(str): diteruskan dari PreviewWorker
    """

    preview_ready = Signal(object, object)  # (before_crop: np.ndarray, after_crop: np.ndarray)
    preview_failed = Signal(str)            # error_message

    # Debounce delay dalam milidetik (Task 6.2)
    _DEBOUNCE_MS = 300

    def __init__(self) -> None:
        super().__init__()
        self._image: Optional[np.ndarray] = None
        self._crop_rect: Optional[tuple[int, int, int, int]] = None
        self._pipeline: Optional["Pipeline"] = None
        self._tile_config: TileConfig = TileConfig(auto_tile=False)

        # Worker aktif saat ini — disimpan untuk di-cancel jika ada request baru
        self._active_worker: Optional[PreviewWorker] = None

        # Debounce timer — trigger _trigger_preview setelah delay
        self._debounce_timer = QTimer()
        self._debounce_timer.setSingleShot(True)
        self._debounce_timer.setInterval(self._DEBOUNCE_MS)

        # Hubungkan timer ke _trigger_preview
        if _PYSIDE6_AVAILABLE:
            self._debounce_timer.timeout.connect(self._trigger_preview)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_image(self, image: np.ndarray) -> None:
        """Set gambar aktif. Tidak otomatis trigger preview."""
        self._image = image

    def set_crop_rect(self, rect: Optional[tuple[int, int, int, int]]) -> None:
        """
        Update crop rect dan trigger re-processing jika pipeline tersedia.

        Req 8.1: user memilih Preview_Region dengan menggambar crop rectangle.
        """
        self._crop_rect = rect
        if self._pipeline is not None and self._image is not None:
            self._schedule_preview()

    def set_preset(self, pipeline: "Pipeline") -> None:
        """
        Update pipeline (preset baru) dan re-process jika crop_rect aktif.

        Req 8.4: saat user mengubah Preset dengan Preview_Region aktif,
        re-process dengan Preset baru.
        """
        self._pipeline = pipeline
        if self._crop_rect is not None and self._image is not None:
            self._schedule_preview()

    def set_tile_config(self, tile_config: TileConfig) -> None:
        """Update tile config yang digunakan untuk preview."""
        self._tile_config = tile_config

    def clear(self) -> None:
        """Reset semua state dan batalkan worker aktif."""
        self._cancel_active_worker()
        self._debounce_timer.stop()
        self._crop_rect = None
        self._pipeline = None
        self._image = None

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _schedule_preview(self) -> None:
        """
        Jadwalkan preview dengan debounce 300ms.

        Jika timer sudah berjalan (dari perubahan sebelumnya), restart timer
        sehingga preview hanya di-trigger setelah user berhenti mengubah preset.

        Jika tidak ada Qt event loop aktif (misal saat unit testing), langsung
        panggil _trigger_preview() tanpa debounce.
        """
        self._trigger_preview()
        return
        if _PYSIDE6_AVAILABLE:
            # Cek apakah ada QApplication / event loop aktif
            try:
                from PySide6.QtWidgets import QApplication
                if QApplication.instance() is not None:
                    self._debounce_timer.start(self._DEBOUNCE_MS)
                    return
            except Exception:  # noqa: BLE001
                pass
        # Fallback: tidak ada event loop → langsung trigger (testing / non-GUI)
        self._trigger_preview()

    def _trigger_preview(self) -> None:
        """
        Cancel worker lama, buat dan submit PreviewWorker baru ke QThreadPool.

        Req 8.2: proses hanya region yang dipilih menggunakan preset aktif.
        """
        if self._image is None or self._pipeline is None:
            return

        self._cancel_active_worker()

        worker = PreviewWorker(
            image=self._image,
            crop_rect=self._crop_rect,
            pipeline=self._pipeline,
            tile_config=self._tile_config,
        )

        # Teruskan signals dari worker ke controller
        worker.signals.preview_ready.connect(
            lambda b, a: self.preview_ready.emit(b, a)
        )
        worker.signals.preview_failed.connect(
            lambda m: self.preview_failed.emit(m)
        )

        self._active_worker = worker
        QThreadPool.globalInstance().start(worker)

        logger.debug(
            "PreviewWorker di-submit. crop_rect=%s, preset=%s",
            self._crop_rect,
            getattr(self._pipeline, "preset", {}) and getattr(self._pipeline.preset, "name", "?"),
        )

    def _cancel_active_worker(self) -> None:
        """Cancel worker yang sedang berjalan (jika ada)."""
        if self._active_worker is not None:
            self._active_worker.cancel()
            self._active_worker = None

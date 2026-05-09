"""FaceDetector — deteksi wajah menggunakan OpenCV Haar cascade.

Semua import cv2 bersifat lazy (di dalam method) sehingga aplikasi tidak crash
jika OpenCV tidak terinstall. Jika deteksi gagal karena alasan apapun,
dikembalikan list kosong dan warning dicatat ke Logger (Req 7.4).
"""

import logging
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger("image_enchanter")

_CASCADE_PATH_SUFFIX = "haarcascade_frontalface_default.xml"


@dataclass
class FaceRegion:
    """Bounding box wajah yang terdeteksi dalam koordinat piksel input."""

    x: int
    y: int
    width: int
    height: int


class FaceDetector:
    """
    Deteksi wajah menggunakan OpenCV Haar cascade classifier.

    Semua import cv2 dilakukan secara lazy agar aplikasi tetap berjalan
    meskipun OpenCV tidak terinstall. Setiap kegagalan (import error,
    cascade tidak ditemukan, runtime error) menghasilkan list kosong
    dan log warning — tidak pernah melempar exception ke caller (Req 7.4).
    """

    def detect(self, image: np.ndarray) -> list[FaceRegion]:
        """Deteksi wajah dalam gambar.

        Args:
            image: float32 numpy array (H, W, C), range [0, 1].

        Returns:
            List of FaceRegion. Empty list jika tidak ada wajah terdeteksi
            atau jika deteksi gagal karena alasan apapun.
        """
        try:
            import cv2  # lazy import — Req 7.4
        except ImportError:
            logger.warning(
                "FaceDetector: cv2 tidak tersedia, deteksi wajah dilewati."
            )
            return []

        try:
            cascade_path = cv2.data.haarcascades + _CASCADE_PATH_SUFFIX
            cascade = cv2.CascadeClassifier(cascade_path)
            if cascade.empty():
                logger.warning(
                    "FaceDetector: cascade file tidak dapat dimuat dari '%s', "
                    "deteksi wajah dilewati.",
                    cascade_path,
                )
                return []

            # Konversi float32 [0,1] → uint8 [0,255]
            uint8_image = (np.clip(image, 0.0, 1.0) * 255).astype(np.uint8)

            # Konversi ke grayscale untuk deteksi
            if uint8_image.ndim == 3 and uint8_image.shape[2] == 3:
                gray = cv2.cvtColor(uint8_image, cv2.COLOR_RGB2GRAY)
            elif uint8_image.ndim == 3 and uint8_image.shape[2] == 4:
                gray = cv2.cvtColor(uint8_image, cv2.COLOR_RGBA2GRAY)
            elif uint8_image.ndim == 2:
                gray = uint8_image
            else:
                gray = cv2.cvtColor(uint8_image, cv2.COLOR_RGB2GRAY)

            detections = cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30),
            )

            if len(detections) == 0:
                return []

            return [
                FaceRegion(x=int(x), y=int(y), width=int(w), height=int(h))
                for x, y, w, h in detections
            ]

        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "FaceDetector: deteksi wajah gagal (%s: %s), pipeline dilanjutkan.",
                type(exc).__name__,
                exc,
            )
            return []

    def is_available(self) -> bool:
        """Return True jika OpenCV tersedia dan cascade file dapat dimuat."""
        try:
            import cv2  # lazy import — Req 7.4

            cascade_path = cv2.data.haarcascades + _CASCADE_PATH_SUFFIX
            cascade = cv2.CascadeClassifier(cascade_path)
            return not cascade.empty()
        except Exception:  # noqa: BLE001
            return False

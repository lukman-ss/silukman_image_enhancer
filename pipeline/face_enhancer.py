"""FaceEnhancer — face-aware enhancement dengan feathered mask blending.

Mendeteksi region wajah menggunakan FaceDetector, lalu menerapkan
mild enhancement (unsharp mask + local contrast) pada area wajah
dengan blending natural menggunakan feathered mask.

Jika cv2 tidak tersedia atau tidak ada wajah terdeteksi,
gambar asli dikembalikan tanpa modifikasi (graceful degradation).
"""
from __future__ import annotations

import logging

import numpy as np

from pipeline.face_detector import FaceDetector, FaceRegion

logger = logging.getLogger("image_enchanter")

try:
    import cv2
    _CV2_AVAILABLE = True
except ImportError:  # pragma: no cover
    _CV2_AVAILABLE = False


class FaceEnhancer:
    """
    Face-aware enhancement yang menerapkan mild enhancement pada area wajah
    menggunakan feathered mask untuk blending natural.

    Input/output: float32 [0,1], shape (H, W, C).
    """

    def __init__(self) -> None:
        self._detector = FaceDetector()

    def enhance(self, image: np.ndarray) -> np.ndarray:
        """
        Deteksi wajah, buat feathered mask, apply mild enhancement,
        lalu blend ke output.

        Args:
            image: float32 numpy array (H, W, C), range [0, 1].

        Returns:
            Gambar dengan face region yang di-enhance secara natural.
            Jika tidak ada wajah atau cv2 tidak tersedia, return gambar asli.
        """
        if not _CV2_AVAILABLE:
            return image

        face_rects = self._detector.detect(image)
        if not face_rects:
            return image

        try:
            mask = self._create_feathered_mask(image.shape[:2], face_rects)
            enhanced = self._apply_mild_enhancement(image)

            # Expand mask ke semua channel untuk broadcasting
            if image.ndim == 3:
                mask_3ch = mask[:, :, np.newaxis]
            else:
                mask_3ch = mask

            # Blend: output = image * (1 - mask) + enhanced * mask
            result = image * (1.0 - mask_3ch) + enhanced * mask_3ch
            return np.clip(result, 0.0, 1.0).astype(np.float32)

        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "FaceEnhancer: enhancement gagal (%s: %s), gambar asli dikembalikan.",
                type(exc).__name__,
                exc,
            )
            return image

    def _create_feathered_mask(
        self, shape: tuple, face_rects: list[FaceRegion]
    ) -> np.ndarray:
        """
        Buat mask float32 dengan nilai 1.0 di tengah wajah dan
        taper ke 0.0 di tepi dengan radius feathering proporsional
        terhadap ukuran wajah (min 10% dari dimensi wajah).

        Args:
            shape: (H, W) tuple dimensi gambar.
            face_rects: list of FaceRegion dalam koordinat piksel.

        Returns:
            float32 numpy array shape (H, W), range [0, 1].
        """
        h, w = shape
        mask = np.zeros((h, w), dtype=np.float32)

        for face in face_rects:
            x, y, fw, fh = face.x, face.y, face.width, face.height

            # Feathering radius: min 10% dari dimensi wajah
            feather_x = max(int(fw * 0.1), 1)
            feather_y = max(int(fh * 0.1), 1)

            # Buat sub-mask untuk region wajah ini
            face_mask = np.zeros((h, w), dtype=np.float32)

            # Isi area wajah dengan 1.0 (clamp ke batas gambar)
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(w, x + fw)
            y2 = min(h, y + fh)

            if x2 <= x1 or y2 <= y1:
                continue

            face_mask[y1:y2, x1:x2] = 1.0

            # Gaussian blur untuk feathering effect
            # kernel size harus ganjil dan cukup besar untuk feathering
            kw = feather_x * 4 + 1
            kh = feather_y * 4 + 1
            # Pastikan kernel size ganjil
            if kw % 2 == 0:
                kw += 1
            if kh % 2 == 0:
                kh += 1

            sigma_x = feather_x * 1.0
            sigma_y = feather_y * 1.0

            face_mask = cv2.GaussianBlur(
                face_mask, (kw, kh), sigmaX=sigma_x, sigmaY=sigma_y
            )

            # Gabungkan ke mask utama (max untuk overlap antar wajah)
            mask = np.maximum(mask, face_mask)

        return mask.astype(np.float32)

    def _apply_mild_enhancement(self, image: np.ndarray) -> np.ndarray:
        """
        Terapkan mild unsharp mask + local contrast enhancement.
        Ringan agar tidak oversharpen area wajah.

        Args:
            image: float32 numpy array (H, W, C), range [0, 1].

        Returns:
            float32 numpy array (H, W, C), range [0, 1].
        """
        img_u8 = np.clip(image * 255.0, 0, 255).astype(np.uint8)

        # Mild unsharp mask: amount kecil (0.3) agar tidak oversharpen
        amount = 0.3
        blurred = cv2.GaussianBlur(img_u8, (0, 0), 2.0)
        sharpened = cv2.addWeighted(img_u8, 1.0 + amount, blurred, -amount, 0)

        # Local contrast via mild CLAHE pada channel L (LAB)
        if sharpened.ndim == 3 and sharpened.shape[2] == 3:
            lab = cv2.cvtColor(sharpened, cv2.COLOR_RGB2LAB)
            l_ch, a_ch, b_ch = cv2.split(lab)
            # clipLimit rendah (1.0) untuk contrast ringan
            clahe = cv2.createCLAHE(clipLimit=1.0, tileGridSize=(8, 8))
            l_eq = clahe.apply(l_ch)
            lab_eq = cv2.merge([l_eq, a_ch, b_ch])
            result_u8 = cv2.cvtColor(lab_eq, cv2.COLOR_LAB2RGB)
        else:
            result_u8 = sharpened

        return (result_u8.astype(np.float32) / 255.0)

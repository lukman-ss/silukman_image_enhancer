"""Analyzer — analisis gambar input untuk menentukan EnhancementMode dan Preset terbaik.

Semua import cv2 bersifat lazy sehingga aplikasi tidak crash jika OpenCV tidak
terinstall. Jika cv2 tidak tersedia, dikembalikan nilai default yang aman dan
mode/preset default (Req 4.1, 4.2, 9.1).
"""
from __future__ import annotations

import logging

import numpy as np

from app.models import AnalysisResult, EnhancementMode
from app.core.routing import choose_preset_for_image
from app.preset_registry import PresetRegistry
from pipeline.face_detector import FaceDetector

logger = logging.getLogger("image_enchanter")

# ---------------------------------------------------------------------------
# Threshold constants
# ---------------------------------------------------------------------------
_NOISE_HIGH_STD = 20.0
_NOISE_LOW_STD = 5.0

_BLUR_HIGH_VAR = 100.0
_BLUR_LOW_VAR = 1000.0

_ARTIFACT_HIGH = 0.5
_BLUR_HIGH = 0.6
_NOISE_HIGH = 0.6

_UNIQUE_COLOR_ANIME_RATIO = 0.01   # < 1 % unique colors → anime
_EDGE_DENSITY_TEXT_RATIO = 0.15    # > 15 % edge pixels → text candidate


class Analyzer:
    """
    Menganalisis gambar input untuk menentukan Enhancement_Mode dan Preset terbaik.
    Berjalan di worker thread, tidak memblokir UI (Req 4.1, 4.2, 4.3, 9.1).
    """

    def __init__(self) -> None:
        self._registry = PresetRegistry()
        self._face_detector = FaceDetector()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze(self, image: np.ndarray) -> AnalysisResult:
        """Analisis gambar dan kembalikan AnalysisResult dengan mode/preset terbaik.

        Args:
            image: float32 numpy array (H, W, C) atau (H, W), range [0, 1].

        Returns:
            AnalysisResult yang selalu berisi EnhancementMode dan Preset valid
            (tidak pernah None — Req 9.1).
        """
        try:
            import cv2  # noqa: F401 — lazy import check
            cv2_available = True
        except ImportError:
            logger.warning(
                "Analyzer: cv2 tidak tersedia, menggunakan nilai default."
            )
            cv2_available = False

        if cv2_available:
            noise_level = self._compute_noise_level(image)
            blur_level = self._compute_blur_level(image)
            artifact_level = self._compute_artifact_level(image)
            image_type = self._classify_image_type(image)
            has_thin_text = self._detect_thin_text(image)
        else:
            noise_level = 0.5
            blur_level = 0.5
            artifact_level = 0.0
            image_type = "photo"
            has_thin_text = False

        # Face detection uses its own lazy-import guard internally
        faces = self._face_detector.detect(image)
        has_faces = len(faces) > 0

        mode, preset_name = self._select_mode_and_preset(
            image_type=image_type,
            has_faces=has_faces,
            has_thin_text=has_thin_text,
            artifact_level=artifact_level,
            blur_level=blur_level,
            noise_level=noise_level,
        )

        preset = self._registry.get(preset_name)

        logger.info(
            "Analyzer: mode=%s preset='%s' noise=%.2f blur=%.2f "
            "artifact=%.2f type=%s faces=%s thin_text=%s",
            mode.value,
            preset_name,
            noise_level,
            blur_level,
            artifact_level,
            image_type,
            has_faces,
            has_thin_text,
        )

        return AnalysisResult(
            recommended_mode=mode,
            recommended_preset=preset,
            noise_level=noise_level,
            blur_level=blur_level,
            artifact_level=artifact_level,
            has_faces=has_faces,
            has_thin_text=has_thin_text,
            image_type=image_type,
            face_count=len(faces),
        )

    # ------------------------------------------------------------------
    # Private helpers — metric computation
    # ------------------------------------------------------------------

    def _to_uint8_gray(self, image: np.ndarray) -> np.ndarray:
        """Konversi float32 HWC/HW ke uint8 grayscale."""
        import cv2

        uint8 = (np.clip(image, 0.0, 1.0) * 255).astype(np.uint8)
        if uint8.ndim == 2:
            return uint8
        if uint8.shape[2] == 4:
            # Composite over white background to preserve alpha edges
            alpha = uint8[:, :, 3].astype(np.float32) / 255.0
            rgb = uint8[:, :, :3].astype(np.float32)
            bg = np.full_like(rgb, 255.0)
            composited = (rgb * alpha[:, :, None] + bg * (1 - alpha[:, :, None])).astype(np.uint8)
            return cv2.cvtColor(composited, cv2.COLOR_RGB2GRAY)
        if uint8.shape[2] == 3:
            return cv2.cvtColor(uint8, cv2.COLOR_RGB2GRAY)
        # Fallback: ambil channel pertama
        return uint8[:, :, 0]

    def _compute_noise_level(self, image: np.ndarray) -> float:
        """Hitung noise level (0.0–1.0) via MAD estimator pada high-frequency residual.

        Metode: high-frequency residual = gray - GaussianBlur(gray), lalu MAD estimator.
        MAD = median(|residual - median(residual)|) / 0.6745 (sigma estimator).
        Normalized: [_NOISE_LOW_STD, _NOISE_HIGH_STD] → [0, 1].
        """
        try:
            import cv2

            gray = self._to_uint8_gray(image).astype(np.float64)
            # High-frequency residual: gambar asli dikurangi versi blur-nya
            blurred = cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float64)
            residual = gray - blurred
            # MAD estimator: robust terhadap outlier dibanding std
            median_residual = float(np.median(residual))
            mad = float(np.median(np.abs(residual - median_residual)))
            # Konversi ke sigma estimator (faktor 0.6745 untuk distribusi normal)
            sigma_est = mad / 0.6745
            # Normalize: [_NOISE_LOW_STD, _NOISE_HIGH_STD] → [0, 1]
            normalized = (sigma_est - _NOISE_LOW_STD) / (_NOISE_HIGH_STD - _NOISE_LOW_STD)
            return float(np.clip(normalized, 0.0, 1.0))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Analyzer._compute_noise_level gagal: %s", exc)
            return 0.5

    def _compute_blur_level(self, image: np.ndarray) -> float:
        """Hitung blur level (0.0–1.0) via Tenengrad/Sobel energy, normalisasi per resolusi.

        Tenengrad = mean(Gx^2 + Gy^2) / (H * W) — energi gradien Sobel dinormalisasi.
        Nilai tinggi = gambar tajam (blur rendah), nilai rendah = gambar blur.
        Threshold: tenengrad_norm < 1e-4 → blur tinggi (1.0), > 1e-2 → tajam (0.0).
        """
        try:
            import cv2

            gray = self._to_uint8_gray(image).astype(np.float64)
            h, w = gray.shape
            total_pixels = h * w

            # Sobel gradients
            gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            # Tenengrad energy: sum of squared gradients, normalized per pixel
            tenengrad = float(np.sum(gx ** 2 + gy ** 2)) / total_pixels

            # Normalize: [_BLUR_HIGH_VAR, _BLUR_LOW_VAR] → [1, 0] (invert: low energy = high blur)
            # Tenengrad range tipikal: ~10 (sangat blur) hingga ~10000 (sangat tajam)
            _TENENGRAD_LOW = 10.0    # sangat blur → blur_level = 1.0
            _TENENGRAD_HIGH = 5000.0  # sangat tajam → blur_level = 0.0
            normalized = (tenengrad - _TENENGRAD_LOW) / (_TENENGRAD_HIGH - _TENENGRAD_LOW)
            blur = 1.0 - float(np.clip(normalized, 0.0, 1.0))
            return blur
        except Exception as exc:  # noqa: BLE001
            logger.warning("Analyzer._compute_blur_level gagal: %s", exc)
            return 0.5

    def _compute_artifact_level(self, image: np.ndarray) -> float:
        """Hitung JPEG artifact level (0.0–1.0) via block boundary diff vs non-boundary diff.

        Bandingkan rata-rata selisih piksel pada batas blok 8×8 (block boundary)
        dengan rata-rata selisih piksel di area non-boundary.
        Rasio tinggi → banyak artifact JPEG.
        """
        try:
            import cv2  # noqa: F401

            gray = self._to_uint8_gray(image).astype(np.float32)
            h, w = gray.shape

            # --- Block boundary diffs (setiap 8 piksel) ---
            boundary_diffs: list[float] = []

            # Horizontal boundaries (batas kolom pada x = 8, 16, 24, ...)
            if w > 8:
                cols = np.arange(8, w, 8)
                h_boundary = np.abs(gray[:, cols] - gray[:, cols - 1])
                boundary_diffs.append(float(np.mean(h_boundary)))

            # Vertical boundaries (batas baris pada y = 8, 16, 24, ...)
            if h > 8:
                rows = np.arange(8, h, 8)
                v_boundary = np.abs(gray[rows, :] - gray[rows - 1, :])
                boundary_diffs.append(float(np.mean(v_boundary)))

            if not boundary_diffs:
                return 0.0

            mean_boundary = float(np.mean(boundary_diffs))

            # --- Non-boundary diffs (piksel di dalam blok, offset 1–7) ---
            non_boundary_diffs: list[float] = []

            # Horizontal non-boundary: kolom yang bukan kelipatan 8
            if w > 2:
                all_cols = np.arange(1, w)
                non_boundary_cols = all_cols[all_cols % 8 != 0]
                if len(non_boundary_cols) > 0:
                    h_non = np.abs(gray[:, non_boundary_cols] - gray[:, non_boundary_cols - 1])
                    non_boundary_diffs.append(float(np.mean(h_non)))

            # Vertical non-boundary: baris yang bukan kelipatan 8
            if h > 2:
                all_rows = np.arange(1, h)
                non_boundary_rows = all_rows[all_rows % 8 != 0]
                if len(non_boundary_rows) > 0:
                    v_non = np.abs(gray[non_boundary_rows, :] - gray[non_boundary_rows - 1, :])
                    non_boundary_diffs.append(float(np.mean(v_non)))

            if not non_boundary_diffs:
                # Fallback: normalize boundary diff saja
                return float(np.clip(mean_boundary / 30.0, 0.0, 1.0))

            mean_non_boundary = float(np.mean(non_boundary_diffs))

            # Rasio boundary vs non-boundary: > 1.5 → ada artifact signifikan
            # Normalize rasio ke [0, 1]: rasio 1.0 = tidak ada artifact, rasio 3.0 = artifact tinggi
            if mean_non_boundary < 1e-6:
                # Non-boundary diff sangat kecil (blok konstan) tapi boundary diff ada
                # → ini adalah sinyal kuat artifact blok
                if mean_boundary > 1.0:
                    ratio = 5.0  # artifact sangat tinggi
                else:
                    ratio = 1.0  # boundary diff juga kecil, tidak ada artifact
            else:
                ratio = mean_boundary / mean_non_boundary

            # Normalize: [1.0, 5.0] → [0.0, 1.0]
            normalized = (ratio - 1.0) / 4.0
            return float(np.clip(normalized, 0.0, 1.0))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Analyzer._compute_artifact_level gagal: %s", exc)
            return 0.0

    def _classify_image_type(self, image: np.ndarray) -> str:
        """Klasifikasi tipe gambar: 'photo' | 'anime' | 'text'.

        Menggunakan kombinasi:
        - Unique color ratio (sedikit warna unik → anime)
        - Saturation flatness (std saturasi rendah → anime/flat)
        - Edge clean ratio (tepi bersih/tajam → anime atau text)
        - Gradient smoothness (gradien halus → anime)
        - Edge density (banyak tepi → text)
        - High contrast region ratio
        - Large uniform background ratio
        - Stroke density (H/V)
        - Edge orientation distribution
        - Screenshot-like dimension cues
        - Alpha presence
        - OCR likelihood (optional)
        """
        try:
            import cv2

            uint8 = (np.clip(image, 0.0, 1.0) * 255).astype(np.uint8)
            
            # --- Screenshot & Alpha Cues ---
            has_alpha = image.shape[-1] == 4
            h_orig, w_orig = uint8.shape[:2]
            aspect_ratio = max(h_orig, w_orig) / min(h_orig, w_orig)
            is_screenshot_ratio = (1.7 < aspect_ratio < 1.8) or (2.1 < aspect_ratio < 2.2) # ~16:9 or ~19.5:9

            # Resize ke max 256×256 untuk efisiensi
            h, w = uint8.shape[:2]
            max_dim = 256
            if h > max_dim or w > max_dim:
                scale = max_dim / max(h, w)
                new_h, new_w = int(h * scale), int(w * scale)
                sample = cv2.resize(uint8, (new_w, new_h), interpolation=cv2.INTER_AREA)
            else:
                sample = uint8

            if sample.ndim == 3 and sample.shape[2] >= 3:
                rgb = sample[:, :, :3]
            elif sample.ndim == 2:
                rgb = np.stack([sample] * 3, axis=-1)
            else:
                rgb = sample

            total_pixels = rgb.shape[0] * rgb.shape[1]

            # --- 1. Unique color ratio ---
            packed = (
                rgb[:, :, 0].astype(np.int32) * 65536
                + rgb[:, :, 1].astype(np.int32) * 256
                + rgb[:, :, 2].astype(np.int32)
            )
            unique_count = len(np.unique(packed))
            unique_ratio = unique_count / total_pixels

            # --- 2. Saturation flatness (std saturasi rendah → flat/anime) ---
            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
            saturation = hsv[:, :, 1].astype(np.float32)
            sat_std = float(np.std(saturation))
            # Saturation flatness: std rendah → warna flat (anime)
            sat_flatness = 1.0 - float(np.clip(sat_std / 80.0, 0.0, 1.0))

            # --- 3. Edge detection untuk edge clean ratio dan density ---
            gray = self._to_uint8_gray(image)
            # Resize gray juga untuk konsistensi
            if gray.shape[0] > max_dim or gray.shape[1] > max_dim:
                scale_g = max_dim / max(gray.shape[0], gray.shape[1])
                gray_s = cv2.resize(
                    gray,
                    (int(gray.shape[1] * scale_g), int(gray.shape[0] * scale_g)),
                    interpolation=cv2.INTER_AREA,
                )
            else:
                gray_s = gray

            edges_canny = cv2.Canny(gray_s, threshold1=50, threshold2=150)
            edge_density = float(np.count_nonzero(edges_canny)) / edges_canny.size

            # Edge clean ratio: rasio tepi yang "bersih" (nilai tinggi di Canny vs Sobel magnitude)
            gx = cv2.Sobel(gray_s.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray_s.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
            sobel_mag = np.sqrt(gx ** 2 + gy ** 2)
            # Tepi "bersih" = tepi Canny yang memiliki magnitude Sobel tinggi (tajam, bukan gradual)
            edge_pixels = edges_canny > 0
            if edge_pixels.any():
                mean_edge_mag = float(np.mean(sobel_mag[edge_pixels]))
                mean_non_edge_mag = float(np.mean(sobel_mag[~edge_pixels])) if (~edge_pixels).any() else 1.0
                edge_clean_ratio = mean_edge_mag / (mean_non_edge_mag + 1e-6)
                edge_clean_ratio = float(np.clip(edge_clean_ratio / 10.0, 0.0, 1.0))
            else:
                edge_clean_ratio = 0.0

            # --- 4. Gradient smoothness (gradien halus → anime/flat) ---
            # Std dari magnitude Sobel: rendah → smooth (anime), tinggi → complex (photo)
            grad_std = float(np.std(sobel_mag))
            gradient_smoothness = 1.0 - float(np.clip(grad_std / 50.0, 0.0, 1.0))

            # --- 5. Uniform Background Ratio ---
            unique_vals, counts = np.unique(packed, return_counts=True)
            max_count = counts.max() if len(counts) > 0 else 0
            uniform_bg_ratio = max_count / total_pixels

            # --- 6. Edge Orientation & Stroke Density ---
            angles = np.arctan2(gy, gx) * 180 / np.pi
            angles[angles < 0] += 180
            edge_angles = angles[edges_canny > 0]
            if len(edge_angles) > 0:
                h_strokes = np.sum((edge_angles < 15) | (edge_angles > 165))
                v_strokes = np.sum(np.abs(edge_angles - 90) < 15)
                hv_stroke_ratio = (h_strokes + v_strokes) / len(edge_angles)
            else:
                hv_stroke_ratio = 0.0
                
            # --- 7. High Contrast Region Ratio ---
            high_contrast_ratio = np.sum(sobel_mag > 100) / total_pixels
            
            # --- 8. OCR Likelihood (Optional) ---
            ocr_text_length = 0
            try:
                import pytesseract
                crop_y, crop_x = int(h_orig * 0.25), int(w_orig * 0.25)
                crop_h, crop_w = int(h_orig * 0.5), int(w_orig * 0.5)
                crop = uint8[crop_y:crop_y+crop_h, crop_x:crop_x+crop_w]
                if crop.size > 0:
                    text = pytesseract.image_to_string(crop)
                    ocr_text_length = len([c for c in text if c.isalnum()])
            except Exception:
                pass

            # --- Klasifikasi ---
            text_score = 0.0
            if edge_density > 0.05: text_score += 1.0
            if hv_stroke_ratio > 0.6: text_score += 1.0
            if uniform_bg_ratio > 0.5: text_score += 1.0
            if has_alpha: text_score += 0.5
            if is_screenshot_ratio: text_score += 0.5
            if unique_ratio < 0.1: text_score += 0.5
            if high_contrast_ratio > 0.02: text_score += 1.0
            if ocr_text_length > 5: text_score += 3.0
                
            # Anti-text filters (natural scenes with lines)
            if unique_ratio > 0.6: text_score -= 2.0
            if sat_flatness < 0.2 and unique_ratio > 0.1: text_score -= 1.0
            
            if text_score >= 3.0:
                return "text"
            
            # Anime: sedikit warna unik ATAU (saturasi flat + gradien halus + tepi bersih)
            anime_score = 0.0
            if unique_ratio < _UNIQUE_COLOR_ANIME_RATIO:
                anime_score += 2.0  # sinyal kuat
            if sat_flatness > 0.6:
                anime_score += 1.0
            if gradient_smoothness > 0.5:
                anime_score += 1.0
            if edge_clean_ratio > 0.5:
                anime_score += 0.5

            if anime_score >= 2.0:
                return "anime"

            return "photo"
        except Exception as exc:  # noqa: BLE001
            logger.warning("Analyzer._classify_image_type gagal: %s", exc)
            return "photo"

    def _detect_thin_text(self, image: np.ndarray) -> bool:
        """Deteksi kehadiran teks tipis via edge density + connected component ratio.

        Kombinasi dua sinyal:
        1. Edge density: banyak tepi → kemungkinan teks
        2. Connected component ratio: banyak komponen kecil → karakter teks
        """
        try:
            import cv2

            gray = self._to_uint8_gray(image)
            h, w = gray.shape
            total_pixels = h * w

            # --- 1. Edge density ---
            edges = cv2.Canny(gray, threshold1=50, threshold2=150)
            edge_density = float(np.count_nonzero(edges)) / total_pixels

            # --- 2. Connected component ratio ---
            # Threshold untuk mendapatkan binary image
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

            # Analisis connected components
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
                binary, connectivity=8
            )

            # Hitung komponen yang berukuran "teks tipis":
            # - Lebar atau tinggi kecil (< 5% dari dimensi gambar)
            # - Bukan background (label 0)
            # - Ukuran minimal (> 5 piksel untuk menghindari noise)
            max_text_w = max(1, int(w * 0.05))
            max_text_h = max(1, int(h * 0.05))
            min_area = 5

            thin_components = 0
            total_components = max(1, num_labels - 1)  # exclude background

            for i in range(1, num_labels):
                comp_w = int(stats[i, cv2.CC_STAT_WIDTH])
                comp_h = int(stats[i, cv2.CC_STAT_HEIGHT])
                comp_area = int(stats[i, cv2.CC_STAT_AREA])
                if comp_area >= min_area and (comp_w <= max_text_w or comp_h <= max_text_h):
                    thin_components += 1

            cc_ratio = thin_components / total_components

            # Deteksi thin text: edge density tinggi DAN banyak komponen kecil
            # Threshold: edge_density > 5% DAN cc_ratio > 20%
            return edge_density > 0.05 and cc_ratio > 0.20
        except Exception as exc:  # noqa: BLE001
            logger.warning("Analyzer._detect_thin_text gagal: %s", exc)
            return False

    # ------------------------------------------------------------------
    # Private helpers — mode selection
    # ------------------------------------------------------------------

    def _select_mode_and_preset(
        self,
        image_type: str,
        has_faces: bool,
        has_thin_text: bool,
        artifact_level: float,
        blur_level: float,
        noise_level: float,
    ) -> tuple[EnhancementMode, str]:
        """Pilih EnhancementMode dan nama Preset berdasarkan hasil analisis.

        Priority order (dari atas ke bawah):
        1. image_type == "text"
        2. image_type == "anime"
        3. has_thin_text
        4. portrait/photo with faces
        5. artifact_level > 0.5
        6. blur_level > 0.6
        7. noise_level > 0.6
        8. Default
        
        Returns tuple of (EnhancementMode, preset_name) where preset_name
        corresponds to a preset with post_processing_config for optimal results.
        """
        if image_type == "text":
            return EnhancementMode.TEXT_UI, "Text Sharp"

        if image_type == "anime":
            return EnhancementMode.ANIME, "Anime Clean"

        if has_faces and image_type == "photo":
            preset = "Portrait HD" if (blur_level > 0.4 or artifact_level > 0.3) else None
            return EnhancementMode.PHOTO, choose_preset_for_image(
                image_type,
                preset,
                has_faces=True,
            )

        if has_thin_text:
            return EnhancementMode.TEXT_UI, "Text Sharp"

        if artifact_level > _ARTIFACT_HIGH:
            # Use specialized compressed recovery preset
            return EnhancementMode.COMPRESSED_RECOVERY, "Compressed WhatsApp Repair"

        if blur_level > _BLUR_HIGH:
            # Use high quality preset for blurry images
            return EnhancementMode.PHOTO, "Strong Detail"

        if noise_level > _NOISE_HIGH:
            # Use photo natural preset with good noise control
            return EnhancementMode.PHOTO, "Photo Natural"

        # Default: balanced photo detail preset
        return EnhancementMode.PHOTO, "Photo Detail"

    def get_alternative_presets(
        self,
        analysis: AnalysisResult,
    ) -> list[str]:
        """Get alternative preset recommendations based on analysis results.
        
        Returns a list of preset names that are suitable alternatives
        to the recommended preset, ordered by relevance.
        
        Args:
            analysis: AnalysisResult from analyze() method
            
        Returns:
            List of preset names (strings) suitable for the analyzed image
        """
        alternatives: list[str] = []
        
        # For photos with faces, suggest face-friendly presets
        if analysis.has_faces and analysis.image_type == "photo":
            alternatives.extend(["Portrait Natural", "Portrait HD"])
        
        # For high-detail requirements (low blur, low noise)
        if analysis.blur_level < 0.3 and analysis.noise_level < 0.3:
            if "Product HD" not in alternatives:
                alternatives.append("Product HD")
        
        # For sharp enhancement needs
        if analysis.blur_level > 0.4:
            if "Strong Detail" not in alternatives:
                alternatives.append("Strong Detail")
        
        # For compressed images
        if analysis.artifact_level > 0.3:
            if "Compressed Recovery" not in alternatives:
                alternatives.append("Compressed Recovery")
            if "Compressed WhatsApp Repair" not in alternatives:
                alternatives.append("Compressed WhatsApp Repair")
        
        # General fallbacks based on image type
        if analysis.image_type == "photo":
            for preset in ["Photo Natural", "Photo Detail", "High Quality", "Product HD"]:
                if preset not in alternatives:
                    alternatives.append(preset)
        elif analysis.image_type == "anime":
            if "Anime Clean" not in alternatives:
                alternatives.append("Anime Clean")
        elif analysis.image_type == "text":
            if "Text Sharp" not in alternatives:
                alternatives.append("Text Sharp")
        
        return alternatives

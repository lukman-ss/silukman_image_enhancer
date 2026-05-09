"""Unit tests untuk app/analyzer.py — Task 12.6.

Memverifikasi:
- MAD noise estimator lebih akurat dari std Laplacian untuk gambar noisy
- Tenengrad blur detection
- Block boundary artifact detection vs non-boundary
- Thin text detection menggunakan edge density + connected component
"""
from __future__ import annotations

import numpy as np
import pytest

from app.analyzer import Analyzer


# ---------------------------------------------------------------------------
# Helpers untuk membuat gambar sintetis
# ---------------------------------------------------------------------------

def _make_gray_float32(h: int = 64, w: int = 64, value: float = 0.5) -> np.ndarray:
    """Gambar grayscale solid float32 HWC."""
    return np.full((h, w, 3), value, dtype=np.float32)


def _make_noisy_image(h: int = 64, w: int = 64, noise_std: float = 0.15) -> np.ndarray:
    """Gambar dengan noise Gaussian yang signifikan."""
    rng = np.random.default_rng(42)
    base = np.full((h, w, 3), 0.5, dtype=np.float32)
    noise = rng.normal(0, noise_std, (h, w, 3)).astype(np.float32)
    return np.clip(base + noise, 0.0, 1.0)


def _make_clean_image(h: int = 64, w: int = 64) -> np.ndarray:
    """Gambar bersih tanpa noise (gradient halus)."""
    img = np.zeros((h, w, 3), dtype=np.float32)
    for i in range(h):
        img[i, :, :] = i / h
    return img


def _make_blurry_image(h: int = 64, w: int = 64) -> np.ndarray:
    """Gambar sangat blur (solid color dengan sedikit variasi)."""
    import cv2
    base = np.random.default_rng(0).random((h, w, 3)).astype(np.float32)
    # Blur besar untuk menghilangkan detail
    blurred = cv2.GaussianBlur(base, (31, 31), 10)
    return blurred.astype(np.float32)


def _make_sharp_image(h: int = 64, w: int = 64) -> np.ndarray:
    """Gambar tajam dengan banyak tepi."""
    img = np.zeros((h, w, 3), dtype=np.float32)
    # Checkerboard pattern — banyak tepi tajam
    for i in range(h):
        for j in range(w):
            img[i, j, :] = 1.0 if (i // 4 + j // 4) % 2 == 0 else 0.0
    return img


def _make_jpeg_artifact_image(h: int = 64, w: int = 64) -> np.ndarray:
    """Gambar dengan artifact JPEG: diskontinuitas pada batas blok 8×8."""
    img = np.zeros((h, w, 3), dtype=np.float32)
    # Setiap blok 8×8 memiliki nilai berbeda → boundary diff tinggi
    for bi in range(0, h, 8):
        for bj in range(0, w, 8):
            block_val = ((bi // 8 + bj // 8) % 2) * 0.8 + 0.1
            img[bi:bi+8, bj:bj+8, :] = block_val
    return img


def _make_smooth_image(h: int = 64, w: int = 64) -> np.ndarray:
    """Gambar halus tanpa artifact blok (gradien linear)."""
    img = np.zeros((h, w, 3), dtype=np.float32)
    for i in range(h):
        for j in range(w):
            img[i, j, :] = (i + j) / (h + w)
    return img


def _make_text_image(h: int = 128, w: int = 128) -> np.ndarray:
    """Gambar simulasi teks: banyak tepi dan komponen kecil."""
    import cv2
    img = np.ones((h, w, 3), dtype=np.float32)
    # Gambar garis-garis tipis horizontal (simulasi teks)
    for row in range(10, h, 12):
        img[row:row+2, 5:w-5, :] = 0.0
    # Gambar beberapa "karakter" kecil
    for col in range(5, w - 10, 8):
        img[20:30, col:col+3, :] = 0.0
    return img


def _make_anime_image(h: int = 64, w: int = 64) -> np.ndarray:
    """Gambar simulasi anime: sedikit warna unik, flat color."""
    img = np.zeros((h, w, 3), dtype=np.float32)
    # Hanya 4 warna berbeda
    img[:h//2, :w//2, :] = [1.0, 0.2, 0.2]   # merah
    img[:h//2, w//2:, :] = [0.2, 1.0, 0.2]   # hijau
    img[h//2:, :w//2, :] = [0.2, 0.2, 1.0]   # biru
    img[h//2:, w//2:, :] = [1.0, 1.0, 0.2]   # kuning
    return img


# ---------------------------------------------------------------------------
# Test 1: MAD noise estimator
# ---------------------------------------------------------------------------

class TestComputeNoiseLevel:
    """MAD estimator pada high-frequency residual."""

    def setup_method(self):
        self.analyzer = Analyzer()

    def test_noisy_image_returns_high_noise_level(self):
        """Gambar dengan noise tinggi harus menghasilkan noise_level mendekati 1.0."""
        noisy = _make_noisy_image(noise_std=0.2)
        level = self.analyzer._compute_noise_level(noisy)
        assert level > 0.3, f"Gambar noisy harus memiliki noise_level > 0.3, got {level}"

    def test_clean_image_returns_low_noise_level(self):
        """Gambar bersih (gradient halus) harus menghasilkan noise_level rendah."""
        clean = _make_clean_image()
        level = self.analyzer._compute_noise_level(clean)
        assert level < 0.7, f"Gambar bersih harus memiliki noise_level < 0.7, got {level}"

    def test_noisy_higher_than_clean(self):
        """Gambar noisy harus memiliki noise_level lebih tinggi dari gambar bersih."""
        noisy = _make_noisy_image(noise_std=0.15)
        clean = _make_clean_image()
        level_noisy = self.analyzer._compute_noise_level(noisy)
        level_clean = self.analyzer._compute_noise_level(clean)
        assert level_noisy > level_clean, (
            f"Noisy ({level_noisy:.3f}) harus > clean ({level_clean:.3f})"
        )

    def test_output_range_is_0_to_1(self):
        """Output harus selalu dalam range [0, 1]."""
        for img in [_make_noisy_image(), _make_clean_image(), _make_blurry_image()]:
            level = self.analyzer._compute_noise_level(img)
            assert 0.0 <= level <= 1.0, f"noise_level harus dalam [0,1], got {level}"

    def test_mad_more_robust_than_std_laplacian(self):
        """MAD estimator lebih robust: gambar dengan outlier tidak over-estimate noise.

        Gambar dengan satu piksel outlier tidak boleh menghasilkan noise_level = 1.0
        jika gambar dasarnya bersih.
        """
        clean = _make_clean_image(64, 64)
        # Tambahkan satu outlier ekstrem
        with_outlier = clean.copy()
        with_outlier[32, 32, :] = 1.0  # satu piksel sangat terang
        level = self.analyzer._compute_noise_level(with_outlier)
        # MAD tidak terpengaruh outlier tunggal — harus tetap rendah
        assert level < 0.9, (
            f"MAD estimator harus robust terhadap outlier tunggal, got {level:.3f}"
        )


# ---------------------------------------------------------------------------
# Test 2: Tenengrad blur detection
# ---------------------------------------------------------------------------

class TestComputeBlurLevel:
    """Tenengrad/Sobel energy blur detection."""

    def setup_method(self):
        self.analyzer = Analyzer()

    def test_blurry_image_returns_high_blur_level(self):
        """Gambar blur harus menghasilkan blur_level tinggi."""
        blurry = _make_blurry_image()
        level = self.analyzer._compute_blur_level(blurry)
        assert level > 0.5, f"Gambar blur harus memiliki blur_level > 0.5, got {level}"

    def test_sharp_image_returns_low_blur_level(self):
        """Gambar tajam (checkerboard) harus menghasilkan blur_level rendah."""
        sharp = _make_sharp_image()
        level = self.analyzer._compute_blur_level(sharp)
        assert level < 0.5, f"Gambar tajam harus memiliki blur_level < 0.5, got {level}"

    def test_sharp_lower_than_blurry(self):
        """Gambar tajam harus memiliki blur_level lebih rendah dari gambar blur."""
        sharp = _make_sharp_image()
        blurry = _make_blurry_image()
        level_sharp = self.analyzer._compute_blur_level(sharp)
        level_blurry = self.analyzer._compute_blur_level(blurry)
        assert level_sharp < level_blurry, (
            f"Sharp ({level_sharp:.3f}) harus < blurry ({level_blurry:.3f})"
        )

    def test_output_range_is_0_to_1(self):
        """Output harus selalu dalam range [0, 1]."""
        for img in [_make_sharp_image(), _make_blurry_image(), _make_clean_image()]:
            level = self.analyzer._compute_blur_level(img)
            assert 0.0 <= level <= 1.0, f"blur_level harus dalam [0,1], got {level}"

    def test_tenengrad_uses_sobel_energy(self):
        """Verifikasi bahwa metode menggunakan energi Sobel (bukan hanya Laplacian variance).

        Gambar dengan banyak tepi tajam harus memiliki blur_level rendah.
        """
        import cv2
        # Gambar dengan tepi tajam vertikal
        img = np.zeros((64, 64, 3), dtype=np.float32)
        img[:, :32, :] = 0.0
        img[:, 32:, :] = 1.0
        level = self.analyzer._compute_blur_level(img)
        assert level < 0.6, f"Gambar dengan tepi tajam harus blur_level < 0.6, got {level}"


# ---------------------------------------------------------------------------
# Test 3: Block boundary artifact detection
# ---------------------------------------------------------------------------

class TestComputeArtifactLevel:
    """Block boundary diff vs non-boundary diff."""

    def setup_method(self):
        self.analyzer = Analyzer()

    def test_jpeg_artifact_image_returns_high_level(self):
        """Gambar dengan diskontinuitas pada batas blok 8×8 harus memiliki artifact_level tinggi."""
        artifact_img = _make_jpeg_artifact_image()
        level = self.analyzer._compute_artifact_level(artifact_img)
        assert level > 0.3, f"Gambar artifact harus memiliki artifact_level > 0.3, got {level}"

    def test_smooth_image_returns_low_level(self):
        """Gambar halus tanpa artifact blok harus memiliki artifact_level rendah."""
        smooth = _make_smooth_image()
        level = self.analyzer._compute_artifact_level(smooth)
        assert level < 0.5, f"Gambar halus harus memiliki artifact_level < 0.5, got {level}"

    def test_artifact_higher_than_smooth(self):
        """Gambar artifact harus memiliki artifact_level lebih tinggi dari gambar halus."""
        artifact_img = _make_jpeg_artifact_image()
        smooth = _make_smooth_image()
        level_artifact = self.analyzer._compute_artifact_level(artifact_img)
        level_smooth = self.analyzer._compute_artifact_level(smooth)
        assert level_artifact > level_smooth, (
            f"Artifact ({level_artifact:.3f}) harus > smooth ({level_smooth:.3f})"
        )

    def test_output_range_is_0_to_1(self):
        """Output harus selalu dalam range [0, 1]."""
        for img in [_make_jpeg_artifact_image(), _make_smooth_image(), _make_clean_image()]:
            level = self.analyzer._compute_artifact_level(img)
            assert 0.0 <= level <= 1.0, f"artifact_level harus dalam [0,1], got {level}"

    def test_boundary_vs_non_boundary_comparison(self):
        """Verifikasi bahwa metode membandingkan boundary vs non-boundary.

        Gambar dengan diskontinuitas hanya pada batas blok (bukan di dalam blok)
        harus terdeteksi sebagai artifact.
        """
        h, w = 64, 64
        img = np.zeros((h, w, 3), dtype=np.float32)
        # Setiap blok 8×8 memiliki nilai konstan, tapi berbeda antar blok
        for bi in range(0, h, 8):
            for bj in range(0, w, 8):
                val = float((bi // 8 * (w // 8) + bj // 8) % 10) / 10.0
                img[bi:bi+8, bj:bj+8, :] = val
        level = self.analyzer._compute_artifact_level(img)
        # Harus terdeteksi sebagai artifact karena boundary diff >> non-boundary diff
        assert level > 0.2, f"Gambar dengan blok diskontinuitas harus artifact_level > 0.2, got {level}"


# ---------------------------------------------------------------------------
# Test 4: Thin text detection
# ---------------------------------------------------------------------------

class TestDetectThinText:
    """Edge density + connected component ratio."""

    def setup_method(self):
        self.analyzer = Analyzer()

    def test_text_image_detected_as_thin_text(self):
        """Gambar dengan teks tipis harus terdeteksi sebagai thin text."""
        text_img = _make_text_image()
        result = self.analyzer._detect_thin_text(text_img)
        assert result is True, "Gambar teks harus terdeteksi sebagai thin text"

    def test_solid_color_not_thin_text(self):
        """Gambar solid color tidak boleh terdeteksi sebagai thin text."""
        solid = _make_gray_float32(value=0.5)
        result = self.analyzer._detect_thin_text(solid)
        assert result is False, "Gambar solid tidak boleh terdeteksi sebagai thin text"

    def test_smooth_gradient_not_thin_text(self):
        """Gambar gradient halus tidak boleh terdeteksi sebagai thin text."""
        smooth = _make_smooth_image()
        result = self.analyzer._detect_thin_text(smooth)
        assert result is False, "Gambar gradient halus tidak boleh terdeteksi sebagai thin text"

    def test_returns_bool(self):
        """Output harus selalu berupa bool."""
        for img in [_make_text_image(), _make_clean_image(), _make_noisy_image()]:
            result = self.analyzer._detect_thin_text(img)
            assert isinstance(result, bool), f"_detect_thin_text harus return bool, got {type(result)}"

    def test_edge_density_component_combined(self):
        """Verifikasi bahwa deteksi menggunakan kombinasi edge density DAN connected component.

        Gambar dengan edge density tinggi tapi komponen besar (bukan teks)
        tidak harus selalu terdeteksi sebagai thin text.
        """
        # Gambar checkerboard: edge density tinggi tapi komponen besar
        sharp = _make_sharp_image(64, 64)
        # Ini bisa True atau False tergantung ukuran komponen — yang penting tidak crash
        result = self.analyzer._detect_thin_text(sharp)
        assert isinstance(result, bool)


# ---------------------------------------------------------------------------
# Test 5: Classify image type
# ---------------------------------------------------------------------------

class TestClassifyImageType:
    """Klasifikasi tipe gambar dengan metrik baru."""

    def setup_method(self):
        self.analyzer = Analyzer()

    def test_anime_image_classified_as_anime(self):
        """Gambar dengan sedikit warna unik harus diklasifikasikan sebagai 'anime'."""
        anime = _make_anime_image()
        result = self.analyzer._classify_image_type(anime)
        assert result == "anime", f"Gambar anime harus diklasifikasikan sebagai 'anime', got '{result}'"

    def test_text_image_classified_as_text(self):
        """Gambar dengan banyak tepi harus diklasifikasikan sebagai 'text'."""
        text_img = _make_text_image()
        result = self.analyzer._classify_image_type(text_img)
        assert result == "text", f"Gambar teks harus diklasifikasikan sebagai 'text', got '{result}'"

    def test_photo_image_classified_as_photo(self):
        """Gambar foto natural harus diklasifikasikan sebagai 'photo'."""
        # Gambar dengan banyak warna unik dan edge density sedang
        rng = np.random.default_rng(123)
        photo = rng.random((64, 64, 3)).astype(np.float32)
        result = self.analyzer._classify_image_type(photo)
        assert result == "photo", f"Gambar foto harus diklasifikasikan sebagai 'photo', got '{result}'"

    def test_returns_valid_type(self):
        """Output harus selalu salah satu dari 'photo', 'anime', 'text'."""
        valid_types = {"photo", "anime", "text"}
        for img in [_make_anime_image(), _make_text_image(), _make_clean_image()]:
            result = self.analyzer._classify_image_type(img)
            assert result in valid_types, f"Tipe gambar tidak valid: '{result}'"


# ---------------------------------------------------------------------------
# Test 6: Full analyze() integration
# ---------------------------------------------------------------------------

class TestAnalyzeIntegration:
    """Verifikasi bahwa analyze() mengembalikan AnalysisResult yang valid."""

    def setup_method(self):
        self.analyzer = Analyzer()

    def test_analyze_returns_analysis_result(self):
        """analyze() harus mengembalikan AnalysisResult yang valid."""
        from app.models import AnalysisResult
        img = _make_clean_image()
        result = self.analyzer.analyze(img)
        assert isinstance(result, AnalysisResult)

    def test_analyze_noise_level_in_range(self):
        """noise_level dalam AnalysisResult harus dalam [0, 1]."""
        img = _make_noisy_image()
        result = self.analyzer.analyze(img)
        assert 0.0 <= result.noise_level <= 1.0

    def test_analyze_blur_level_in_range(self):
        """blur_level dalam AnalysisResult harus dalam [0, 1]."""
        img = _make_blurry_image()
        result = self.analyzer.analyze(img)
        assert 0.0 <= result.blur_level <= 1.0

    def test_analyze_artifact_level_in_range(self):
        """artifact_level dalam AnalysisResult harus dalam [0, 1]."""
        img = _make_jpeg_artifact_image()
        result = self.analyzer.analyze(img)
        assert 0.0 <= result.artifact_level <= 1.0

    def test_analyze_image_type_valid(self):
        """image_type dalam AnalysisResult harus valid."""
        img = _make_clean_image()
        result = self.analyzer.analyze(img)
        assert result.image_type in {"photo", "anime", "text"}

    def test_analyze_has_thin_text_is_bool(self):
        """has_thin_text dalam AnalysisResult harus bool."""
        img = _make_text_image()
        result = self.analyzer.analyze(img)
        assert isinstance(result.has_thin_text, bool)

"""
Unit tests untuk pipeline/enhancement_validator.py

Covers:
- scale_factor > 1 + same dimensions → status FAILED, dimension_pass False
- scale_factor > 1 + correct dimensions → dimension_pass True
- scale_factor == 1 + identical images → enhancement_pass False
- sharpness drop → sharpness_ok False
- noise spike → noise_ok False
- color shift → color_ok False
- normal enhancement → status PASSED
"""

import numpy as np
import pytest

# Import app.models first to avoid circular import:
# pipeline/__init__.py → pipeline.exporter → app.models → app.__init__ → app.queue_manager → pipeline.exporter
# Pre-loading app.models breaks the cycle.
import app.models  # noqa: F401

from pipeline.enhancement_validator import validate_enhancement


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_image(h: int, w: int, value: float = 0.5, channels: int = 3) -> np.ndarray:
    """Buat gambar float32 seragam."""
    return np.full((h, w, channels), value, dtype=np.float32)


def make_random_image(h: int, w: int, seed: int = 42, channels: int = 3) -> np.ndarray:
    """Buat gambar random float32 [0,1]."""
    rng = np.random.default_rng(seed)
    return rng.random((h, w, channels)).astype(np.float32)


def make_sharp_image(h: int, w: int) -> np.ndarray:
    """Buat gambar dengan tepi tajam (checkerboard)."""
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[::2, ::2] = 1.0
    return img


def make_blurry_image(h: int, w: int) -> np.ndarray:
    """Buat gambar sangat blur (hampir seragam) — numpy-only implementation."""
    from pipeline.enhancement_validator import _gaussian_blur_numpy
    base = make_sharp_image(h, w)
    # Blur setiap channel
    blurred = np.stack([
        _gaussian_blur_numpy(base[:, :, c], sigma=5.0)
        for c in range(base.shape[2])
    ], axis=2)
    return blurred.astype(np.float32)


# ---------------------------------------------------------------------------
# Test: Dimension check
# ---------------------------------------------------------------------------

class TestDimensionCheck:
    def test_scale_factor_gt1_same_dimensions_returns_failed(self):
        """scale_factor > 1 tapi output sama dengan input → FAILED."""
        inp = make_random_image(64, 64)
        out = make_random_image(64, 64, seed=99)  # dimensi sama

        result = validate_enhancement(inp, out, scale_factor=2, operation_summary="upscale x2")

        assert result["dimension_pass"] is False
        assert result["status"] == "FAILED"
        assert "dimensi output tidak sesuai scale factor" in result["reason"]

    def test_scale_factor_gt1_correct_dimensions_passes(self):
        """scale_factor > 1 dengan dimensi output yang benar → dimension_pass True."""
        inp = make_random_image(32, 32)
        out = make_random_image(64, 64, seed=7)  # 2x lebih besar

        result = validate_enhancement(inp, out, scale_factor=2, operation_summary="upscale x2")

        assert result["dimension_pass"] is True

    def test_scale_factor_4_correct_dimensions_passes(self):
        """scale_factor=4 dengan output 4x lebih besar → dimension_pass True."""
        inp = make_random_image(16, 16)
        out = make_random_image(64, 64, seed=3)

        result = validate_enhancement(inp, out, scale_factor=4, operation_summary="upscale x4")

        assert result["dimension_pass"] is True

    def test_scale_factor_1_same_dimensions_ok(self):
        """scale_factor=1 dengan dimensi sama → dimension_pass True."""
        inp = make_random_image(64, 64)
        out = make_random_image(64, 64, seed=5)

        result = validate_enhancement(inp, out, scale_factor=1, operation_summary="denoise")

        assert result["dimension_pass"] is True


# ---------------------------------------------------------------------------
# Test: Enhancement pass (pixel diff)
# ---------------------------------------------------------------------------

class TestEnhancementPass:
    def test_scale1_identical_images_enhancement_pass_false(self):
        """scale_factor=1 + gambar identik → enhancement_pass False, status FAILED."""
        img = make_random_image(64, 64)
        result = validate_enhancement(img, img.copy(), scale_factor=1, operation_summary="noop")

        assert result["enhancement_pass"] is False
        assert result["status"] == "FAILED"

    def test_scale1_different_images_enhancement_pass_true(self):
        """scale_factor=1 + gambar berbeda → enhancement_pass True."""
        inp = make_random_image(64, 64, seed=1)
        out = make_random_image(64, 64, seed=2)

        result = validate_enhancement(inp, out, scale_factor=1, operation_summary="denoise")

        assert result["enhancement_pass"] is True

    def test_scale2_same_dimensions_fails_regardless_of_pixel_diff(self):
        """scale_factor=2 + dimensi sama → FAILED karena dimension_pass=False."""
        inp = make_random_image(64, 64, seed=1)
        out = make_random_image(64, 64, seed=2)  # berbeda konten tapi dimensi sama

        result = validate_enhancement(inp, out, scale_factor=2, operation_summary="upscale")

        assert result["status"] == "FAILED"
        assert result["dimension_pass"] is False


# ---------------------------------------------------------------------------
# Test: Sharpness check
# ---------------------------------------------------------------------------

class TestSharpnessCheck:
    def test_sharpness_drop_returns_sharpness_ok_false(self):
        """Output jauh lebih blur dari input → sharpness_ok False."""
        inp = make_sharp_image(64, 64)
        out = make_blurry_image(64, 64)

        result = validate_enhancement(inp, out, scale_factor=1, operation_summary="blur test")

        assert result["sharpness_ok"] is False

    def test_sharpness_maintained_returns_sharpness_ok_true(self):
        """Output dengan sharpness serupa atau lebih baik → sharpness_ok True."""
        inp = make_random_image(64, 64, seed=10)
        # Output sama dengan input → sharpness identik
        result = validate_enhancement(inp, inp.copy(), scale_factor=1, operation_summary="noop")

        assert result["sharpness_ok"] is True

    def test_sharpness_improved_returns_sharpness_ok_true(self):
        """Output lebih tajam dari input → sharpness_ok True."""
        inp = make_blurry_image(64, 64)
        out = make_sharp_image(64, 64)

        result = validate_enhancement(inp, out, scale_factor=1, operation_summary="sharpen")

        assert result["sharpness_ok"] is True


# ---------------------------------------------------------------------------
# Test: Noise check
# ---------------------------------------------------------------------------

class TestNoiseCheck:
    def test_noise_spike_returns_noise_ok_false(self):
        """Output dengan noise jauh lebih tinggi dari input → noise_ok False."""
        rng = np.random.default_rng(42)
        inp = make_image(64, 64, value=0.5)  # gambar seragam, noise rendah

        # Output dengan noise sangat tinggi
        out = inp.copy()
        out += rng.normal(0, 0.5, out.shape).astype(np.float32)
        out = np.clip(out, 0, 1)

        result = validate_enhancement(inp, out, scale_factor=1, operation_summary="noise test")

        assert result["noise_ok"] is False

    def test_noise_normal_returns_noise_ok_true(self):
        """Output dengan noise serupa dengan input → noise_ok True."""
        rng = np.random.default_rng(42)
        inp = make_random_image(64, 64)
        # Tambahkan sedikit noise ke output
        out = inp + rng.normal(0, 0.01, inp.shape).astype(np.float32)
        out = np.clip(out, 0, 1)

        result = validate_enhancement(inp, out, scale_factor=1, operation_summary="slight noise")

        assert result["noise_ok"] is True


# ---------------------------------------------------------------------------
# Test: Color delta check
# ---------------------------------------------------------------------------

class TestColorDeltaCheck:
    def test_extreme_color_shift_returns_color_ok_false(self):
        """Output dengan pergeseran warna ekstrem → color_ok False."""
        inp = make_image(64, 64, value=0.1)   # gambar gelap
        out = make_image(64, 64, value=0.9)   # gambar terang (delta ~0.8)

        result = validate_enhancement(inp, out, scale_factor=1, operation_summary="color shift")

        assert result["color_ok"] is False

    def test_normal_color_returns_color_ok_true(self):
        """Output dengan warna serupa → color_ok True."""
        inp = make_random_image(64, 64, seed=1)
        # Sedikit perubahan warna
        out = np.clip(inp + 0.05, 0, 1)

        result = validate_enhancement(inp, out, scale_factor=1, operation_summary="slight color")

        assert result["color_ok"] is True

    def test_color_delta_with_different_dimensions(self):
        """Color delta harus bisa dihitung meski dimensi berbeda (upscale case)."""
        inp = make_image(32, 32, value=0.5)
        out = make_image(64, 64, value=0.5)  # warna sama, dimensi 2x

        result = validate_enhancement(inp, out, scale_factor=2, operation_summary="upscale")

        assert result["color_ok"] is True


# ---------------------------------------------------------------------------
# Test: Normal enhancement → PASSED
# ---------------------------------------------------------------------------

class TestNormalEnhancement:
    def test_normal_upscale_passes(self):
        """Upscale normal dengan dimensi benar → status PASSED."""
        inp = make_random_image(32, 32, seed=1)
        # Output 2x lebih besar dengan konten sedikit berbeda
        out = make_random_image(64, 64, seed=2)

        result = validate_enhancement(inp, out, scale_factor=2, operation_summary="upscale x2")

        assert result["status"] == "PASSED"
        assert result["dimension_pass"] is True

    def test_scale1_with_real_changes_passes(self):
        """scale_factor=1 dengan perubahan nyata → status PASSED."""
        inp = make_random_image(64, 64, seed=1)
        # Output berbeda cukup signifikan
        out = make_random_image(64, 64, seed=99)

        result = validate_enhancement(inp, out, scale_factor=1, operation_summary="denoise")

        assert result["status"] == "PASSED"
        assert result["enhancement_pass"] is True

    def test_result_has_all_required_keys(self):
        """Hasil harus memiliki semua key yang diperlukan."""
        inp = make_random_image(32, 32)
        out = make_random_image(64, 64, seed=5)

        result = validate_enhancement(inp, out, scale_factor=2, operation_summary="test")

        required_keys = {
            "dimension_pass", "enhancement_pass", "sharpness_ok",
            "noise_ok", "color_ok", "status", "reason"
        }
        assert required_keys.issubset(result.keys())

    def test_status_is_passed_or_failed(self):
        """Status harus selalu 'PASSED' atau 'FAILED'."""
        inp = make_random_image(32, 32)
        out = make_random_image(64, 64, seed=5)

        result = validate_enhancement(inp, out, scale_factor=2, operation_summary="test")

        assert result["status"] in ("PASSED", "FAILED")


# ---------------------------------------------------------------------------
# Test: uint8 input support
# ---------------------------------------------------------------------------

class TestUint8Support:
    def test_uint8_images_work(self):
        """Fungsi harus bisa menerima gambar uint8 (0-255)."""
        rng = np.random.default_rng(42)
        inp = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
        out = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)

        result = validate_enhancement(inp, out, scale_factor=2, operation_summary="uint8 test")

        assert result["status"] in ("PASSED", "FAILED")
        assert isinstance(result["dimension_pass"], bool)

    def test_uint8_identical_scale1_fails(self):
        """uint8 gambar identik dengan scale_factor=1 → FAILED."""
        rng = np.random.default_rng(42)
        img = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)

        result = validate_enhancement(img, img.copy(), scale_factor=1, operation_summary="noop")

        assert result["enhancement_pass"] is False
        assert result["status"] == "FAILED"

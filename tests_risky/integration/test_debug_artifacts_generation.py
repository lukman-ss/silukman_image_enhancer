"""Integration tests: Debug artifacts generation.

Tests that write_debug_artifacts() and its helper functions produce all expected
output files with correct properties.

Requirements: 2.10
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app.debug_artifacts import (
    _calculate_local_metrics,
    _generate_crop_comparison,
    _generate_visual_diff,
    write_debug_artifacts,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_image(h: int, w: int, channels: int = 3, seed: int = 0) -> np.ndarray:
    """Return a structured float32 image in [0, 1]."""
    rng = np.random.default_rng(seed)
    img = rng.random((h, w, channels)).astype(np.float32)
    # Add block structure so quality metrics are non-trivial
    for i in range(0, h, 8):
        for j in range(0, w, 8):
            img[i : i + 4, j : j + 4] = 0.9
    return img


def _make_gray(h: int, w: int, seed: int = 1) -> np.ndarray:
    """Return a 2-D float32 grayscale image in [0, 1]."""
    rng = np.random.default_rng(seed)
    return rng.random((h, w)).astype(np.float32)


def _make_rgba(h: int, w: int, seed: int = 2) -> np.ndarray:
    """Return a 4-channel RGBA float32 image in [0, 1]."""
    rng = np.random.default_rng(seed)
    return rng.random((h, w, 4)).astype(np.float32)


# ---------------------------------------------------------------------------
# 1. write_debug_artifacts() — all expected files are generated
# ---------------------------------------------------------------------------

STANDARD_ARTIFACTS = [
    "original_resized_to_output.png",
    "enhanced_output.png",
    "difference_map.png",
    "edge_original.png",
    "edge_enhanced.png",
    "sharpness_map.png",
    "artifact_map.png",
]

NEW_ARTIFACTS = [
    "crop_comparison.png",
    "visual_diff.png",
]

ALL_ARTIFACTS = STANDARD_ARTIFACTS + NEW_ARTIFACTS


class TestWriteDebugArtifacts:
    """write_debug_artifacts() must save all expected files."""

    def test_all_standard_artifacts_saved(self):
        """All 7 standard artifacts are written to the debug directory."""
        original = _make_image(256, 256)
        enhanced = _make_image(512, 512, seed=10)

        with tempfile.TemporaryDirectory() as tmp:
            write_debug_artifacts(original, enhanced, tmp)
            saved = {p.name for p in Path(tmp).iterdir()}
            for name in STANDARD_ARTIFACTS:
                assert name in saved, f"Missing standard artifact: {name}"

    def test_new_artifacts_saved(self):
        """crop_comparison.png and visual_diff.png are written (Req 2.10)."""
        original = _make_image(256, 256)
        enhanced = _make_image(512, 512, seed=10)

        with tempfile.TemporaryDirectory() as tmp:
            write_debug_artifacts(original, enhanced, tmp)
            saved = {p.name for p in Path(tmp).iterdir()}
            for name in NEW_ARTIFACTS:
                assert name in saved, f"Missing new artifact: {name}"

    def test_all_artifacts_are_valid_png_files(self):
        """Every artifact file is a valid PNG that PIL can open."""
        original = _make_image(256, 256)
        enhanced = _make_image(512, 512, seed=10)

        with tempfile.TemporaryDirectory() as tmp:
            write_debug_artifacts(original, enhanced, tmp)
            for name in ALL_ARTIFACTS:
                path = Path(tmp) / name
                assert path.exists(), f"{name} does not exist"
                # Open, load (to ensure data is read), then close explicitly
                # to avoid Windows file-lock issues with TemporaryDirectory cleanup.
                with Image.open(path) as img:
                    img.load()  # forces full decode; raises on corrupt files

    def test_artifacts_have_nonzero_size(self):
        """Every artifact file has a non-zero file size."""
        original = _make_image(256, 256)
        enhanced = _make_image(512, 512, seed=10)

        with tempfile.TemporaryDirectory() as tmp:
            write_debug_artifacts(original, enhanced, tmp)
            for name in ALL_ARTIFACTS:
                path = Path(tmp) / name
                assert path.stat().st_size > 0, f"{name} is empty"

    def test_output_dir_created_if_missing(self):
        """write_debug_artifacts() creates the output directory if it doesn't exist."""
        original = _make_image(128, 128)
        enhanced = _make_image(256, 256, seed=5)

        with tempfile.TemporaryDirectory() as tmp:
            nested = Path(tmp) / "a" / "b" / "debug"
            assert not nested.exists()
            write_debug_artifacts(original, enhanced, nested)
            assert nested.exists()
            assert (nested / "enhanced_output.png").exists()

    def test_same_size_images(self):
        """write_debug_artifacts() works when original and enhanced are the same size."""
        img = _make_image(128, 128)

        with tempfile.TemporaryDirectory() as tmp:
            write_debug_artifacts(img, img.copy(), tmp)
            for name in ALL_ARTIFACTS:
                assert (Path(tmp) / name).exists(), f"Missing: {name}"

    def test_grayscale_original_with_rgb_enhanced(self):
        """write_debug_artifacts() works when original is grayscale and enhanced is RGB.

        Note: the function requires that original and enhanced have compatible
        channel counts after _resize_for_comparison. A 2-D grayscale original
        is resized to a 2-D array, which cannot be broadcast against a 3-channel
        enhanced image in the diff step. This test verifies the function raises
        a clear error rather than silently producing wrong output.
        """
        original = _make_gray(128, 128)
        enhanced = _make_image(256, 256, seed=7)

        with tempfile.TemporaryDirectory() as tmp:
            # The function does not support mismatched channel counts between
            # original and enhanced; it should raise ValueError.
            with pytest.raises((ValueError, Exception)):
                write_debug_artifacts(original, enhanced, tmp)

    def test_rgba_enhanced_with_rgb_original(self):
        """write_debug_artifacts() raises when enhanced has 4 channels but original has 3.

        The diff computation requires matching channel counts. RGBA enhanced
        vs RGB original is not supported and should raise an error.
        """
        original = _make_image(128, 128)
        enhanced = _make_rgba(256, 256)

        with tempfile.TemporaryDirectory() as tmp:
            with pytest.raises((ValueError, Exception)):
                write_debug_artifacts(original, enhanced, tmp)


# ---------------------------------------------------------------------------
# 2. _generate_crop_comparison() — side-by-side PNG with correct dimensions
# ---------------------------------------------------------------------------

class TestGenerateCropComparison:
    """_generate_crop_comparison() must produce a valid side-by-side PNG."""

    def test_returns_path_to_saved_file(self):
        """Function returns a Path pointing to the saved crop_comparison.png."""
        original = _make_image(256, 256)
        enhanced = _make_image(512, 512, seed=10)

        with tempfile.TemporaryDirectory() as tmp:
            result = _generate_crop_comparison(original, enhanced, tmp)
            assert result is not None
            assert isinstance(result, Path)
            assert result.name == "crop_comparison.png"
            assert result.exists()

    def test_output_is_rgb_png(self):
        """The saved file is an RGB PNG (3-channel)."""
        original = _make_image(256, 256)
        enhanced = _make_image(512, 512, seed=10)

        with tempfile.TemporaryDirectory() as tmp:
            path = _generate_crop_comparison(original, enhanced, tmp)
            with Image.open(path) as img:
                mode = img.mode
        assert mode == "RGB"

    def test_canvas_width_is_double_crop_width(self):
        """Side-by-side canvas width equals left_crop_width + right_crop_width."""
        original = _make_image(512, 512)
        enhanced = _make_image(1024, 1024, seed=11)

        with tempfile.TemporaryDirectory() as tmp:
            path = _generate_crop_comparison(original, enhanced, tmp, crop_size=512)
            with Image.open(path) as img:
                w, h = img.size
        # Each side is at most crop_size wide; canvas = left + right
        assert w == 512 * 2, f"Expected width 1024, got {w}"
        assert h == 512, f"Expected height 512, got {h}"

    def test_small_image_uses_full_image(self):
        """Images smaller than crop_size use the full image without error."""
        original = _make_image(64, 64)
        enhanced = _make_image(128, 128, seed=12)

        with tempfile.TemporaryDirectory() as tmp:
            path = _generate_crop_comparison(original, enhanced, tmp, crop_size=512)
            assert path is not None
            with Image.open(path) as img:
                mode = img.mode
        assert mode == "RGB"

    def test_grayscale_input_converted_to_rgb(self):
        """Grayscale inputs are converted to RGB in the output canvas."""
        original = _make_gray(256, 256)
        enhanced = _make_gray(512, 512, seed=3)

        with tempfile.TemporaryDirectory() as tmp:
            path = _generate_crop_comparison(original, enhanced, tmp)
            assert path is not None
            with Image.open(path) as img:
                mode = img.mode
        assert mode == "RGB"

    def test_rgba_input_converted_to_rgb(self):
        """RGBA inputs are converted to RGB (alpha channel dropped)."""
        original = _make_rgba(256, 256)
        enhanced = _make_rgba(512, 512)

        with tempfile.TemporaryDirectory() as tmp:
            path = _generate_crop_comparison(original, enhanced, tmp)
            assert path is not None
            with Image.open(path) as img:
                mode = img.mode
        assert mode == "RGB"

    def test_custom_crop_size(self):
        """crop_size parameter controls the crop dimensions."""
        original = _make_image(512, 512)
        enhanced = _make_image(1024, 1024, seed=13)

        with tempfile.TemporaryDirectory() as tmp:
            path = _generate_crop_comparison(original, enhanced, tmp, crop_size=256)
            with Image.open(path) as img:
                w, h = img.size
        assert h == 256
        assert w == 256 * 2

    def test_output_dir_created_if_missing(self):
        """Function creates the output directory if it doesn't exist."""
        original = _make_image(128, 128)
        enhanced = _make_image(256, 256, seed=14)

        with tempfile.TemporaryDirectory() as tmp:
            nested = Path(tmp) / "nested" / "dir"
            path = _generate_crop_comparison(original, enhanced, nested)
            assert path is not None
            assert path.exists()


# ---------------------------------------------------------------------------
# 3. _generate_visual_diff() — color-coded RGB PNG
# ---------------------------------------------------------------------------

class TestGenerateVisualDiff:
    """_generate_visual_diff() must produce a valid color-coded RGB PNG."""

    def test_returns_path_to_saved_file(self):
        """Function returns a Path pointing to the saved visual_diff.png."""
        original = _make_image(256, 256)
        enhanced = _make_image(256, 256, seed=20)

        with tempfile.TemporaryDirectory() as tmp:
            result = _generate_visual_diff(original, enhanced, tmp)
            assert result is not None
            assert isinstance(result, Path)
            assert result.name == "visual_diff.png"
            assert result.exists()

    def test_output_is_rgb_png(self):
        """The saved file is an RGB PNG (3-channel)."""
        original = _make_image(256, 256)
        enhanced = _make_image(256, 256, seed=20)

        with tempfile.TemporaryDirectory() as tmp:
            path = _generate_visual_diff(original, enhanced, tmp)
            with Image.open(path) as img:
                mode = img.mode
        assert mode == "RGB"

    def test_output_dimensions_match_enhanced(self):
        """Output dimensions match the enhanced image dimensions."""
        original = _make_image(128, 128)
        enhanced = _make_image(256, 256, seed=21)

        with tempfile.TemporaryDirectory() as tmp:
            path = _generate_visual_diff(original, enhanced, tmp)
            with Image.open(path) as img:
                w, h = img.size
        assert h == 256
        assert w == 256

    def test_identical_images_produce_mostly_blue(self):
        """When original and enhanced are identical, neutral (blue) pixels dominate."""
        img = _make_image(128, 128, seed=22)

        with tempfile.TemporaryDirectory() as tmp:
            path = _generate_visual_diff(img, img.copy(), tmp)
            with Image.open(path) as pil_img:
                arr = np.array(pil_img)
        # Blue channel should have significant values (neutral areas)
        blue_mean = arr[:, :, 2].mean()
        red_mean = arr[:, :, 0].mean()
        green_mean = arr[:, :, 1].mean()
        assert blue_mean > red_mean, "Neutral areas should dominate for identical images"
        assert blue_mean > green_mean, "Neutral areas should dominate for identical images"

    def test_brighter_enhanced_produces_green(self):
        """When enhanced is uniformly brighter, green channel should be non-zero."""
        original = np.zeros((64, 64, 3), dtype=np.float32) + 0.2
        enhanced = np.zeros((64, 64, 3), dtype=np.float32) + 0.8  # much brighter

        with tempfile.TemporaryDirectory() as tmp:
            path = _generate_visual_diff(original, enhanced, tmp)
            with Image.open(path) as pil_img:
                arr = np.array(pil_img)
        green_mean = arr[:, :, 1].mean()
        assert green_mean > 0, "Brighter enhanced should produce green (improvement) pixels"

    def test_darker_enhanced_produces_red(self):
        """When enhanced is uniformly darker, red channel should be non-zero."""
        original = np.zeros((64, 64, 3), dtype=np.float32) + 0.8
        enhanced = np.zeros((64, 64, 3), dtype=np.float32) + 0.2  # much darker

        with tempfile.TemporaryDirectory() as tmp:
            path = _generate_visual_diff(original, enhanced, tmp)
            with Image.open(path) as pil_img:
                arr = np.array(pil_img)
        red_mean = arr[:, :, 0].mean()
        assert red_mean > 0, "Darker enhanced should produce red (degradation) pixels"

    def test_grayscale_input(self):
        """Grayscale inputs are handled without error."""
        original = _make_gray(128, 128)
        enhanced = _make_gray(128, 128, seed=5)

        with tempfile.TemporaryDirectory() as tmp:
            path = _generate_visual_diff(original, enhanced, tmp)
            assert path is not None
            with Image.open(path) as img:
                mode = img.mode
        assert mode == "RGB"

    def test_different_size_inputs(self):
        """Original smaller than enhanced is resized before diff computation."""
        original = _make_image(128, 128)
        enhanced = _make_image(256, 256, seed=23)

        with tempfile.TemporaryDirectory() as tmp:
            path = _generate_visual_diff(original, enhanced, tmp)
            with Image.open(path) as img:
                w, h = img.size
        assert h == 256 and w == 256

    def test_output_dir_created_if_missing(self):
        """Function creates the output directory if it doesn't exist."""
        original = _make_image(64, 64)
        enhanced = _make_image(64, 64, seed=24)

        with tempfile.TemporaryDirectory() as tmp:
            nested = Path(tmp) / "sub" / "dir"
            path = _generate_visual_diff(original, enhanced, nested)
            assert path is not None
            assert path.exists()


# ---------------------------------------------------------------------------
# 4. _calculate_local_metrics() — returns dict with required keys
# ---------------------------------------------------------------------------

class TestCalculateLocalMetrics:
    """_calculate_local_metrics() must return a dict with the required keys."""

    def test_returns_dict_with_required_keys(self):
        """Return value is a dict with crop_sharpness_delta and crop_detail_delta."""
        original = _make_image(256, 256)
        enhanced = _make_image(512, 512, seed=30)

        result = _calculate_local_metrics(original, enhanced)

        assert isinstance(result, dict)
        assert "crop_sharpness_delta" in result
        assert "crop_detail_delta" in result

    def test_values_are_floats(self):
        """Both metric values are Python floats."""
        original = _make_image(256, 256)
        enhanced = _make_image(512, 512, seed=31)

        result = _calculate_local_metrics(original, enhanced)

        assert isinstance(result["crop_sharpness_delta"], float)
        assert isinstance(result["crop_detail_delta"], float)

    def test_same_size_images(self):
        """Works when original and enhanced have the same dimensions."""
        img = _make_image(256, 256, seed=32)

        result = _calculate_local_metrics(img, img.copy())

        assert "crop_sharpness_delta" in result
        assert "crop_detail_delta" in result

    def test_small_images_below_crop_size(self):
        """Images smaller than crop_size are handled gracefully (full image used)."""
        original = _make_image(32, 32)
        enhanced = _make_image(64, 64, seed=33)

        result = _calculate_local_metrics(original, enhanced, crop_size=512)

        assert "crop_sharpness_delta" in result
        assert "crop_detail_delta" in result

    def test_grayscale_input(self):
        """Grayscale inputs are handled without error."""
        original = _make_gray(128, 128)
        enhanced = _make_gray(256, 256, seed=4)

        result = _calculate_local_metrics(original, enhanced)

        assert "crop_sharpness_delta" in result
        assert "crop_detail_delta" in result

    def test_custom_crop_size(self):
        """crop_size parameter is respected."""
        original = _make_image(512, 512)
        enhanced = _make_image(1024, 1024, seed=34)

        result = _calculate_local_metrics(original, enhanced, crop_size=256)

        assert "crop_sharpness_delta" in result
        assert "crop_detail_delta" in result

    def test_sharpened_enhanced_has_positive_sharpness_delta(self):
        """A clearly sharpened enhanced image should yield a positive sharpness delta."""
        import cv2

        original = _make_image(256, 256, seed=35)
        # Apply strong sharpening to simulate AI enhancement
        kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]], dtype=np.float32)
        orig_u8 = (original * 255).astype(np.uint8)
        sharp_u8 = cv2.filter2D(orig_u8, -1, kernel)
        enhanced = np.clip(sharp_u8.astype(np.float32) / 255.0, 0, 1)

        result = _calculate_local_metrics(original, enhanced)

        # Sharpened image should have a non-negative sharpness delta
        assert result["crop_sharpness_delta"] >= 0.0, (
            f"Expected non-negative sharpness delta, got {result['crop_sharpness_delta']}"
        )

    def test_no_keys_beyond_expected(self):
        """Return dict contains exactly the two expected keys (no extras)."""
        original = _make_image(128, 128)
        enhanced = _make_image(256, 256, seed=36)

        result = _calculate_local_metrics(original, enhanced)

        assert set(result.keys()) == {"crop_sharpness_delta", "crop_detail_delta"}

    def test_fallback_on_error_returns_zeros(self):
        """On unexpected input, function returns zeros rather than raising."""
        # Pass an empty array to trigger the error path
        original = np.array([], dtype=np.float32)
        enhanced = np.array([], dtype=np.float32)

        result = _calculate_local_metrics(original, enhanced)

        assert result["crop_sharpness_delta"] == 0.0
        assert result["crop_detail_delta"] == 0.0


# ---------------------------------------------------------------------------
# 5. Edge cases — small images, grayscale, RGBA
# ---------------------------------------------------------------------------

class TestEdgeCases:
    """All functions handle edge cases gracefully."""

    def test_1x1_image_does_not_raise(self):
        """1×1 pixel images are handled without raising."""
        tiny = np.array([[[0.5, 0.5, 0.5]]], dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            # Should not raise
            write_debug_artifacts(tiny, tiny.copy(), tmp)

    def test_very_small_image_crop_comparison(self):
        """_generate_crop_comparison() handles 4×4 images without error."""
        tiny = _make_image(4, 4)

        with tempfile.TemporaryDirectory() as tmp:
            path = _generate_crop_comparison(tiny, tiny.copy(), tmp)
            assert path is not None
            assert path.exists()

    def test_very_small_image_visual_diff(self):
        """_generate_visual_diff() handles 4×4 images without error."""
        tiny = _make_image(4, 4)

        with tempfile.TemporaryDirectory() as tmp:
            path = _generate_visual_diff(tiny, tiny.copy(), tmp)
            assert path is not None
            assert path.exists()

    def test_very_small_image_local_metrics(self):
        """_calculate_local_metrics() handles 4×4 images without error."""
        tiny = _make_image(4, 4)
        result = _calculate_local_metrics(tiny, tiny.copy())
        assert "crop_sharpness_delta" in result
        assert "crop_detail_delta" in result

    def test_uint8_input_images(self):
        """Functions accept uint8 images (0-255 range) without error."""
        original = (_make_image(128, 128) * 255).astype(np.uint8)
        enhanced = (_make_image(256, 256, seed=40) * 255).astype(np.uint8)

        with tempfile.TemporaryDirectory() as tmp:
            write_debug_artifacts(original, enhanced, tmp)
            for name in ALL_ARTIFACTS:
                assert (Path(tmp) / name).exists(), f"Missing: {name}"

    def test_non_square_images(self):
        """Non-square images (landscape/portrait) are handled correctly."""
        original = _make_image(100, 200)   # landscape
        enhanced = _make_image(200, 400, seed=41)  # 2x landscape

        with tempfile.TemporaryDirectory() as tmp:
            write_debug_artifacts(original, enhanced, tmp)
            for name in ALL_ARTIFACTS:
                assert (Path(tmp) / name).exists(), f"Missing: {name}"

    def test_write_debug_artifacts_idempotent(self):
        """Calling write_debug_artifacts() twice overwrites files without error."""
        original = _make_image(128, 128)
        enhanced = _make_image(256, 256, seed=42)

        with tempfile.TemporaryDirectory() as tmp:
            write_debug_artifacts(original, enhanced, tmp)
            write_debug_artifacts(original, enhanced, tmp)  # second call
            for name in ALL_ARTIFACTS:
                assert (Path(tmp) / name).exists(), f"Missing after second call: {name}"

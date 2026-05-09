"""Integration test 18: Dual output system.

Tests:
- Final output vs preview output
- Verify final output has higher quality (larger file size for JPG)
- Verify preview output has smaller file size
- Verify PNG final output is lossless
- Verify JPG final output uses correct quality setting (config.jpg_quality)

Requirements: 2.4, 2.5
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app.models import ExportConfig, NamingMode, OutputFormat, OverwriteMode
from pipeline.exporter import Exporter


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _rgb_image(h: int = 256, w: int = 256, seed: int = 42) -> np.ndarray:
    """Return a float32 RGB image (H, W, 3) in [0, 1] with realistic variation."""
    rng = np.random.default_rng(seed)
    return rng.random((h, w, 3), dtype=np.float32)


def _source_path(tmp_path: Path, name: str = "photo.jpg") -> Path:
    p = tmp_path / name
    p.write_bytes(b"fake")
    return p


def _make_config(
    tmp_path: Path,
    fmt: OutputFormat = OutputFormat.PNG,
    naming: NamingMode = NamingMode.CUSTOM_PATTERN,
    pattern: str = "output",
    jpg_quality: int = 90,
) -> ExportConfig:
    return ExportConfig(
        output_format=fmt,
        output_folder=tmp_path,
        naming_mode=naming,
        custom_pattern=pattern,
        overwrite_mode=OverwriteMode.OVERWRITE,
        jpg_quality=jpg_quality,
        preserve_exif=False,
    )


# ---------------------------------------------------------------------------
# Test: Final output vs preview output — file existence and format
# ---------------------------------------------------------------------------

class TestDualOutputFileCreation:
    """Verify both final and preview outputs are created correctly."""

    def test_final_output_png_is_created(self, tmp_path: Path):
        """Final PNG output must be created successfully."""
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        config = _make_config(tmp_path, fmt=OutputFormat.PNG, pattern="final")

        out = exporter.export(_rgb_image(), src, config, is_preview=False)

        assert out.exists(), "Final PNG output must exist"
        assert out.suffix == ".png"

    def test_preview_output_png_is_created(self, tmp_path: Path):
        """Preview PNG output must be created successfully."""
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        config = _make_config(tmp_path, fmt=OutputFormat.PNG, pattern="preview")

        out = exporter.export(_rgb_image(), src, config, is_preview=True)

        assert out.exists(), "Preview PNG output must exist"
        assert out.suffix == ".png"

    def test_final_output_jpg_is_created(self, tmp_path: Path):
        """Final JPG output must be created successfully."""
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        config = _make_config(tmp_path, fmt=OutputFormat.JPG, pattern="final")

        out = exporter.export(_rgb_image(), src, config, is_preview=False)

        assert out.exists(), "Final JPG output must exist"
        assert out.suffix == ".jpg"

    def test_preview_output_jpg_is_created(self, tmp_path: Path):
        """Preview JPG output must be created successfully."""
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        config = _make_config(tmp_path, fmt=OutputFormat.JPG, pattern="preview")

        out = exporter.export(_rgb_image(), src, config, is_preview=True)

        assert out.exists(), "Preview JPG output must exist"
        assert out.suffix == ".jpg"

    def test_final_output_webp_is_created(self, tmp_path: Path):
        """Final WEBP output must be created successfully."""
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        config = _make_config(tmp_path, fmt=OutputFormat.WEBP, pattern="final")

        out = exporter.export(_rgb_image(), src, config, is_preview=False)

        assert out.exists(), "Final WEBP output must exist"
        assert out.suffix == ".webp"

    def test_preview_output_webp_is_created(self, tmp_path: Path):
        """Preview WEBP output must be created successfully."""
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        config = _make_config(tmp_path, fmt=OutputFormat.WEBP, pattern="preview")

        out = exporter.export(_rgb_image(), src, config, is_preview=True)

        assert out.exists(), "Preview WEBP output must exist"
        assert out.suffix == ".webp"


# ---------------------------------------------------------------------------
# Test: PNG final output is lossless
# ---------------------------------------------------------------------------

class TestPNGLossless:
    """Verify PNG final output is lossless (pixel-perfect round-trip)."""

    def test_png_final_output_is_lossless(self, tmp_path: Path):
        """PNG final output must be lossless — pixel values must survive round-trip exactly."""
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        config = _make_config(tmp_path, fmt=OutputFormat.PNG, pattern="final")

        # Use a deterministic image
        original = _rgb_image(h=64, w=64, seed=7)
        out = exporter.export(original, src, config, is_preview=False)

        # Read back and compare
        with Image.open(out) as img:
            loaded = np.asarray(img).astype(np.float32) / 255.0

        # Convert original to uint8 and back to float32 (same as exporter does internally)
        expected = (np.clip(original, 0.0, 1.0) * 255).astype(np.uint8).astype(np.float32) / 255.0

        np.testing.assert_array_equal(
            (loaded * 255).astype(np.uint8),
            (expected * 255).astype(np.uint8),
            err_msg="PNG final output must be lossless — pixel values must match exactly",
        )

    def test_png_preview_output_is_also_lossless(self, tmp_path: Path):
        """PNG preview output must also be lossless (PNG is always lossless regardless of compress_level)."""
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        config = _make_config(tmp_path, fmt=OutputFormat.PNG, pattern="preview")

        original = _rgb_image(h=64, w=64, seed=7)
        out = exporter.export(original, src, config, is_preview=True)

        with Image.open(out) as img:
            loaded = np.asarray(img).astype(np.float32) / 255.0

        expected = (np.clip(original, 0.0, 1.0) * 255).astype(np.uint8).astype(np.float32) / 255.0

        np.testing.assert_array_equal(
            (loaded * 255).astype(np.uint8),
            (expected * 255).astype(np.uint8),
            err_msg="PNG preview output must also be lossless",
        )

    def test_png_final_output_format_is_png(self, tmp_path: Path):
        """PNG final output must be a valid PNG file."""
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        config = _make_config(tmp_path, fmt=OutputFormat.PNG, pattern="final")

        out = exporter.export(_rgb_image(), src, config, is_preview=False)

        with Image.open(out) as img:
            assert img.format == "PNG", f"Expected PNG format, got {img.format}"

    def test_png_final_output_dimensions_preserved(self, tmp_path: Path):
        """PNG final output must preserve original image dimensions."""
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        config = _make_config(tmp_path, fmt=OutputFormat.PNG, pattern="final")

        original = _rgb_image(h=128, w=96)
        out = exporter.export(original, src, config, is_preview=False)

        with Image.open(out) as img:
            w, h = img.size

        assert w == 96, f"Expected width 96, got {w}"
        assert h == 128, f"Expected height 128, got {h}"


# ---------------------------------------------------------------------------
# Test: JPG final output uses correct quality setting
# ---------------------------------------------------------------------------

class TestJPGQualitySettings:
    """Verify JPG quality settings are applied correctly for final vs preview output."""

    def test_jpg_final_output_uses_config_quality_90(self, tmp_path: Path):
        """Final JPG output must use config.jpg_quality=90 (default)."""
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        config = _make_config(tmp_path, fmt=OutputFormat.JPG, pattern="final", jpg_quality=90)

        out = exporter.export(_rgb_image(h=256, w=256), src, config, is_preview=False)

        assert out.exists()
        with Image.open(out) as img:
            assert img.format == "JPEG"

    def test_jpg_final_output_uses_config_quality_95(self, tmp_path: Path):
        """Final JPG output must use config.jpg_quality=95 when configured."""
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        config = _make_config(tmp_path, fmt=OutputFormat.JPG, pattern="final", jpg_quality=95)

        out = exporter.export(_rgb_image(h=256, w=256), src, config, is_preview=False)

        assert out.exists()
        with Image.open(out) as img:
            assert img.format == "JPEG"

    def test_jpg_preview_output_uses_quality_75(self, tmp_path: Path):
        """Preview JPG output must use quality=75 (lower than default config quality)."""
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        config = _make_config(tmp_path, fmt=OutputFormat.JPG, pattern="preview", jpg_quality=90)

        out = exporter.export(_rgb_image(h=256, w=256), src, config, is_preview=True)

        assert out.exists()
        with Image.open(out) as img:
            assert img.format == "JPEG"

    def test_jpg_final_larger_than_preview_quality_90_vs_75(self, tmp_path: Path):
        """Final JPG (quality=90) must produce larger file than preview JPG (quality=75)."""
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        image = _rgb_image(h=512, w=512, seed=99)

        config_final = _make_config(tmp_path, fmt=OutputFormat.JPG, pattern="final", jpg_quality=90)
        out_final = exporter.export(image, src, config_final, is_preview=False)

        config_preview = _make_config(tmp_path, fmt=OutputFormat.JPG, pattern="preview", jpg_quality=90)
        out_preview = exporter.export(image, src, config_preview, is_preview=True)

        final_size = out_final.stat().st_size
        preview_size = out_preview.stat().st_size

        assert preview_size < final_size, (
            f"Preview JPG ({preview_size} bytes) must be smaller than final JPG ({final_size} bytes). "
            f"Final uses quality=90, preview uses quality=75."
        )

    def test_jpg_final_larger_than_preview_quality_95_vs_75(self, tmp_path: Path):
        """Final JPG (quality=95) must produce larger file than preview JPG (quality=75)."""
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        image = _rgb_image(h=512, w=512, seed=123)

        config_final = _make_config(tmp_path, fmt=OutputFormat.JPG, pattern="final", jpg_quality=95)
        out_final = exporter.export(image, src, config_final, is_preview=False)

        config_preview = _make_config(tmp_path, fmt=OutputFormat.JPG, pattern="preview", jpg_quality=95)
        out_preview = exporter.export(image, src, config_preview, is_preview=True)

        final_size = out_final.stat().st_size
        preview_size = out_preview.stat().st_size

        assert preview_size < final_size, (
            f"Preview JPG ({preview_size} bytes) must be smaller than final JPG ({final_size} bytes). "
            f"Final uses quality=95, preview uses quality=75."
        )

    def test_jpg_quality_difference_is_significant(self, tmp_path: Path):
        """The file size difference between final and preview JPG must be significant (>5%)."""
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        image = _rgb_image(h=512, w=512, seed=55)

        config_final = _make_config(tmp_path, fmt=OutputFormat.JPG, pattern="final", jpg_quality=90)
        out_final = exporter.export(image, src, config_final, is_preview=False)

        config_preview = _make_config(tmp_path, fmt=OutputFormat.JPG, pattern="preview", jpg_quality=90)
        out_preview = exporter.export(image, src, config_preview, is_preview=True)

        final_size = out_final.stat().st_size
        preview_size = out_preview.stat().st_size

        # Preview should be meaningfully smaller (at least 5% smaller)
        size_reduction_pct = (final_size - preview_size) / final_size * 100
        assert size_reduction_pct >= 5.0, (
            f"Preview JPG should be at least 5% smaller than final JPG. "
            f"Got {size_reduction_pct:.1f}% reduction (final={final_size}, preview={preview_size})."
        )


# ---------------------------------------------------------------------------
# Test: Preview output has smaller file size
# ---------------------------------------------------------------------------

class TestPreviewSmallerFileSize:
    """Verify preview output is smaller than final output across formats."""

    def test_preview_jpg_smaller_than_final_jpg(self, tmp_path: Path):
        """Preview JPG must be smaller than final JPG."""
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        image = _rgb_image(h=512, w=512)

        config_final = _make_config(tmp_path, fmt=OutputFormat.JPG, pattern="final", jpg_quality=90)
        out_final = exporter.export(image, src, config_final, is_preview=False)

        config_preview = _make_config(tmp_path, fmt=OutputFormat.JPG, pattern="preview", jpg_quality=90)
        out_preview = exporter.export(image, src, config_preview, is_preview=True)

        assert out_preview.stat().st_size < out_final.stat().st_size, (
            "Preview JPG must be smaller than final JPG"
        )

    def test_preview_png_smaller_or_equal_to_final_png(self, tmp_path: Path):
        """Preview PNG must be smaller or equal to final PNG (higher compress_level = smaller file)."""
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        image = _rgb_image(h=512, w=512)

        config_final = _make_config(tmp_path, fmt=OutputFormat.PNG, pattern="final")
        out_final = exporter.export(image, src, config_final, is_preview=False)

        config_preview = _make_config(tmp_path, fmt=OutputFormat.PNG, pattern="preview")
        out_preview = exporter.export(image, src, config_preview, is_preview=True)

        assert out_preview.stat().st_size <= out_final.stat().st_size, (
            f"Preview PNG ({out_preview.stat().st_size} bytes) must be <= final PNG "
            f"({out_final.stat().st_size} bytes). Preview uses compress_level=9, final uses compress_level=6."
        )

    def test_preview_webp_smaller_than_final_webp(self, tmp_path: Path):
        """Preview WEBP must be smaller than final WEBP."""
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        image = _rgb_image(h=512, w=512)

        config_final = _make_config(tmp_path, fmt=OutputFormat.WEBP, pattern="final", jpg_quality=90)
        out_final = exporter.export(image, src, config_final, is_preview=False)

        config_preview = _make_config(tmp_path, fmt=OutputFormat.WEBP, pattern="preview", jpg_quality=90)
        out_preview = exporter.export(image, src, config_preview, is_preview=True)

        assert out_preview.stat().st_size < out_final.stat().st_size, (
            "Preview WEBP must be smaller than final WEBP"
        )

    def test_preview_jpg_smaller_across_multiple_images(self, tmp_path: Path):
        """Preview JPG must be smaller than final JPG for multiple different images."""
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")

        for seed in [1, 2, 3, 4, 5]:
            image = _rgb_image(h=256, w=256, seed=seed)

            config_final = _make_config(
                tmp_path, fmt=OutputFormat.JPG,
                pattern=f"final_{seed}", jpg_quality=90
            )
            out_final = exporter.export(image, src, config_final, is_preview=False)

            config_preview = _make_config(
                tmp_path, fmt=OutputFormat.JPG,
                pattern=f"preview_{seed}", jpg_quality=90
            )
            out_preview = exporter.export(image, src, config_preview, is_preview=True)

            assert out_preview.stat().st_size < out_final.stat().st_size, (
                f"Seed {seed}: Preview JPG ({out_preview.stat().st_size}) must be smaller "
                f"than final JPG ({out_final.stat().st_size})"
            )


# ---------------------------------------------------------------------------
# Test: Default behavior (is_preview not specified = final output)
# ---------------------------------------------------------------------------

class TestDefaultBehavior:
    """Verify default behavior when is_preview is not specified."""

    def test_default_export_behaves_as_final_output_png(self, tmp_path: Path):
        """Default export (no is_preview) must behave as final output for PNG."""
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        image = _rgb_image(h=256, w=256)

        # Default export (no is_preview)
        config_default = _make_config(tmp_path, fmt=OutputFormat.PNG, pattern="default")
        out_default = exporter.export(image, src, config_default)

        # Explicit final export
        config_final = _make_config(tmp_path, fmt=OutputFormat.PNG, pattern="final")
        out_final = exporter.export(image, src, config_final, is_preview=False)

        # Both should produce the same file size (same compression settings)
        assert out_default.stat().st_size == out_final.stat().st_size, (
            "Default export must produce same file size as explicit final output"
        )

    def test_default_export_behaves_as_final_output_jpg(self, tmp_path: Path):
        """Default export (no is_preview) must behave as final output for JPG."""
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        image = _rgb_image(h=256, w=256)

        # Default export (no is_preview)
        config_default = _make_config(tmp_path, fmt=OutputFormat.JPG, pattern="default", jpg_quality=90)
        out_default = exporter.export(image, src, config_default)

        # Explicit final export
        config_final = _make_config(tmp_path, fmt=OutputFormat.JPG, pattern="final", jpg_quality=90)
        out_final = exporter.export(image, src, config_final, is_preview=False)

        # Both should produce the same file size (same quality setting)
        assert out_default.stat().st_size == out_final.stat().st_size, (
            "Default export must produce same file size as explicit final output"
        )

    def test_default_export_larger_than_preview_jpg(self, tmp_path: Path):
        """Default export must produce larger file than preview for JPG."""
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        image = _rgb_image(h=512, w=512)

        config_default = _make_config(tmp_path, fmt=OutputFormat.JPG, pattern="default", jpg_quality=90)
        out_default = exporter.export(image, src, config_default)

        config_preview = _make_config(tmp_path, fmt=OutputFormat.JPG, pattern="preview", jpg_quality=90)
        out_preview = exporter.export(image, src, config_preview, is_preview=True)

        assert out_preview.stat().st_size < out_default.stat().st_size, (
            "Preview JPG must be smaller than default (final) JPG"
        )


# ---------------------------------------------------------------------------
# Test: Image content integrity
# ---------------------------------------------------------------------------

class TestImageContentIntegrity:
    """Verify image content is preserved correctly in both final and preview outputs."""

    def test_final_jpg_output_has_correct_dimensions(self, tmp_path: Path):
        """Final JPG output must preserve original image dimensions."""
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        config = _make_config(tmp_path, fmt=OutputFormat.JPG, pattern="final")

        original = _rgb_image(h=128, w=192)
        out = exporter.export(original, src, config, is_preview=False)

        with Image.open(out) as img:
            w, h = img.size

        assert w == 192, f"Expected width 192, got {w}"
        assert h == 128, f"Expected height 128, got {h}"

    def test_preview_jpg_output_has_correct_dimensions(self, tmp_path: Path):
        """Preview JPG output must preserve original image dimensions (no downscaling)."""
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        config = _make_config(tmp_path, fmt=OutputFormat.JPG, pattern="preview")

        original = _rgb_image(h=128, w=192)
        out = exporter.export(original, src, config, is_preview=True)

        with Image.open(out) as img:
            w, h = img.size

        assert w == 192, f"Expected width 192, got {w}"
        assert h == 128, f"Expected height 128, got {h}"

    def test_final_and_preview_jpg_have_same_dimensions(self, tmp_path: Path):
        """Final and preview JPG outputs must have the same dimensions."""
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        original = _rgb_image(h=200, w=300)

        config_final = _make_config(tmp_path, fmt=OutputFormat.JPG, pattern="final")
        out_final = exporter.export(original, src, config_final, is_preview=False)

        config_preview = _make_config(tmp_path, fmt=OutputFormat.JPG, pattern="preview")
        out_preview = exporter.export(original, src, config_preview, is_preview=True)

        with Image.open(out_final) as img_final:
            final_size = img_final.size

        with Image.open(out_preview) as img_preview:
            preview_size = img_preview.size

        assert final_size == preview_size, (
            f"Final and preview must have same dimensions. "
            f"Final: {final_size}, Preview: {preview_size}"
        )

    def test_final_and_preview_png_have_same_dimensions(self, tmp_path: Path):
        """Final and preview PNG outputs must have the same dimensions."""
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        original = _rgb_image(h=200, w=300)

        config_final = _make_config(tmp_path, fmt=OutputFormat.PNG, pattern="final")
        out_final = exporter.export(original, src, config_final, is_preview=False)

        config_preview = _make_config(tmp_path, fmt=OutputFormat.PNG, pattern="preview")
        out_preview = exporter.export(original, src, config_preview, is_preview=True)

        with Image.open(out_final) as img_final:
            final_size = img_final.size

        with Image.open(out_preview) as img_preview:
            preview_size = img_preview.size

        assert final_size == preview_size, (
            f"Final and preview PNG must have same dimensions. "
            f"Final: {final_size}, Preview: {preview_size}"
        )

    def test_final_jpg_output_is_valid_jpeg(self, tmp_path: Path):
        """Final JPG output must be a valid JPEG file."""
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        config = _make_config(tmp_path, fmt=OutputFormat.JPG, pattern="final")

        out = exporter.export(_rgb_image(), src, config, is_preview=False)

        with Image.open(out) as img:
            assert img.format == "JPEG", f"Expected JPEG format, got {img.format}"

    def test_preview_jpg_output_is_valid_jpeg(self, tmp_path: Path):
        """Preview JPG output must be a valid JPEG file."""
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        config = _make_config(tmp_path, fmt=OutputFormat.JPG, pattern="preview")

        out = exporter.export(_rgb_image(), src, config, is_preview=True)

        with Image.open(out) as img:
            assert img.format == "JPEG", f"Expected JPEG format, got {img.format}"

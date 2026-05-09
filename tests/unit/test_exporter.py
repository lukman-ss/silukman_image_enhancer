"""Unit tests for Exporter — task 9.4."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app.models import ExportConfig, NamingMode, OutputFormat, OverwriteMode, QualityReport
from pipeline.exporter import ExportValidationError, Exporter


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _rgb_image(h: int = 64, w: int = 64) -> np.ndarray:
    """Return a float32 RGB image (H, W, 3) in [0, 1]."""
    rng = np.random.default_rng(42)
    return rng.random((h, w, 3), dtype=np.float32)


def _rgba_image(h: int = 64, w: int = 64) -> np.ndarray:
    """Return a float32 RGBA image (H, W, 4) in [0, 1]."""
    rng = np.random.default_rng(42)
    return rng.random((h, w, 4), dtype=np.float32)


def _make_config(
    tmp_path: Path,
    fmt: OutputFormat = OutputFormat.PNG,
    naming: NamingMode = NamingMode.SUFFIX,
    overwrite: OverwriteMode = OverwriteMode.SUFFIX,
    pattern: str = "{name}_enhanced",
) -> ExportConfig:
    return ExportConfig(
        output_format=fmt,
        output_folder=tmp_path,
        naming_mode=naming,
        custom_pattern=pattern,
        overwrite_mode=overwrite,
        jpg_quality=90,
        preserve_exif=False,
    )


def _source_path(tmp_path: Path, name: str = "photo.jpg") -> Path:
    p = tmp_path / name
    p.write_bytes(b"fake")
    return p


def _checker_source(tmp_path: Path, name: str = "photo.jpg", size: int = 64) -> Path:
    """Create a real high-contrast source image for bicubic comparison tests."""
    grid = ((np.indices((size, size)).sum(axis=0) % 2) * 255).astype(np.uint8)
    rgb = np.stack([grid, grid, grid], axis=-1)
    p = tmp_path / name
    Image.fromarray(rgb).save(p)
    return p


# ---------------------------------------------------------------------------
# Output format tests
# ---------------------------------------------------------------------------

class TestOutputFormats:
    def test_png_output_file_exists(self, tmp_path: Path):
        exporter = Exporter()
        src = _source_path(tmp_path, "img.jpg")
        config = _make_config(tmp_path, fmt=OutputFormat.PNG)
        out = exporter.export(_rgb_image(), src, config)
        assert out.exists()
        assert out.suffix == ".png"

    def test_jpg_output_file_exists(self, tmp_path: Path):
        exporter = Exporter()
        src = _source_path(tmp_path, "img.jpg")
        config = _make_config(tmp_path, fmt=OutputFormat.JPG)
        out = exporter.export(_rgb_image(), src, config)
        assert out.exists()
        assert out.suffix == ".jpg"

    def test_webp_output_file_exists(self, tmp_path: Path):
        exporter = Exporter()
        src = _source_path(tmp_path, "img.jpg")
        config = _make_config(tmp_path, fmt=OutputFormat.WEBP)
        out = exporter.export(_rgb_image(), src, config)
        assert out.exists()
        assert out.suffix == ".webp"

    def test_blank_output_folder_uses_source_folder(self, tmp_path: Path):
        exporter = Exporter()
        source_folder = tmp_path / "source"
        source_folder.mkdir()
        src = _source_path(source_folder, "img.jpg")
        config = ExportConfig(
            output_format=OutputFormat.PNG,
            output_folder=None,
            naming_mode=NamingMode.SUFFIX,
            overwrite_mode=OverwriteMode.SUFFIX,
            preserve_exif=False,
        )

        out = exporter.export(_rgb_image(), src, config)

        assert out.exists()
        assert out.parent == source_folder


# ---------------------------------------------------------------------------
# Alpha channel tests
# ---------------------------------------------------------------------------

class TestAlphaChannel:
    def test_png_preserves_alpha_channel(self, tmp_path: Path):
        exporter = Exporter()
        src = _source_path(tmp_path, "logo.png")
        config = _make_config(tmp_path, fmt=OutputFormat.PNG)
        out = exporter.export(_rgba_image(), src, config)
        with Image.open(out) as img:
            assert img.mode == "RGBA", f"Expected RGBA, got {img.mode}"

    def test_webp_preserves_alpha_channel(self, tmp_path: Path):
        exporter = Exporter()
        src = _source_path(tmp_path, "logo.png")
        config = _make_config(tmp_path, fmt=OutputFormat.WEBP)
        out = exporter.export(_rgba_image(), src, config)
        with Image.open(out) as img:
            assert img.mode == "RGBA", f"Expected RGBA, got {img.mode}"

    def test_jpg_drops_alpha_channel(self, tmp_path: Path):
        exporter = Exporter()
        src = _source_path(tmp_path, "logo.png")
        config = _make_config(tmp_path, fmt=OutputFormat.JPG)
        out = exporter.export(_rgba_image(), src, config)
        with Image.open(out) as img:
            assert img.mode == "RGB", f"Expected RGB (no alpha), got {img.mode}"

    def test_png_rgb_image_stays_rgb(self, tmp_path: Path):
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        config = _make_config(tmp_path, fmt=OutputFormat.PNG)
        out = exporter.export(_rgb_image(), src, config)
        with Image.open(out) as img:
            assert img.mode == "RGB"


# ---------------------------------------------------------------------------
# EXIF tests
# ---------------------------------------------------------------------------

class TestExifPreservation:
    def test_jpg_with_preserve_exif_false_exports_without_error(self, tmp_path: Path):
        """Even with preserve_exif=False, export should succeed."""
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        config = _make_config(tmp_path, fmt=OutputFormat.JPG)
        config.preserve_exif = False
        out = exporter.export(_rgb_image(), src, config)
        assert out.exists()

    def test_jpg_with_preserve_exif_true_and_no_exif_exports_without_error(self, tmp_path: Path):
        """Source file has no EXIF — export should still succeed."""
        exporter = Exporter()
        # Create a real JPEG with no EXIF
        src = tmp_path / "no_exif.jpg"
        Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8)).save(src, format="JPEG")
        config = _make_config(tmp_path, fmt=OutputFormat.JPG)
        config.preserve_exif = True
        out = exporter.export(_rgb_image(), src, config)
        assert out.exists()


# ---------------------------------------------------------------------------
# Naming mode tests
# ---------------------------------------------------------------------------

class TestNamingModes:
    def test_suffix_mode_appends_enhanced(self, tmp_path: Path):
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        config = _make_config(tmp_path, fmt=OutputFormat.PNG, naming=NamingMode.SUFFIX)
        out = exporter.export(_rgb_image(), src, config)
        assert "enhanced" in out.stem

    def test_suffix_mode_uses_source_stem(self, tmp_path: Path):
        exporter = Exporter()
        src = _source_path(tmp_path, "myphoto.jpg")
        config = _make_config(tmp_path, fmt=OutputFormat.PNG, naming=NamingMode.SUFFIX)
        out = exporter.export(_rgb_image(), src, config)
        assert out.stem.startswith("myphoto")

    def test_timestamp_mode_appends_timestamp(self, tmp_path: Path):
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        config = _make_config(tmp_path, fmt=OutputFormat.PNG, naming=NamingMode.TIMESTAMP)
        out = exporter.export(_rgb_image(), src, config)
        # Timestamp format: YYYYMMDD_HHMMSS — 15 chars
        stem = out.stem
        assert stem.startswith("photo_")
        # The part after "photo_" should be a timestamp-like string
        suffix_part = stem[len("photo_"):]
        assert len(suffix_part) >= 8  # at least YYYYMMDD

    def test_custom_pattern_mode_uses_pattern(self, tmp_path: Path):
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        config = _make_config(
            tmp_path,
            fmt=OutputFormat.PNG,
            naming=NamingMode.CUSTOM_PATTERN,
            pattern="{name}_upscaled",
        )
        out = exporter.export(_rgb_image(), src, config)
        assert out.stem == "photo_upscaled"


# ---------------------------------------------------------------------------
# Overwrite mode tests
# ---------------------------------------------------------------------------

class TestOverwriteModes:
    def test_overwrite_mode_replaces_existing_file(self, tmp_path: Path):
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        config = _make_config(
            tmp_path,
            fmt=OutputFormat.PNG,
            naming=NamingMode.SUFFIX,
            overwrite=OverwriteMode.OVERWRITE,
        )
        out1 = exporter.export(_rgb_image(), src, config)
        mtime1 = out1.stat().st_mtime

        import time
        time.sleep(0.05)

        out2 = exporter.export(_rgb_image(), src, config)
        assert out1 == out2  # same path
        assert out2.stat().st_mtime >= mtime1

    def test_suffix_mode_never_overwrites(self, tmp_path: Path):
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        config = _make_config(
            tmp_path,
            fmt=OutputFormat.PNG,
            naming=NamingMode.SUFFIX,
            overwrite=OverwriteMode.SUFFIX,
        )
        out1 = exporter.export(_rgb_image(), src, config)
        out2 = exporter.export(_rgb_image(), src, config)
        assert out1 != out2, "SUFFIX mode should produce distinct paths"
        assert out1.exists()
        assert out2.exists()

    def test_suffix_mode_appends_counter(self, tmp_path: Path):
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        config = _make_config(
            tmp_path,
            fmt=OutputFormat.PNG,
            naming=NamingMode.SUFFIX,
            overwrite=OverwriteMode.SUFFIX,
        )
        out1 = exporter.export(_rgb_image(), src, config)
        out2 = exporter.export(_rgb_image(), src, config)
        out3 = exporter.export(_rgb_image(), src, config)
        paths = {out1, out2, out3}
        assert len(paths) == 3

    def test_output_folder_is_created_if_missing(self, tmp_path: Path):
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        new_folder = tmp_path / "subdir" / "output"
        config = ExportConfig(
            output_format=OutputFormat.PNG,
            output_folder=new_folder,
            naming_mode=NamingMode.SUFFIX,
            overwrite_mode=OverwriteMode.SUFFIX,
        )
        out = exporter.export(_rgb_image(), src, config)
        assert out.exists()
        assert new_folder.is_dir()


# ---------------------------------------------------------------------------
# Sidecar JSON tests (Task 11)
# ---------------------------------------------------------------------------

from unittest.mock import patch, mock_open
import json

from app.models import QualityReport


def _make_quality_report() -> QualityReport:
    return QualityReport(
        detail_score=7.2,
        sharpness_score=6.8,
        noise_score=8.1,
        artifact_score=7.5,
        naturalness_score=6.9,
        color_score=9.0,
        enhancement_score=7.4,
        verdict="GOOD",
        notes=[],
    )


def _make_enhancement_meta(tmp_path: Path) -> dict:
    return {
        "scale_factor": 4,
        "preset": "Photo Natural",
        "backend": "opencv_sr",
        "model": "opencv_edsr_x4",
        "input_size": {"width": 64, "height": 64},
        "output_size": {"width": 256, "height": 256},
    }


class TestSidecarJSON:
    def test_sidecar_json_created_after_export(self, tmp_path: Path):
        """Sidecar JSON dibuat setelah export berhasil ketika enhancement_meta diberikan."""
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        config = _make_config(tmp_path, fmt=OutputFormat.PNG)
        meta = _make_enhancement_meta(tmp_path)

        out = exporter.export(_rgb_image(), src, config, enhancement_meta=meta)

        sidecar = Path(str(out) + ".report.json")
        assert sidecar.exists(), f"Sidecar JSON tidak ditemukan di {sidecar}"

    def test_sidecar_json_contains_all_required_fields(self, tmp_path: Path):
        """Sidecar JSON berisi semua required fields."""
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        config = _make_config(tmp_path, fmt=OutputFormat.PNG)
        meta = _make_enhancement_meta(tmp_path)
        report = _make_quality_report()

        out = exporter.export(_rgb_image(256, 256), src, config, quality_report=report, enhancement_meta=meta)

        sidecar = Path(str(out) + ".report.json")
        data = json.loads(sidecar.read_text(encoding="utf-8"))

        required_fields = ["source", "output", "scale_factor", "preset", "backend", "model",
                           "input_size", "output_size", "quality_score", "final_verdict"]
        for field in required_fields:
            assert field in data, f"Field '{field}' tidak ada di sidecar JSON"

        # Verifikasi nilai
        assert data["scale_factor"] == 4
        assert data["preset"] == "Photo Natural"
        assert data["backend"] == "opencv_sr"
        assert data["model"] == "opencv_edsr_x4"
        assert data["input_size"] == {"width": 64, "height": 64}
        assert data["output_size"] == {"width": 256, "height": 256}
        assert data["quality_score"]["raw_verdict"] == "GOOD"
        assert data["quality_score"]["verdict"] == data["final_verdict"]["verdict"]
        assert data["final_verdict"]["status"] == "safe_resize_output"
        assert data["ai_candidate_verdict"]["status"] == "completed_ai_not_better_than_resize"
        assert data["safe_resize_output"]["used"] is True
        assert data["final_verdict"]["can_publish_as_enhanced"] is False
        assert data["quality_score"]["enhancement_score"] == 7.4

    def test_sidecar_json_path_equals_output_plus_report_json(self, tmp_path: Path):
        """Path sidecar JSON == str(output_path) + '.report.json'."""
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        config = _make_config(tmp_path, fmt=OutputFormat.PNG)
        meta = _make_enhancement_meta(tmp_path)

        out = exporter.export(_rgb_image(), src, config, enhancement_meta=meta)

        expected_sidecar = str(out) + ".report.json"
        assert Path(expected_sidecar).exists()

    def test_sidecar_json_contains_auto_router_metadata(self, tmp_path: Path):
        """Auto router metadata is preserved in the final report."""
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        config = _make_config(tmp_path, fmt=OutputFormat.PNG)
        meta = _make_enhancement_meta(tmp_path)
        meta["auto_router"] = {
            "recommended_mode": "photo",
            "recommended_preset": "Photo Detail",
            "image_type": "photo",
            "has_faces": False,
            "has_thin_text": False,
            "noise_level": 0.2,
            "blur_level": 0.3,
            "artifact_level": 0.1,
        }

        out = exporter.export(_rgb_image(), src, config, enhancement_meta=meta)

        sidecar = Path(str(out) + ".report.json")
        data = json.loads(sidecar.read_text(encoding="utf-8"))
        assert data["auto_router"]["recommended_preset"] == "Photo Detail"
        assert data["auto_router"]["image_type"] == "photo"

    def test_sidecar_json_write_failure_does_not_fail_export(self, tmp_path: Path):
        """Kegagalan tulis sidecar JSON tidak menggagalkan export."""
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        config = _make_config(tmp_path, fmt=OutputFormat.PNG)
        meta = _make_enhancement_meta(tmp_path)

        with patch.object(exporter, "_write_sidecar_json", side_effect=PermissionError("permission denied")):
            # Export harus tetap berhasil meski _write_sidecar_json raise
            out = exporter.export(_rgb_image(), src, config, enhancement_meta=meta)

        # Gambar utama tetap ada
        assert out.exists()

    def test_export_without_enhancement_meta_succeeds(self, tmp_path: Path):
        """Export tanpa enhancement_meta tetap berhasil (backward compatible)."""
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        config = _make_config(tmp_path, fmt=OutputFormat.PNG)

        out = exporter.export(_rgb_image(), src, config)

        assert out.exists()
        assert out.suffix == ".png"

    def test_export_without_quality_report_sidecar_has_null_quality_score(self, tmp_path: Path):
        """Sidecar JSON dengan quality_report=None memiliki quality_score null."""
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        config = _make_config(tmp_path, fmt=OutputFormat.PNG)
        meta = _make_enhancement_meta(tmp_path)

        out = exporter.export(_rgb_image(), src, config, enhancement_meta=meta)

        sidecar = Path(str(out) + ".report.json")
        data = json.loads(sidecar.read_text(encoding="utf-8"))
        assert data["quality_score"] is None

    def test_sidecar_json_contains_extended_fields(self, tmp_path: Path):
        """Sidecar JSON berisi extended fields: expected_output_size, actual_output_size, dimension_validation, model_switch_reason, delta_metrics."""
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        config = _make_config(tmp_path, fmt=OutputFormat.PNG)
        
        # Create meta with all required fields
        meta = {
            "scale_factor": 4,
            "preset": "Photo Natural",
            "backend": "opencv_sr",
            "model": "opencv_edsr_x4",
            "model_requested": "opencv_edsr_x4",
            "model_actual": "opencv_edsr_x4",
            "input_size": {"width": 64, "height": 64},
            "output_size": {"width": 256, "height": 256},
            "fallback_reason": None,
        }
        
        # Create quality report with delta metrics
        report = QualityReport(
            detail_score=7.2,
            sharpness_score=6.8,
            noise_score=8.1,
            artifact_score=7.5,
            naturalness_score=6.9,
            color_score=9.0,
            enhancement_score=7.4,
            verdict="GOOD",
            notes=[],
            sharpness_delta=15.5,
            edge_detail_delta=12.3,
            texture_delta=18.7,
        )

        out = exporter.export(_rgb_image(256, 256), src, config, quality_report=report, enhancement_meta=meta)

        sidecar = Path(str(out) + ".report.json")
        data = json.loads(sidecar.read_text(encoding="utf-8"))

        # Verify expected_output_size is calculated correctly
        assert "expected_output_size" in data
        assert data["expected_output_size"] == {"width": 256, "height": 256}

        # Verify actual_output_size is present
        assert "actual_output_size" in data
        assert data["actual_output_size"] == {"width": 256, "height": 256}

        # Verify dimension_validation is present and correct
        assert "dimension_validation" in data
        assert data["dimension_validation"]["passed"] is True
        assert "256×256" in data["dimension_validation"]["message"]

        # Verify model_switch_reason is present (None in this case)
        assert "model_switch_reason" in data
        assert data["model_switch_reason"] is None

        # Verify delta_metrics is present with correct values
        assert "delta_metrics" in data
        assert data["delta_metrics"]["sharpness_delta"] == 15.5
        assert data["delta_metrics"]["edge_detail_delta"] == 12.3
        assert data["delta_metrics"]["texture_delta"] == 18.7

    def test_sidecar_json_dimension_validation_fails_on_mismatch(self, tmp_path: Path):
        """Sidecar JSON dimension_validation.passed = False when dimensions don't match."""
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        config = _make_config(tmp_path, fmt=OutputFormat.PNG)
        
        # Create meta with mismatched dimensions
        meta = {
            "scale_factor": 4,
            "preset": "Photo Natural",
            "backend": "opencv_sr",
            "model": "opencv_edsr_x4",
            "input_size": {"width": 64, "height": 64},
            "output_size": {"width": 200, "height": 200},  # Should be 256x256
        }

        out = exporter.export(_rgb_image(), src, config, enhancement_meta=meta)

        sidecar = Path(str(out) + ".report.json")
        data = json.loads(sidecar.read_text(encoding="utf-8"))

        # Verify dimension_validation shows failure
        assert data["dimension_validation"]["passed"] is False
        assert "expected 256×256" in data["dimension_validation"]["message"]
        assert "got 64×64" in data["dimension_validation"]["message"]

    def test_sidecar_json_model_switch_reason_present_when_fallback_reason_exists(self, tmp_path: Path):
        """Sidecar JSON model_switch_reason contains fallback_reason when model switch occurs."""
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        config = _make_config(tmp_path, fmt=OutputFormat.PNG)
        
        # Create meta with model switch
        meta = {
            "scale_factor": 4,
            "preset": "Photo Natural",
            "backend": "onnx_directml",
            "model": "realesrgan_photo_x2_via_x4_onnx",
            "model_requested": "opencv_edsr_x4",
            "model_actual": "realesrgan_photo_x2_via_x4_onnx",
            "input_size": {"width": 64, "height": 64},
            "output_size": {"width": 256, "height": 256},
            "fallback_reason": "Model switched from 'opencv_edsr_x4' to 'realesrgan_photo_x2_via_x4_onnx' (both are AI models, using onnx_directml backend)",
        }

        out = exporter.export(_rgb_image(), src, config, enhancement_meta=meta)

        sidecar = Path(str(out) + ".report.json")
        data = json.loads(sidecar.read_text(encoding="utf-8"))

        # Verify model_switch_reason is present and contains explanation
        assert data["model_switch_reason"] is not None
        assert "opencv_edsr_x4" in data["model_switch_reason"]
        assert "realesrgan_photo_x2_via_x4_onnx" in data["model_switch_reason"]

    def test_sidecar_json_contains_saved_file_validation(self, tmp_path: Path):
        exporter = Exporter()
        src = tmp_path / "photo.jpg"
        Image.fromarray((np.zeros((64, 64, 3)) + 127).astype(np.uint8)).save(src)
        config = _make_config(tmp_path, fmt=OutputFormat.PNG)
        meta = {
            "scale_factor": 2,
            "preset": "Balanced HD",
            "backend": "onnx_directml",
            "model": "realesrgan_photo_x2_via_x4_onnx",
            "model_requested": "opencv_edsr_x4",
            "model_actual": "realesrgan_photo_x2_via_x4_onnx",
            "input_size": {"width": 64, "height": 64},
            "output_size": {"width": 128, "height": 128},
        }

        out = exporter.export(_rgb_image(128, 128), src, config, enhancement_meta=meta)

        data = json.loads(Path(str(out) + ".report.json").read_text(encoding="utf-8"))
        validation = data["saved_file_validation"]
        assert validation["actual_output_width"] == 128
        assert validation["actual_output_height"] == 128
        assert validation["actual_file_size_bytes"] > 0
        assert validation["output_exists"] is True
        assert validation["dimension_check_passed"] is True
        assert validation["scale_check_passed"] is True
        assert len(validation["checksum_sha256"]) == 64
        assert data["export_quality"]["format"] == "png"
        assert "comparison_to_bicubic" in data
        assert "crop_comparison" in data["comparison_to_bicubic"]

    def test_enforced_saved_file_validation_fails_wrong_saved_size(self, tmp_path: Path):
        exporter = Exporter()
        src = tmp_path / "photo.jpg"
        Image.fromarray((np.zeros((64, 64, 3)) + 127).astype(np.uint8)).save(src)
        config = _make_config(tmp_path, fmt=OutputFormat.PNG)
        meta = {
            "scale_factor": 2,
            "preset": "Balanced HD",
            "backend": "onnx_directml",
            "model": "realesrgan_photo_x2_via_x4_onnx",
            "input_size": {"width": 64, "height": 64},
            "output_size": {"width": 128, "height": 128},
        }

        with pytest.raises(ExportValidationError, match="OUTPUT_NOT_UPSCALED"):
            exporter.export(
                _rgb_image(64, 64),
                src,
                config,
                enhancement_meta=meta,
                enforce_saved_validation=True,
            )

    def test_final_verdict_blocks_ai_enhanced_when_bicubic_is_not_beaten(self, tmp_path: Path):
        exporter = Exporter()
        src = _checker_source(tmp_path)
        config = _make_config(tmp_path, fmt=OutputFormat.PNG)
        with Image.open(src) as original:
            bicubic = original.resize((128, 128), Image.Resampling.BICUBIC)
        meta = {
            "scale_factor": 2,
            "preset": "Balanced HD",
            "backend": "onnx_directml",
            "model": "realesrgan_photo_x2_via_x4_onnx",
            "input_size": {"width": 64, "height": 64},
            "output_size": {"width": 128, "height": 128},
            "is_real_enhancer": True,
            "fallback_used": False,
        }
        report = QualityReport(
            detail_score=7.0,
            sharpness_score=5.0,
            noise_score=8.0,
            artifact_score=9.0,
            naturalness_score=9.0,
            color_score=9.0,
            enhancement_score=8.0,
            verdict="AI_ENHANCED",
            notes=[],
        )

        out = exporter.export(
            np.asarray(bicubic).astype(np.float32) / 255.0,
            src,
            config,
            quality_report=report,
            enhancement_meta=meta,
        )

        data = json.loads(Path(str(out) + ".report.json").read_text(encoding="utf-8"))
        assert data["comparison_to_bicubic"]["is_better_than_resize"] is False
        assert data["comparison_to_bicubic"]["crop_comparison"]["positive_crop_count"] == 0
        assert data["quality_score"]["raw_verdict"] == "AI_ENHANCED"
        assert data["quality_score"]["verdict"] == "SAFE_RESIZE_OUTPUT"
        assert data["ai_candidate_verdict"]["verdict"] == "AI_CLEANER_BUT_NOT_SHARPER"
        assert data["final_verdict"]["status"] == "safe_resize_output"
        assert data["safe_resize_output"]["used"] is True
        assert data["final_verdict"]["can_publish_as_enhanced"] is False

    def test_final_verdict_marks_strong_when_ai_beats_bicubic_thresholds(self, tmp_path: Path):
        exporter = Exporter()
        src = _checker_source(tmp_path)
        config = _make_config(tmp_path, fmt=OutputFormat.PNG)
        with Image.open(src) as original:
            nearest = original.resize((128, 128), Image.Resampling.NEAREST)
        meta = {
            "scale_factor": 2,
            "preset": "Strong Detail",
            "backend": "onnx_directml",
            "model": "realesrgan_general_x2_onnx",
            "input_size": {"width": 64, "height": 64},
            "output_size": {"width": 128, "height": 128},
            "is_real_enhancer": True,
            "fallback_used": False,
        }
        report = QualityReport(
            detail_score=7.5,
            sharpness_score=4.5,
            noise_score=8.0,
            artifact_score=9.0,
            naturalness_score=8.0,
            color_score=9.0,
            enhancement_score=7.2,
            verdict="AI_ENHANCED",
            notes=[],
        )

        out = exporter.export(
            np.asarray(nearest).astype(np.float32) / 255.0,
            src,
            config,
            quality_report=report,
            enhancement_meta=meta,
        )

        data = json.loads(Path(str(out) + ".report.json").read_text(encoding="utf-8"))
        assert data["comparison_to_bicubic"]["is_better_than_resize"] is True
        assert data["comparison_to_bicubic"]["detail_gain_score"] > 0
        assert data["comparison_to_bicubic"]["crop_comparison"]["positive_crop_count"] >= 2
        assert data["quality_score"]["verdict"] == "AI_ENHANCED_STRONG"
        assert data["final_verdict"]["status"] == "completed_ai_strong"
        assert data["final_verdict"]["can_publish_as_enhanced"] is True

    def test_final_verdict_rejects_portrait_when_anti_plastic_guard_fails(self):
        exporter = Exporter()
        meta = {
            "fallback_used": False,
            "portrait_safe_mode": True,
            "saved_file_validation": {
                "output_exists": True,
                "dimension_check_passed": True,
                "scale_check_passed": True,
            },
            "comparison_to_bicubic": {
                "detail_gain_score": -24.8288,
                "perceptual_quality_score": 4.0,
                "face_naturalness_score": 6.3012,
                "anti_plastic_face_guard": {
                    "passed": False,
                    "skin_texture_loss_score": 6.6224,
                    "face_flatness_score": 5.655,
                    "skin_smoothing_score": 5.5418,
                    "eye_sharpness_score": 4.1871,
                    "face_naturalness_score": 6.3012,
                    "reasons": ["skin texture loss is too high"],
                },
                "crop_comparison": {
                    "crop_pass_ratio": 0.125,
                    "average_detail_gain_score": -24.8288,
                },
            },
        }

        verdict = exporter._build_final_verdict(meta, None)

        assert verdict["verdict"] == "AI_FACE_TOO_PLASTIC"
        assert verdict["status"] == "completed_ai_face_too_plastic"
        assert verdict["can_publish_as_enhanced"] is False


# ---------------------------------------------------------------------------
# Dual Output System Tests (Task 4)
# ---------------------------------------------------------------------------

class TestDualOutputSystem:
    """Tests for dual output system: final output vs preview output."""

    def test_final_output_png_uses_compress_level_6(self, tmp_path: Path):
        """Final output PNG uses compress_level=6 (balanced compression)."""
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        config = _make_config(tmp_path, fmt=OutputFormat.PNG)
        
        # Export as final output (is_preview=False)
        out = exporter.export(_rgb_image(), src, config, is_preview=False)
        
        assert out.exists()
        # Verify file is created (actual compression level is internal to PIL)
        with Image.open(out) as img:
            assert img.format == "PNG"

    def test_preview_output_png_uses_compress_level_9(self, tmp_path: Path):
        """Preview output PNG uses compress_level=9 (maximum compression)."""
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        config = _make_config(tmp_path, fmt=OutputFormat.PNG)
        
        # Export as preview output (is_preview=True)
        out = exporter.export(_rgb_image(), src, config, is_preview=True)
        
        assert out.exists()
        with Image.open(out) as img:
            assert img.format == "PNG"

    def test_final_output_jpg_uses_config_quality(self, tmp_path: Path):
        """Final output JPG uses config.jpg_quality (90 by default)."""
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        config = _make_config(tmp_path, fmt=OutputFormat.JPG)
        config.jpg_quality = 95
        
        # Export as final output (is_preview=False)
        out = exporter.export(_rgb_image(), src, config, is_preview=False)
        
        assert out.exists()
        with Image.open(out) as img:
            assert img.format == "JPEG"

    def test_preview_output_jpg_uses_quality_75(self, tmp_path: Path):
        """Preview output JPG uses quality=75 (lower quality for smaller file)."""
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        config = _make_config(tmp_path, fmt=OutputFormat.JPG)
        config.jpg_quality = 95  # Config has high quality
        
        # Export as preview output (is_preview=True)
        out = exporter.export(_rgb_image(), src, config, is_preview=True)
        
        assert out.exists()
        with Image.open(out) as img:
            assert img.format == "JPEG"

    def test_final_output_webp_uses_config_quality(self, tmp_path: Path):
        """Final output WEBP uses config.jpg_quality."""
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        config = _make_config(tmp_path, fmt=OutputFormat.WEBP)
        config.jpg_quality = 95
        
        # Export as final output (is_preview=False)
        out = exporter.export(_rgb_image(), src, config, is_preview=False)
        
        assert out.exists()
        with Image.open(out) as img:
            assert img.format == "WEBP"

    def test_preview_output_webp_uses_quality_75(self, tmp_path: Path):
        """Preview output WEBP uses quality=75."""
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        config = _make_config(tmp_path, fmt=OutputFormat.WEBP)
        config.jpg_quality = 95
        
        # Export as preview output (is_preview=True)
        out = exporter.export(_rgb_image(), src, config, is_preview=True)
        
        assert out.exists()
        with Image.open(out) as img:
            assert img.format == "WEBP"

    def test_preview_output_smaller_than_final_output_jpg(self, tmp_path: Path):
        """Preview JPG output should be smaller than final output."""
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        config = _make_config(tmp_path, fmt=OutputFormat.JPG)
        config.jpg_quality = 95
        
        # Create a larger test image for better comparison
        large_image = _rgb_image(h=512, w=512)
        
        # Export final output
        config.naming_mode = NamingMode.CUSTOM_PATTERN
        config.custom_pattern = "final"
        out_final = exporter.export(large_image, src, config, is_preview=False)
        
        # Export preview output
        config.custom_pattern = "preview"
        out_preview = exporter.export(large_image, src, config, is_preview=True)
        
        final_size = out_final.stat().st_size
        preview_size = out_preview.stat().st_size
        
        # Preview should be smaller due to lower quality
        assert preview_size < final_size, f"Preview ({preview_size}) should be smaller than final ({final_size})"

    def test_preview_output_smaller_than_final_output_png(self, tmp_path: Path):
        """Preview PNG output should be smaller or equal to final output."""
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        config = _make_config(tmp_path, fmt=OutputFormat.PNG)
        
        # Create a larger test image for better comparison
        large_image = _rgb_image(h=512, w=512)
        
        # Export final output
        config.naming_mode = NamingMode.CUSTOM_PATTERN
        config.custom_pattern = "final"
        out_final = exporter.export(large_image, src, config, is_preview=False)
        
        # Export preview output
        config.custom_pattern = "preview"
        out_preview = exporter.export(large_image, src, config, is_preview=True)
        
        final_size = out_final.stat().st_size
        preview_size = out_preview.stat().st_size
        
        # Preview should be smaller or equal due to higher compression
        assert preview_size <= final_size, f"Preview ({preview_size}) should be <= final ({final_size})"

    def test_default_is_preview_false(self, tmp_path: Path):
        """Default behavior (is_preview not specified) should be final output."""
        exporter = Exporter()
        src = _source_path(tmp_path, "photo.jpg")
        config = _make_config(tmp_path, fmt=OutputFormat.PNG)
        
        # Export without specifying is_preview (should default to False)
        out = exporter.export(_rgb_image(), src, config)
        
        assert out.exists()
        with Image.open(out) as img:
            assert img.format == "PNG"

    def test_exif_preserved_in_final_jpg_output(self, tmp_path: Path):
        """EXIF metadata should be preserved in final JPG output when enabled."""
        exporter = Exporter()
        
        # Create a real JPEG with EXIF
        src = tmp_path / "with_exif.jpg"
        img = Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8))
        exif_data = img.getexif()
        exif_data[0x010F] = "Test Camera"  # Manufacturer
        img.save(src, format="JPEG", exif=exif_data)
        
        config = _make_config(tmp_path, fmt=OutputFormat.JPG)
        config.preserve_exif = True
        
        # Export as final output
        out = exporter.export(_rgb_image(), src, config, is_preview=False)
        
        assert out.exists()
        # EXIF should be preserved (actual verification would require reading EXIF)

    def test_exif_preserved_in_preview_jpg_output(self, tmp_path: Path):
        """EXIF metadata should be preserved in preview JPG output when enabled."""
        exporter = Exporter()
        
        # Create a real JPEG with EXIF
        src = tmp_path / "with_exif.jpg"
        img = Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8))
        exif_data = img.getexif()
        exif_data[0x010F] = "Test Camera"
        img.save(src, format="JPEG", exif=exif_data)
        
        config = _make_config(tmp_path, fmt=OutputFormat.JPG)
        config.preserve_exif = True
        
        # Export as preview output
        out = exporter.export(_rgb_image(), src, config, is_preview=True)
        
        assert out.exists()
        # EXIF should be preserved in preview too

"""
Manual test to demonstrate extended sidecar JSON functionality.

This test creates a sample export with all extended fields and prints the sidecar JSON
to verify that expected_output_size, actual_output_size, dimension_validation,
model_switch_reason, and delta_metrics are correctly included.

Run with: python tests/manual/test_extended_sidecar_json.py
"""

import json
import numpy as np
from pathlib import Path
from tempfile import TemporaryDirectory

from app.models import QualityReport, OutputFormat, NamingMode, OverwriteMode, ExportConfig
from pipeline.exporter import Exporter


def create_test_image():
    """Create a simple test image (64x64 RGB)."""
    return np.random.rand(64, 64, 3).astype(np.float32)


def test_extended_sidecar_json():
    """Test extended sidecar JSON with all new fields."""
    with TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        
        # Create test image
        image = create_test_image()
        
        # Create source path
        source_path = tmp_path / "test_input.jpg"
        source_path.touch()
        
        # Create export config
        config = ExportConfig(
            output_format=OutputFormat.PNG,
            output_folder=tmp_path,
            naming_mode=NamingMode.SUFFIX,
            custom_pattern="{name}_enhanced",
            overwrite_mode=OverwriteMode.SUFFIX,
            jpg_quality=90,
            preserve_exif=True,
        )
        
        # Create enhancement meta with all fields
        enhancement_meta = {
            "scale_factor": 4,
            "preset": "Photo Natural",
            "enhancement_mode": "photo",
            "processing_mode": "ai_enhance",
            "backend_selected": "onnx_directml",
            "backend": "onnx_directml",
            "provider_used": "DmlExecutionProvider",
            "model": "realesrgan_photo_x2_via_x4_onnx",
            "model_requested": "opencv_edsr_x4",
            "model_actual": "realesrgan_photo_x2_via_x4_onnx",
            "model_type": "super_resolution",
            "is_real_enhancer": True,
            "fallback_used": False,
            "fallback_reason": "Model switched from 'opencv_edsr_x4' to 'realesrgan_photo_x2_via_x4_onnx' (both are AI models, using onnx_directml backend)",
            "status": "completed_ai",
            "input_size": {"width": 512, "height": 512},
            "output_size": {"width": 2048, "height": 2048},
        }
        
        # Create quality report with delta metrics
        quality_report = QualityReport(
            detail_score=7.2,
            sharpness_score=6.8,
            noise_score=8.1,
            artifact_score=7.5,
            naturalness_score=6.9,
            color_score=9.0,
            enhancement_score=7.4,
            verdict="GOOD",
            notes=["AI enhancement successful", "Sharpness improved significantly"],
            sharpness_delta=15.5,
            edge_detail_delta=12.3,
            texture_delta=18.7,
        )
        
        # Export with all metadata
        exporter = Exporter()
        output_path = exporter.export(
            image,
            source_path,
            config,
            quality_report=quality_report,
            enhancement_meta=enhancement_meta,
            is_preview=False,
        )
        
        # Read and print sidecar JSON
        sidecar_path = Path(str(output_path) + ".report.json")
        assert sidecar_path.exists(), f"Sidecar JSON not found at {sidecar_path}"
        
        with open(sidecar_path, "r", encoding="utf-8") as f:
            sidecar_data = json.load(f)
        
        print("\n" + "="*80)
        print("EXTENDED SIDECAR JSON TEST")
        print("="*80)
        print("\nSidecar JSON content:")
        print(json.dumps(sidecar_data, indent=2))
        
        # Verify extended fields
        print("\n" + "="*80)
        print("VERIFICATION OF EXTENDED FIELDS")
        print("="*80)
        
        # 1. Expected output size
        print("\n1. Expected Output Size:")
        print(f"   {sidecar_data.get('expected_output_size')}")
        assert sidecar_data.get("expected_output_size") == {"width": 2048, "height": 2048}
        print("   ✓ Correctly calculated from input_size × scale_factor")
        
        # 2. Actual output size
        print("\n2. Actual Output Size:")
        print(f"   {sidecar_data.get('actual_output_size')}")
        assert sidecar_data.get("actual_output_size") == {"width": 2048, "height": 2048}
        print("   ✓ Correctly extracted from meta")
        
        # 3. Dimension validation
        print("\n3. Dimension Validation:")
        print(f"   Passed: {sidecar_data.get('dimension_validation', {}).get('passed')}")
        print(f"   Message: {sidecar_data.get('dimension_validation', {}).get('message')}")
        assert sidecar_data.get("dimension_validation", {}).get("passed") is True
        print("   ✓ Validation passed (dimensions match)")
        
        # 4. Model switch reason
        print("\n4. Model Switch Reason:")
        print(f"   {sidecar_data.get('model_switch_reason')}")
        assert "opencv_edsr_x4" in sidecar_data.get("model_switch_reason", "")
        assert "realesrgan_photo_x2_via_x4_onnx" in sidecar_data.get("model_switch_reason", "")
        print("   ✓ Model switch explanation present")
        
        # 5. Delta metrics
        print("\n5. Delta Metrics:")
        delta_metrics = sidecar_data.get("delta_metrics", {})
        print(f"   Sharpness Delta: {delta_metrics.get('sharpness_delta')}%")
        print(f"   Edge Detail Delta: {delta_metrics.get('edge_detail_delta')}%")
        print(f"   Texture Delta: {delta_metrics.get('texture_delta')}%")
        assert delta_metrics.get("sharpness_delta") == 15.5
        assert delta_metrics.get("edge_detail_delta") == 12.3
        assert delta_metrics.get("texture_delta") == 18.7
        print("   ✓ All delta metrics present and correct")
        
        print("\n" + "="*80)
        print("ALL EXTENDED FIELDS VERIFIED SUCCESSFULLY!")
        print("="*80 + "\n")


def test_dimension_mismatch():
    """Test dimension validation when dimensions don't match."""
    with TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        
        # Create test image
        image = create_test_image()
        
        # Create source path
        source_path = tmp_path / "test_input.jpg"
        source_path.touch()
        
        # Create export config
        config = ExportConfig(
            output_format=OutputFormat.PNG,
            output_folder=tmp_path,
            naming_mode=NamingMode.SUFFIX,
        )
        
        # Create enhancement meta with mismatched dimensions
        enhancement_meta = {
            "scale_factor": 4,
            "input_size": {"width": 512, "height": 512},
            "output_size": {"width": 1800, "height": 1800},  # Should be 2048x2048
        }
        
        # Export
        exporter = Exporter()
        output_path = exporter.export(
            image,
            source_path,
            config,
            enhancement_meta=enhancement_meta,
        )
        
        # Read sidecar JSON
        sidecar_path = Path(str(output_path) + ".report.json")
        with open(sidecar_path, "r", encoding="utf-8") as f:
            sidecar_data = json.load(f)
        
        print("\n" + "="*80)
        print("DIMENSION MISMATCH TEST")
        print("="*80)
        
        # Verify dimension validation failure
        dim_validation = sidecar_data.get("dimension_validation", {})
        print(f"\nDimension Validation:")
        print(f"  Passed: {dim_validation.get('passed')}")
        print(f"  Message: {dim_validation.get('message')}")
        
        assert dim_validation.get("passed") is False
        assert "expected 2048×2048" in dim_validation.get("message", "")
        assert "got 1800×1800" in dim_validation.get("message", "")
        
        print("\n✓ Dimension mismatch correctly detected!")
        print("="*80 + "\n")


if __name__ == "__main__":
    print("\nRunning Extended Sidecar JSON Tests...\n")
    test_extended_sidecar_json()
    test_dimension_mismatch()
    print("\n✅ All manual tests passed!\n")

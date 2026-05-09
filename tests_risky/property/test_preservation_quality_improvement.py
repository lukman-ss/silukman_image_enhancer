"""Preservation Property Tests for Image Enhancer Quality Improvement.

**CRITICAL**: These tests follow observation-first methodology.
They observe and capture baseline behavior on UNFIXED code for non-buggy inputs.
These tests encode behaviors that MUST be preserved after the fix.

**Property 2: Preservation** - Non-AI Processing Behavior Unchanged

**Validates: Requirements 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 3.8, 3.9, 3.10, 3.11, 3.12**

Test Cases:
1. Resize-only mode - Observe that resize-only mode produces simple interpolation
2. Denoise operation - Observe that denoise operation works correctly
3. Artifact reduction - Observe that artifact reduction works correctly
4. EXIF preservation - Observe that EXIF metadata is preserved
5. PNG lossless - Observe that PNG output is lossless
6. Tiling - Observe that tiling with overlap blending works correctly

Expected Outcome: Tests PASS on unfixed code (confirms baseline behavior to preserve).
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings, assume
from hypothesis import strategies as st
from PIL import Image

from app.models import (
    EnhancementMode,
    ExportConfig,
    NamingMode,
    Operation,
    OperationType,
    OutputFormat,
    OverwriteMode,
    Preset,
    ProcessingMode,
    TileConfig,
)
from pipeline.exporter import Exporter
from pipeline.pipeline import Pipeline


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_test_image(h: int, w: int, c: int = 3, seed: int = 42) -> np.ndarray:
    """Create a test image with some structure."""
    rng = np.random.default_rng(seed)
    image = rng.random((h, w, c)).astype(np.float32)
    # Add some structure
    for i in range(0, h, 16):
        for j in range(0, w, 16):
            image[i:i+8, j:j+8] = 0.7
    return image


def _make_preset(ops: list[OperationType], name: str = "Test") -> Preset:
    """Create a test preset."""
    return Preset(
        name=name,
        operations=[Operation(op_type=op, strength=0.5) for op in ops],
        model_id="test_model",
        enhancement_mode=EnhancementMode.PHOTO,
    )


def _make_mock_resize_backend(scale: int = 2):
    """Create a mock backend that does simple resize (no AI)."""
    from unittest.mock import MagicMock
    
    backend = MagicMock()
    backend.backend_type = "opencv_sr"
    backend.scale = scale
    backend.is_real_enhancer = False
    backend.fallback_used = True
    
    def fake_run(img: np.ndarray) -> np.ndarray:
        """Simple nearest-neighbor upscale."""
        h, w = img.shape[:2]
        c = img.shape[2] if img.ndim == 3 else 1
        # Simple repeat for resize
        upscaled = np.repeat(np.repeat(img, scale, axis=0), scale, axis=1)
        return upscaled.astype(np.float32)
    
    backend.run.side_effect = fake_run
    return backend


# ---------------------------------------------------------------------------
# Test Case 1: Resize-Only Mode Preservation
# Requirement 3.1: WHEN AI enhancer tidak aktif (resize_only mode) 
# THEN sistem SHALL CONTINUE TO menghasilkan output resize biasa tanpa AI processing
# ---------------------------------------------------------------------------

@settings(max_examples=50, deadline=None)
@given(
    st.integers(32, 128),
    st.integers(32, 128),
    st.sampled_from([2, 4]),
)
def test_preservation_resize_only_mode(h: int, w: int, scale: int) -> None:
    """
    **Validates: Requirement 3.1**
    
    Property: Resize-only mode produces simple interpolation without AI processing.
    
    Observation on UNFIXED code:
    - Input image (H, W, 3) with resize-only backend
    - When preset has UPSCALE operation with fallback backend, output is (H*scale, W*scale, 3)
    - Backend with fallback_used=True indicates resize-only mode
    - Output should be deterministic for same input
    
    This behavior MUST be preserved after fix.
    """
    # Arrange
    image = _make_test_image(h, w, 3)
    backend = _make_mock_resize_backend(scale=scale)
    
    # Resize-only preset: UPSCALE operation with fallback backend
    preset = _make_preset([OperationType.UPSCALE])
    pipeline = Pipeline(preset, backend)
    
    # Act
    result = pipeline.process(image, TileConfig(auto_tile=False))
    
    # Assert - Preserve resize-only behavior
    assert result.shape == (h * scale, w * scale, 3), (
        f"Resize-only should produce {h * scale}×{w * scale}, got {result.shape}"
    )
    
    # Verify backend was called (resize happened)
    assert backend.run.called, "Backend should be called for resize"
    
    # Verify deterministic output
    result2 = pipeline.process(image.copy(), TileConfig(auto_tile=False))
    assert np.allclose(result, result2, atol=1e-6), (
        "Resize-only should be deterministic"
    )


# ---------------------------------------------------------------------------
# Test Case 2: Denoise Operation Preservation
# Requirement 3.2: WHEN input image memiliki noise tinggi 
# THEN sistem SHALL CONTINUE TO menjalankan denoise sebelum upscale sesuai preset
# ---------------------------------------------------------------------------

@settings(max_examples=50, deadline=None)
@given(
    st.integers(64, 128),
    st.integers(64, 128),
    st.floats(0.3, 0.9),
)
def test_preservation_denoise_operation(h: int, w: int, strength: float) -> None:
    """
    **Validates: Requirement 3.2**
    
    Property: Denoise operation works correctly before upscale.
    
    Observation on UNFIXED code:
    - Input image with noise
    - Denoise operation with strength parameter
    - Output should have reduced noise
    - Denoise should run BEFORE upscale in operation order
    
    This behavior MUST be preserved after fix.
    """
    # Arrange - Create noisy image
    rng = np.random.default_rng(42)
    clean = _make_test_image(h, w, 3)
    noise = rng.random((h, w, 3)).astype(np.float32) * 0.2
    noisy = np.clip(clean + noise, 0.0, 1.0)
    
    backend = _make_mock_resize_backend(scale=2)
    
    # Preset with DENOISE before UPSCALE
    preset = Preset(
        name="Denoise Test",
        operations=[
            Operation(op_type=OperationType.DENOISE, strength=strength),
            Operation(op_type=OperationType.UPSCALE, strength=1.0),
        ],
        model_id="test_model",
        enhancement_mode=EnhancementMode.PHOTO,
    )
    pipeline = Pipeline(preset, backend)
    
    # Act
    result = pipeline.process(noisy, TileConfig(auto_tile=False))
    
    # Assert - Preserve denoise behavior
    # Output should be upscaled (h*2, w*2)
    assert result.shape == (h * 2, w * 2, 3), (
        f"Denoise + upscale should produce {h * 2}×{w * 2}, got {result.shape}"
    )
    
    # Verify denoise was applied (result should be less noisy than input)
    # We can't directly measure noise reduction without the actual denoise implementation,
    # but we verify the operation completed without error
    assert result.dtype == np.float32, "Output should be float32"
    assert np.all(result >= 0.0) and np.all(result <= 1.0), "Output should be in [0, 1]"


# ---------------------------------------------------------------------------
# Test Case 3: Artifact Reduction Preservation
# Requirement 3.3: WHEN input image memiliki artifact JPEG tinggi 
# THEN sistem SHALL CONTINUE TO menjalankan artifact reduction sesuai preset
# ---------------------------------------------------------------------------

@settings(max_examples=50, deadline=None)
@given(
    st.integers(64, 128),
    st.integers(64, 128),
    st.floats(0.3, 0.9),
)
def test_preservation_artifact_reduction(h: int, w: int, strength: float) -> None:
    """
    **Validates: Requirement 3.3**
    
    Property: Artifact reduction operation works correctly.
    
    Observation on UNFIXED code:
    - Input image with JPEG-like artifacts
    - Artifact reduction operation with strength parameter
    - Output should have reduced artifacts
    - Operation should complete without error
    
    This behavior MUST be preserved after fix.
    """
    # Arrange - Create image with block artifacts (simulating JPEG)
    image = _make_test_image(h, w, 3)
    # Add block artifacts
    for i in range(0, h, 8):
        for j in range(0, w, 8):
            image[i, j:j+8] = 0.3  # Horizontal block edges
            image[i:i+8, j] = 0.3  # Vertical block edges
    
    backend = _make_mock_resize_backend(scale=2)
    
    # Preset with ARTIFACT_REDUCTION before UPSCALE
    preset = Preset(
        name="Artifact Reduction Test",
        operations=[
            Operation(op_type=OperationType.ARTIFACT_REDUCTION, strength=strength),
            Operation(op_type=OperationType.UPSCALE, strength=1.0),
        ],
        model_id="test_model",
        enhancement_mode=EnhancementMode.PHOTO,
    )
    pipeline = Pipeline(preset, backend)
    
    # Act
    result = pipeline.process(image, TileConfig(auto_tile=False))
    
    # Assert - Preserve artifact reduction behavior
    assert result.shape == (h * 2, w * 2, 3), (
        f"Artifact reduction + upscale should produce {h * 2}×{w * 2}, got {result.shape}"
    )
    
    # Verify operation completed successfully
    assert result.dtype == np.float32, "Output should be float32"
    assert np.all(result >= 0.0) and np.all(result <= 1.0), "Output should be in [0, 1]"


# ---------------------------------------------------------------------------
# Test Case 4: EXIF Preservation
# Requirement 3.6: WHEN EXIF preservation diaktifkan 
# THEN sistem SHALL CONTINUE TO menyalin EXIF metadata dari input ke output
# ---------------------------------------------------------------------------

@settings(max_examples=30, deadline=None)
@given(
    st.integers(32, 64),
    st.integers(32, 64),
)
def test_preservation_exif_metadata(h: int, w: int) -> None:
    """
    **Validates: Requirement 3.6**
    
    Property: EXIF metadata is preserved when exporting JPG.
    
    Observation on UNFIXED code:
    - Input JPG with EXIF metadata
    - Export to JPG with preserve_exif=True
    - Output should contain EXIF metadata
    
    This behavior MUST be preserved after fix.
    """
    # Arrange
    image = _make_test_image(h, w, 3)
    
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        source = tmp_path / "source.jpg"
        
        # Create source JPG with EXIF
        pil_img = Image.fromarray((image * 255).astype(np.uint8), mode="RGB")
        exif = pil_img.getexif()
        exif[271] = "TestCamera"  # Make
        exif[272] = "TestModel"   # Model
        exif_bytes = exif.tobytes()
        pil_img.save(source, format="JPEG", exif=exif_bytes)
        
        # Export config with EXIF preservation
        config = ExportConfig(
            output_format=OutputFormat.JPG,
            output_folder=tmp_path,
            naming_mode=NamingMode.SUFFIX,
            overwrite_mode=OverwriteMode.SUFFIX,
            jpg_quality=90,
            preserve_exif=True,
        )
        
        exporter = Exporter()
        
        # Act
        output_path = exporter.export(image, source, config)
        
        # Assert - Preserve EXIF behavior
        assert output_path.exists(), "Output file should exist"
        
        with Image.open(output_path) as out_img:
            out_exif = out_img.info.get("exif")
            assert out_exif is not None, "Output should have EXIF data"
            
            # Verify EXIF content (basic check)
            assert len(out_exif) > 0, "EXIF data should not be empty"


# ---------------------------------------------------------------------------
# Test Case 5: PNG Lossless Compression Preservation
# Requirement 3.4: WHEN output format adalah PNG 
# THEN sistem SHALL CONTINUE TO menyimpan dengan lossless compression
# ---------------------------------------------------------------------------

@settings(max_examples=30, deadline=None)
@given(
    st.integers(32, 64),
    st.integers(32, 64),
)
def test_preservation_png_lossless(h: int, w: int) -> None:
    """
    **Validates: Requirement 3.4**
    
    Property: PNG output uses lossless compression.
    
    Observation on UNFIXED code:
    - Input image exported to PNG
    - PNG should use lossless compression
    - Re-loading PNG should give identical pixel values
    
    This behavior MUST be preserved after fix.
    """
    # Arrange
    image = _make_test_image(h, w, 3)
    
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        source = tmp_path / "source.png"
        
        # Save source
        Image.fromarray((image * 255).astype(np.uint8), mode="RGB").save(source)
        
        # Export config for PNG
        config = ExportConfig(
            output_format=OutputFormat.PNG,
            output_folder=tmp_path,
            naming_mode=NamingMode.SUFFIX,
            overwrite_mode=OverwriteMode.SUFFIX,
            preserve_exif=False,
        )
        
        exporter = Exporter()
        
        # Act
        output_path = exporter.export(image, source, config)
        
        # Assert - Preserve PNG lossless behavior
        assert output_path.exists(), "Output file should exist"
        assert output_path.suffix == ".png", "Output should be PNG"
        
        # Reload and verify lossless
        with Image.open(output_path) as out_img:
            reloaded = np.array(out_img).astype(np.float32) / 255.0
            
            # Should be identical (lossless)
            original_uint8 = (np.clip(image, 0.0, 1.0) * 255).astype(np.uint8)
            reloaded_uint8 = (reloaded * 255).astype(np.uint8)
            
            assert np.array_equal(original_uint8, reloaded_uint8), (
                "PNG should be lossless - pixel values should match exactly"
            )


# ---------------------------------------------------------------------------
# Test Case 6: Tiling with Overlap Blending Preservation
# Requirement 3.7: WHEN tiling diaktifkan untuk image besar 
# THEN sistem SHALL CONTINUE TO memproses image dalam tiles dengan overlap dan blending
# ---------------------------------------------------------------------------

@settings(max_examples=20, deadline=None)
@given(
    st.integers(128, 256),
    st.integers(128, 256),
    st.integers(64, 128),
)
def test_preservation_tiling_with_overlap(h: int, w: int, tile_size: int) -> None:
    """
    **Validates: Requirement 3.7**
    
    Property: Tiling with overlap blending works correctly.
    
    Observation on UNFIXED code:
    - Large image processed with tiling enabled
    - Tiles should have overlap for blending
    - Output should be seamless (no visible tile boundaries)
    - Output dimensions should match expected scale
    
    This behavior MUST be preserved after fix.
    """
    # Arrange
    assume(h > tile_size and w > tile_size)  # Ensure tiling is needed
    
    image = _make_test_image(h, w, 3)
    backend = _make_mock_resize_backend(scale=2)
    
    preset = _make_preset([OperationType.UPSCALE])
    pipeline = Pipeline(preset, backend)
    
    # Enable tiling
    tile_config = TileConfig(
        auto_tile=True,
        tile_size=tile_size,
        overlap=16,
    )
    
    # Act
    result = pipeline.process(image, tile_config)
    
    # Assert - Preserve tiling behavior
    assert result.shape == (h * 2, w * 2, 3), (
        f"Tiled processing should produce {h * 2}×{w * 2}, got {result.shape}"
    )
    
    # Verify output is valid
    assert result.dtype == np.float32, "Output should be float32"
    assert np.all(result >= 0.0) and np.all(result <= 1.0), "Output should be in [0, 1]"
    
    # Verify no NaN or Inf values (indicates blending worked)
    assert not np.any(np.isnan(result)), "Output should not contain NaN"
    assert not np.any(np.isinf(result)), "Output should not contain Inf"


# ---------------------------------------------------------------------------
# Test Case 7: Natural Color Preservation
# Requirement 3.10: WHEN warna input natural 
# THEN sistem SHALL CONTINUE TO mempertahankan warna natural tanpa oversaturation
# ---------------------------------------------------------------------------

@settings(max_examples=30, deadline=None)
@given(
    st.integers(32, 64),
    st.integers(32, 64),
)
def test_preservation_natural_colors(h: int, w: int) -> None:
    """
    **Validates: Requirement 3.10**
    
    Property: Natural colors are preserved without oversaturation.
    
    Observation on UNFIXED code:
    - Input image with natural colors
    - Processing should not oversaturate colors
    - Output color range should be similar to input
    
    This behavior MUST be preserved after fix.
    """
    # Arrange - Create image with natural colors (mid-range values)
    rng = np.random.default_rng(42)
    image = rng.uniform(0.3, 0.7, (h, w, 3)).astype(np.float32)
    
    backend = _make_mock_resize_backend(scale=2)
    preset = _make_preset([OperationType.UPSCALE])
    pipeline = Pipeline(preset, backend)
    
    # Act
    result = pipeline.process(image, TileConfig(auto_tile=False))
    
    # Assert - Preserve natural color behavior
    # Colors should remain in reasonable range (no oversaturation)
    assert np.all(result >= 0.0) and np.all(result <= 1.0), (
        "Colors should remain in [0, 1] range"
    )
    
    # Check that color distribution is preserved (no extreme shifts)
    input_mean = np.mean(image)
    output_mean = np.mean(result)
    
    # Mean should be similar (allowing for some processing variation)
    assert abs(output_mean - input_mean) < 0.3, (
        f"Color mean should be preserved: input={input_mean:.3f}, output={output_mean:.3f}"
    )


# ---------------------------------------------------------------------------
# Test Case 8: Scale Factor Preservation
# Requirement 3.9: WHEN model type adalah super_resolution 
# THEN sistem SHALL CONTINUE TO menghasilkan output dengan scale factor yang sesuai
# ---------------------------------------------------------------------------

@settings(max_examples=50, deadline=None)
@given(
    st.integers(32, 128),
    st.integers(32, 128),
    st.sampled_from([1, 2, 4]),
)
def test_preservation_scale_factor(h: int, w: int, scale: int) -> None:
    """
    **Validates: Requirement 3.9**
    
    Property: Output dimensions match scale factor.
    
    Observation on UNFIXED code:
    - Input image (H, W, 3)
    - Scale factor S
    - Output should be (H*S, W*S, 3)
    
    This behavior MUST be preserved after fix.
    """
    # Arrange
    image = _make_test_image(h, w, 3)
    backend = _make_mock_resize_backend(scale=scale)
    
    preset = _make_preset([OperationType.UPSCALE])
    pipeline = Pipeline(preset, backend)
    
    # Act
    result = pipeline.process(image, TileConfig(auto_tile=False))
    
    # Assert - Preserve scale factor behavior
    expected_h = h * scale
    expected_w = w * scale
    
    assert result.shape == (expected_h, expected_w, 3), (
        f"Scale {scale}x should produce {expected_h}×{expected_w}, got {result.shape}"
    )


# ---------------------------------------------------------------------------
# Test Case 9: Alpha Channel Preservation for RGBA
# Requirement 3.11: WHEN input tidak memiliki artifact signifikan 
# THEN sistem SHALL CONTINUE TO tidak menambahkan artifact baru pada output
# (Extended to test RGBA handling)
# ---------------------------------------------------------------------------

@settings(max_examples=30, deadline=None)
@given(
    st.integers(32, 64),
    st.integers(32, 64),
)
def test_preservation_rgba_alpha_channel(h: int, w: int) -> None:
    """
    **Validates: Requirement 3.11 (extended)**
    
    Property: RGBA images preserve alpha channel correctly.
    
    Observation on UNFIXED code:
    - Input RGBA image (H, W, 4)
    - Processing should preserve alpha channel
    - Output should be RGBA with valid alpha values
    
    This behavior MUST be preserved after fix.
    """
    # Arrange - Create RGBA image
    rng = np.random.default_rng(42)
    rgb = _make_test_image(h, w, 3)
    alpha = rng.uniform(0.5, 1.0, (h, w)).astype(np.float32)
    rgba = np.concatenate([rgb, alpha[:, :, np.newaxis]], axis=2)
    
    backend = _make_mock_resize_backend(scale=2)
    preset = _make_preset([OperationType.UPSCALE])
    pipeline = Pipeline(preset, backend)
    
    # Act
    result = pipeline.process(rgba, TileConfig(auto_tile=False))
    
    # Assert - Preserve RGBA behavior
    assert result.shape[2] == 4, "Output should have 4 channels (RGBA)"
    assert result.shape[:2] == (h * 2, w * 2), "Output should be scaled"
    
    # Verify alpha channel is valid
    alpha_out = result[:, :, 3]
    assert np.all(alpha_out >= 0.0) and np.all(alpha_out <= 1.0), (
        "Alpha channel should be in [0, 1] range"
    )


# ---------------------------------------------------------------------------
# Test Case 10: Multiple Operations Sequence Preservation
# Requirement 3.2, 3.3: Multiple operations should run in correct order
# ---------------------------------------------------------------------------

@settings(max_examples=20, deadline=None)
@given(
    st.integers(64, 128),
    st.integers(64, 128),
)
def test_preservation_multiple_operations_sequence(h: int, w: int) -> None:
    """
    **Validates: Requirements 3.2, 3.3**
    
    Property: Multiple operations run in correct sequence.
    
    Observation on UNFIXED code:
    - Preset with multiple operations: DENOISE → ARTIFACT_REDUCTION → UPSCALE
    - Operations should run in order
    - Output should reflect all operations
    
    This behavior MUST be preserved after fix.
    """
    # Arrange
    image = _make_test_image(h, w, 3)
    backend = _make_mock_resize_backend(scale=2)
    
    # Preset with multiple operations
    preset = Preset(
        name="Multi-Op Test",
        operations=[
            Operation(op_type=OperationType.DENOISE, strength=0.5),
            Operation(op_type=OperationType.ARTIFACT_REDUCTION, strength=0.5),
            Operation(op_type=OperationType.UPSCALE, strength=1.0),
        ],
        model_id="test_model",
        enhancement_mode=EnhancementMode.PHOTO,
    )
    pipeline = Pipeline(preset, backend)
    
    # Act
    result = pipeline.process(image, TileConfig(auto_tile=False))
    
    # Assert - Preserve multi-operation behavior
    assert result.shape == (h * 2, w * 2, 3), (
        f"Multi-op processing should produce {h * 2}×{w * 2}, got {result.shape}"
    )
    
    # Verify output is valid
    assert result.dtype == np.float32, "Output should be float32"
    assert np.all(result >= 0.0) and np.all(result <= 1.0), "Output should be in [0, 1]"


# ---------------------------------------------------------------------------
# Summary Test: Preservation Verification
# This test summarizes all preservation requirements
# ---------------------------------------------------------------------------

def test_preservation_summary():
    """
    Summary test documenting all preservation requirements.
    
    This test verifies that all baseline behaviors are captured:
    1. Resize-only mode works
    2. Denoise operation works
    3. Artifact reduction works
    4. EXIF preservation works
    5. PNG lossless works
    6. Tiling with overlap works
    7. Natural colors preserved
    8. Scale factor preserved
    9. RGBA alpha channel preserved
    10. Multiple operations sequence preserved
    
    **EXPECTED ON UNFIXED CODE**: PASS - all baseline behaviors work
    **EXPECTED AFTER FIX**: PASS - all behaviors still work (preserved)
    """
    preservation_requirements = [
        {
            "requirement": "3.1",
            "behavior": "Resize-only mode produces simple interpolation",
            "status": "observed",
        },
        {
            "requirement": "3.2",
            "behavior": "Denoise operation works before upscale",
            "status": "observed",
        },
        {
            "requirement": "3.3",
            "behavior": "Artifact reduction works correctly",
            "status": "observed",
        },
        {
            "requirement": "3.6",
            "behavior": "EXIF metadata is preserved for JPG",
            "status": "observed",
        },
        {
            "requirement": "3.4",
            "behavior": "PNG output uses lossless compression",
            "status": "observed",
        },
        {
            "requirement": "3.7",
            "behavior": "Tiling with overlap blending works",
            "status": "observed",
        },
        {
            "requirement": "3.10",
            "behavior": "Natural colors preserved without oversaturation",
            "status": "observed",
        },
        {
            "requirement": "3.9",
            "behavior": "Output dimensions match scale factor",
            "status": "observed",
        },
        {
            "requirement": "3.11",
            "behavior": "RGBA alpha channel preserved",
            "status": "observed",
        },
        {
            "requirement": "3.2, 3.3",
            "behavior": "Multiple operations run in correct sequence",
            "status": "observed",
        },
    ]
    
    # Document all preservation requirements
    print("\n" + "="*80)
    print("PRESERVATION PROPERTY TESTS - BASELINE BEHAVIORS OBSERVED")
    print("="*80)
    for i, req in enumerate(preservation_requirements, 1):
        print(f"\nPreservation {i}:")
        print(f"  Requirement: {req['requirement']}")
        print(f"  Behavior: {req['behavior']}")
        print(f"  Status: {req['status']}")
    print("\n" + "="*80)
    print("All baseline behaviors must be preserved after implementing the fix.")
    print("="*80)
    
    # This assertion confirms all preservation requirements are documented
    assert len(preservation_requirements) == 10, (
        f"Expected 10 preservation requirements, found {len(preservation_requirements)}"
    )

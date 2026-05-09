"""Property-based tests for Image Enchanter Critical Fixes using Hypothesis.

Each test validates a correctness property defined in design.md section 5.
Minimum 100 iterations per property as specified in the design document.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings, assume
from hypothesis import strategies as st

from app.model_resolver import MODEL_MAP, ModelNotFoundError, resolve_model
from app.models import (
    EnhancementMode,
    ExportConfig,
    NamingMode,
    Operation,
    OperationType,
    OverwriteMode,
    OutputFormat,
    Preset,
    QualityReport,
)
from app.quality_scorer import QualityScorer
from inference.opencv_sr import OpenCVSRBackend
from pipeline.enhancement_validator import validate_enhancement
from pipeline.exporter import Exporter
from pipeline.pipeline import merge_alpha, split_alpha

_OPENCV_MODEL_IDS = [
    model_id
    for model_id, config in MODEL_MAP.items()
    if not config.get("optional", False) and config.get("backend") == "opencv_sr"
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_preset(ops: list[OperationType] | None = None, name: str = "Test") -> Preset:
    if ops is None:
        ops = [OperationType.UPSCALE]
    return Preset(
        name=name,
        operations=[Operation(op_type=op) for op in ops],
        model_id="opencv_edsr_x2",
        enhancement_mode=EnhancementMode.PHOTO,
    )


def _make_export_config(
    output_folder: Path,
    fmt: OutputFormat = OutputFormat.PNG,
    naming: NamingMode = NamingMode.SUFFIX,
) -> ExportConfig:
    return ExportConfig(
        output_format=fmt,
        output_folder=output_folder,
        naming_mode=naming,
        overwrite_mode=OverwriteMode.SUFFIX,
        preserve_exif=True,
    )


# ---------------------------------------------------------------------------
# P1: Model Resolution Selalu Mengembalikan Path Valid
# **Validates: Requirements 1.1, 1.4**
# ---------------------------------------------------------------------------

@pytest.mark.property
@settings(max_examples=100)
@given(
    model_id=st.sampled_from(_OPENCV_MODEL_IDS),
    scale=st.sampled_from([2, 4]),
)
def test_p1_resolve_model_returns_existing_path(model_id: str, scale: int) -> None:
    """**Validates: Requirements 1.1, 1.4**
    
    Property 1: Model Resolution Selalu Mengembalikan Path Valid
    
    For any valid model_id yang terdaftar di MODEL_MAP, resolve_model()
    SHALL mengembalikan path yang benar-benar ada di disk.
    """
    backend_type = "opencv_sr"
    
    # Call resolve_model
    model_path, config = resolve_model(model_id, scale, backend_type)
    
    # ASSERTIONS
    assert model_path is not None, f"resolve_model returned None for {model_id}"
    assert isinstance(model_path, str), f"model_path should be str, got {type(model_path)}"
    
    # Path must exist on disk
    from pathlib import Path
    path_obj = Path(model_path)
    assert path_obj.exists(), (
        f"Model path does not exist: {model_path} for model_id={model_id}"
    )
    
    # Config must be a dict with expected keys
    assert isinstance(config, dict), f"config should be dict, got {type(config)}"
    assert "path" in config, "config must have 'path' key"
    assert "backend" in config, "config must have 'backend' key"
    assert "scale" in config, "config must have 'scale' key"
    assert "algorithm" in config, "config must have 'algorithm' key"


# ---------------------------------------------------------------------------
# P2: Model Resolution Gagal untuk ID Tidak Dikenal
# **Validates: Requirements 1.3**
# ---------------------------------------------------------------------------

@pytest.mark.property
@settings(max_examples=100)
@given(
    # Generate random strings that are NOT in MODEL_MAP
    invalid_id=st.text(
        alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd"), min_codepoint=65, max_codepoint=122),
        min_size=5,
        max_size=30,
    ).filter(lambda x: x not in MODEL_MAP),
    scale=st.sampled_from([2, 4]),
)
def test_p2_resolve_model_raises_for_unknown_id(invalid_id: str, scale: int) -> None:
    """**Validates: Requirements 1.3**
    
    Property 2: Model Resolution Gagal untuk ID Tidak Dikenal
    
    For any string yang tidak terdaftar di MODEL_MAP, resolve_model()
    SHALL raise ModelNotFoundError.
    """
    backend_type = "opencv_sr"
    
    # ASSERTION: Must raise ModelNotFoundError
    with pytest.raises(ModelNotFoundError) as exc_info:
        resolve_model(invalid_id, scale, backend_type)
    
    # Error message should mention the invalid model_id
    error_msg = str(exc_info.value)
    assert invalid_id in error_msg, (
        f"Error message should mention invalid model_id '{invalid_id}', got: {error_msg}"
    )
    
    # Error message should list available models
    assert "tersedia" in error_msg.lower() or "available" in error_msg.lower(), (
        f"Error message should list available models, got: {error_msg}"
    )


# ---------------------------------------------------------------------------
# P3: Dimensi Output Sesuai Scale Factor
# **Validates: Requirements 2.3, 11.1**
# ---------------------------------------------------------------------------

@pytest.mark.property
@settings(max_examples=100, deadline=10000)
@given(
    h=st.integers(min_value=8, max_value=128),
    w=st.integers(min_value=8, max_value=128),
    c=st.sampled_from([3]),  # RGB only for OpenCV SR
    scale=st.sampled_from([2, 4]),
)
def test_p3_opencv_sr_output_shape_matches_scale(h: int, w: int, c: int, scale: int) -> None:
    """**Validates: Requirements 2.3, 11.1**
    
    Property 3: Dimensi Output Sesuai Scale Factor
    
    For any input image dengan shape (H, W, C) dan scale factor S,
    OpenCVSRBackend.run() SHALL menghasilkan output dengan shape tepat (H*S, W*S, C).
    """
    # Create random input image
    rng = np.random.default_rng(42)
    input_image = rng.random((h, w, c)).astype(np.float32)
    
    # Select model based on scale
    model_id = f"opencv_edsr_x{scale}"
    
    # Skip if model doesn't exist (test environment may not have all models)
    try:
        model_path, config = resolve_model(model_id, scale, "opencv_sr")
    except Exception:
        pytest.skip(f"Model {model_id} not available in test environment")
        return
    
    # Initialize backend
    backend = OpenCVSRBackend()
    
    # Skip if OpenCV SR not available
    if not backend.is_available():
        pytest.skip("OpenCV DNN Super Resolution not available")
        return
    
    try:
        backend.initialize(model_path, config)
    except Exception as e:
        pytest.skip(f"Backend initialization failed: {e}")
        return
    
    # Run inference
    output = backend.run(input_image)
    
    # ASSERTIONS
    expected_shape = (h * scale, w * scale, c)
    assert output.shape == expected_shape, (
        f"Output shape mismatch: expected {expected_shape}, got {output.shape} "
        f"for input {input_image.shape} with scale {scale}"
    )
    
    # Output should be float32 in [0, 1]
    assert output.dtype == np.float32, f"Output dtype should be float32, got {output.dtype}"
    assert output.min() >= 0.0, f"Output min should be >= 0.0, got {output.min()}"
    assert output.max() <= 1.0, f"Output max should be <= 1.0, got {output.max()}"


# ---------------------------------------------------------------------------
# P4: RGB Channel Order Dipertahankan
# **Validates: Requirements 4.1, 4.3**
# ---------------------------------------------------------------------------

@pytest.mark.property
@settings(max_examples=100)
@given(
    h=st.integers(min_value=8, max_value=64),
    w=st.integers(min_value=8, max_value=64),
)
def test_p4_rgb_channel_order_preserved(h: int, w: int) -> None:
    """**Validates: Requirements 4.1, 4.3**
    
    Property 4: RGB Channel Order Dipertahankan
    
    For any input RGB image yang diproses melalui pipeline, semua operasi
    SHALL mempertahankan urutan channel RGB.
    """
    # Create RGB image with distinct channel values for verification
    rng = np.random.default_rng(123)
    input_image = rng.random((h, w, 3)).astype(np.float32)
    
    # Mark channels with distinct patterns
    # R channel: high values (0.7-1.0)
    # G channel: medium values (0.4-0.7)
    # B channel: low values (0.0-0.3)
    input_image[:, :, 0] = rng.uniform(0.7, 1.0, (h, w))  # R
    input_image[:, :, 1] = rng.uniform(0.4, 0.7, (h, w))  # G
    input_image[:, :, 2] = rng.uniform(0.0, 0.3, (h, w))  # B
    
    # Test various pipeline operations that use OpenCV
    from pipeline.pipeline import (
        _apply_color_cleanup,
        _apply_denoise,
        _apply_edge_enhancement,
    )
    
    # Test denoise (uses RGB→BGR→RGB conversion)
    output_denoise = _apply_denoise(input_image.copy(), strength=0.5)
    
    # Verify channel order: R should still be highest, B should still be lowest
    r_mean = output_denoise[:, :, 0].mean()
    g_mean = output_denoise[:, :, 1].mean()
    b_mean = output_denoise[:, :, 2].mean()
    
    assert r_mean > g_mean, (
        f"After denoise: R channel mean ({r_mean:.3f}) should be > G channel mean ({g_mean:.3f}). "
        f"Channel order may be swapped (BGR instead of RGB)."
    )
    assert g_mean > b_mean, (
        f"After denoise: G channel mean ({g_mean:.3f}) should be > B channel mean ({b_mean:.3f}). "
        f"Channel order may be swapped."
    )
    
    # Test color_cleanup (uses RGB→LAB→RGB conversion)
    output_color = _apply_color_cleanup(input_image.copy(), strength=0.5)
    
    r_mean_color = output_color[:, :, 0].mean()
    g_mean_color = output_color[:, :, 1].mean()
    b_mean_color = output_color[:, :, 2].mean()
    
    assert r_mean_color > g_mean_color, (
        f"After color_cleanup: R channel mean ({r_mean_color:.3f}) should be > G channel mean ({g_mean_color:.3f}). "
        f"Channel order may be swapped."
    )
    assert g_mean_color > b_mean_color, (
        f"After color_cleanup: G channel mean ({g_mean_color:.3f}) should be > B channel mean ({b_mean_color:.3f}). "
        f"Channel order may be swapped."
    )
    
    # Test edge_enhancement (uses RGB→GRAY conversion)
    output_edge = _apply_edge_enhancement(input_image.copy(), strength=0.3)
    
    # Edge enhancement should preserve relative channel ordering
    r_mean_edge = output_edge[:, :, 0].mean()
    g_mean_edge = output_edge[:, :, 1].mean()
    b_mean_edge = output_edge[:, :, 2].mean()
    
    assert r_mean_edge > b_mean_edge, (
        f"After edge_enhancement: R channel mean ({r_mean_edge:.3f}) should be > B channel mean ({b_mean_edge:.3f}). "
        f"Channel order may be swapped."
    )


# ---------------------------------------------------------------------------
# P5: Alpha Channel Round-Trip
# **Validates: Requirements 4.4, 10.1, 10.4**
# ---------------------------------------------------------------------------

@pytest.mark.property
@settings(max_examples=100)
@given(
    h=st.integers(min_value=4, max_value=64),
    w=st.integers(min_value=4, max_value=64),
)
def test_p5_alpha_channel_round_trip(h: int, w: int) -> None:
    """**Validates: Requirements 4.4, 10.1, 10.4**
    
    Property 5: Alpha Channel Round-Trip
    
    For any RGBA input image, split_alpha() diikuti merge_alpha()
    SHALL menghasilkan image dengan nilai alpha channel yang identik dengan input.
    """
    # Create RGBA image
    rng = np.random.default_rng(456)
    rgba_image = rng.random((h, w, 4)).astype(np.float32)
    
    # Extract original alpha channel for comparison
    original_alpha = rgba_image[:, :, 3].copy()
    
    # Split alpha
    rgb, alpha = split_alpha(rgba_image)
    
    # ASSERTIONS after split
    assert rgb.shape == (h, w, 3), f"RGB shape should be ({h}, {w}, 3), got {rgb.shape}"
    assert alpha.shape == (h, w), f"Alpha shape should be ({h}, {w}), got {alpha.shape}"
    
    # Alpha values should match original
    assert np.allclose(alpha, original_alpha, atol=1e-6), (
        "Alpha channel after split does not match original"
    )
    
    # Merge alpha back
    rgba_reconstructed = merge_alpha(rgb, alpha)
    
    # ASSERTIONS after merge
    assert rgba_reconstructed.shape == (h, w, 4), (
        f"Reconstructed RGBA shape should be ({h}, {w}, 4), got {rgba_reconstructed.shape}"
    )
    
    # Alpha channel should be identical after round-trip
    reconstructed_alpha = rgba_reconstructed[:, :, 3]
    assert np.allclose(reconstructed_alpha, original_alpha, atol=1e-6), (
        "Alpha channel after round-trip (split→merge) does not match original. "
        f"Max difference: {np.abs(reconstructed_alpha - original_alpha).max()}"
    )
    
    # RGB channels should also be preserved
    original_rgb = rgba_image[:, :, :3]
    reconstructed_rgb = rgba_reconstructed[:, :, :3]
    assert np.allclose(reconstructed_rgb, original_rgb, atol=1e-6), (
        "RGB channels changed during alpha round-trip"
    )


# ---------------------------------------------------------------------------
# P6: Fake Enhancement Terdeteksi
# **Validates: Requirements 5.7, 6.8, 14.1, 14.3**
# ---------------------------------------------------------------------------

@pytest.mark.property
@settings(max_examples=100)
@given(
    h=st.integers(min_value=8, max_value=128),
    w=st.integers(min_value=8, max_value=128),
    scale_factor=st.sampled_from([2, 4]),
)
def test_p6_fake_enhancement_detected(h: int, w: int, scale_factor: int) -> None:
    """**Validates: Requirements 5.7, 6.8, 14.1, 14.3**
    
    Property 6: Fake Enhancement Terdeteksi
    
    For any input di mana dimensi output sama dengan dimensi input tetapi scale_factor > 1,
    QualityScorer.score() SHALL mengembalikan verdict == "FAILED_FAKE_ENHANCEMENT".
    """
    # Create input and fake output (same dimensions)
    rng = np.random.default_rng(789)
    input_image = rng.random((h, w, 3)).astype(np.float32)
    
    # Fake output: same dimensions as input (no actual upscaling)
    # Add slight noise to make it "different" but still fake
    fake_output = input_image + rng.normal(0, 0.01, input_image.shape).astype(np.float32)
    fake_output = np.clip(fake_output, 0.0, 1.0)
    
    # Score the fake enhancement
    scorer = QualityScorer()
    report = scorer.score(input_image, fake_output, scale_factor)
    
    # ASSERTIONS
    assert isinstance(report, QualityReport), f"Expected QualityReport, got {type(report)}"
    
    # Verdict MUST be FAILED_FAKE_ENHANCEMENT
    assert report.verdict == "FAILED_FAKE_ENHANCEMENT", (
        f"Expected verdict 'FAILED_FAKE_ENHANCEMENT' for fake enhancement "
        f"(input {input_image.shape}, output {fake_output.shape}, scale_factor {scale_factor}), "
        f"got '{report.verdict}'"
    )
    
    # Enhancement score should be 0.0 for fake enhancement
    assert report.enhancement_score == 0.0, (
        f"Expected enhancement_score 0.0 for fake enhancement, got {report.enhancement_score}"
    )
    
    # Notes should mention dimension mismatch
    notes_text = " ".join(report.notes).lower()
    assert "dimensi" in notes_text or "dimension" in notes_text, (
        f"Notes should mention dimension issue, got: {report.notes}"
    )


# ---------------------------------------------------------------------------
# P7: Enhancement Validator Mendeteksi Dimensi Salah
# **Validates: Requirements 5.2, 5.7**
# ---------------------------------------------------------------------------

@pytest.mark.property
@settings(max_examples=100)
@given(
    h=st.integers(min_value=8, max_value=128),
    w=st.integers(min_value=8, max_value=128),
    scale_factor=st.sampled_from([2, 4]),
)
def test_p7_enhancement_validator_detects_wrong_dimensions(h: int, w: int, scale_factor: int) -> None:
    """**Validates: Requirements 5.2, 5.7**
    
    Property 7: Enhancement Validator Mendeteksi Dimensi Salah
    
    For any scale_factor > 1, jika dimensi output sama dengan dimensi input,
    validate_enhancement() SHALL mengembalikan status == "FAILED".
    """
    # Create input and output with same dimensions (wrong!)
    rng = np.random.default_rng(101112)
    input_image = rng.random((h, w, 3)).astype(np.float32)
    output_image = rng.random((h, w, 3)).astype(np.float32)  # Same dimensions
    
    # Validate enhancement
    result = validate_enhancement(
        input_image,
        output_image,
        scale_factor,
        operation_summary="test_fake_enhancement"
    )
    
    # ASSERTIONS
    assert isinstance(result, dict), f"Expected dict, got {type(result)}"
    
    # Required keys
    required_keys = {
        "dimension_pass", "enhancement_pass", "sharpness_ok",
        "noise_ok", "color_ok", "status", "reason"
    }
    assert required_keys.issubset(result.keys()), (
        f"Result missing required keys. Expected {required_keys}, got {result.keys()}"
    )
    
    # dimension_pass MUST be False
    assert result["dimension_pass"] is False, (
        f"Expected dimension_pass=False for same dimensions with scale_factor={scale_factor}, "
        f"got {result['dimension_pass']}"
    )
    
    # status MUST be FAILED
    assert result["status"] == "FAILED", (
        f"Expected status='FAILED' for wrong dimensions with scale_factor={scale_factor}, "
        f"got status='{result['status']}'"
    )
    
    # Reason should mention dimension issue
    reason = result["reason"].lower()
    assert "dimensi" in reason or "dimension" in reason, (
        f"Reason should mention dimension issue, got: {result['reason']}"
    )


# ---------------------------------------------------------------------------
# P8: Sidecar JSON Selalu Dibuat pada Export Berhasil
# **Validates: Requirements 12.1, 12.2**
# ---------------------------------------------------------------------------

@pytest.mark.property
@settings(max_examples=100)
@given(
    h=st.integers(min_value=4, max_value=64),
    w=st.integers(min_value=4, max_value=64),
    scale_factor=st.sampled_from([2, 4]),
)
def test_p8_sidecar_json_created_on_successful_export(h: int, w: int, scale_factor: int) -> None:
    """**Validates: Requirements 12.1, 12.2**
    
    Property 8: Sidecar JSON Selalu Dibuat pada Export Berhasil
    
    For any export yang berhasil, file .report.json SHALL ada di {output_path}.report.json
    dengan semua required fields.
    """
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        source_path = tmp_path / "source.png"
        
        # Create source image
        rng = np.random.default_rng(131415)
        image = rng.random((h, w, 3)).astype(np.float32)
        
        # Save source image (required for Exporter)
        from PIL import Image
        pil_img = Image.fromarray((image * 255).astype(np.uint8), mode="RGB")
        pil_img.save(source_path)
        
        # Create quality report
        quality_report = QualityReport(
            detail_score=7.5,
            sharpness_score=8.0,
            noise_score=7.0,
            artifact_score=6.5,
            naturalness_score=7.5,
            color_score=8.5,
            enhancement_score=7.6,
            verdict="GOOD",
            notes=["Test enhancement"],
        )
        
        # Create enhancement metadata
        enhancement_meta = {
            "scale_factor": scale_factor,
            "preset": "Test Preset",
            "backend": "opencv_sr",
            "model": f"opencv_edsr_x{scale_factor}",
            "input_size": {"width": w, "height": h},
            "output_size": {"width": w * scale_factor, "height": h * scale_factor},
        }
        
        # Export with sidecar JSON
        config = _make_export_config(tmp_path, fmt=OutputFormat.PNG)
        exporter = Exporter()
        
        output_path = exporter.export(
            image,
            source_path,
            config,
            quality_report=quality_report,
            enhancement_meta=enhancement_meta,
        )
        
        # ASSERTIONS
        
        # Output file must exist
        assert output_path.exists(), f"Output file not created: {output_path}"
        
        # Sidecar JSON must exist
        sidecar_path = Path(str(output_path) + ".report.json")
        assert sidecar_path.exists(), (
            f"Sidecar JSON not created: {sidecar_path}"
        )
        
        # Read and validate sidecar JSON
        with open(sidecar_path, "r", encoding="utf-8") as f:
            sidecar_data = json.load(f)
        
        # Required fields
        required_fields = {
            "source", "output", "scale_factor", "preset",
            "backend", "model", "input_size", "output_size", "quality_score"
        }
        
        assert required_fields.issubset(sidecar_data.keys()), (
            f"Sidecar JSON missing required fields. "
            f"Expected {required_fields}, got {sidecar_data.keys()}"
        )
        
        # Validate field values
        assert sidecar_data["source"] == str(source_path), "source path mismatch"
        assert sidecar_data["output"] == str(output_path), "output path mismatch"
        assert sidecar_data["scale_factor"] == scale_factor, "scale_factor mismatch"
        assert sidecar_data["preset"] == "Test Preset", "preset mismatch"
        assert sidecar_data["backend"] == "opencv_sr", "backend mismatch"
        assert sidecar_data["model"] == f"opencv_edsr_x{scale_factor}", "model mismatch"
        
        # Validate input_size
        assert "width" in sidecar_data["input_size"], "input_size missing width"
        assert "height" in sidecar_data["input_size"], "input_size missing height"
        assert sidecar_data["input_size"]["width"] == w, "input width mismatch"
        assert sidecar_data["input_size"]["height"] == h, "input height mismatch"
        
        # Validate output_size
        assert "width" in sidecar_data["output_size"], "output_size missing width"
        assert "height" in sidecar_data["output_size"], "output_size missing height"
        assert sidecar_data["output_size"]["width"] == w * scale_factor, "output width mismatch"
        assert sidecar_data["output_size"]["height"] == h * scale_factor, "output height mismatch"
        
        # Validate quality_score
        quality_score = sidecar_data["quality_score"]
        assert quality_score is not None, "quality_score is None"
        assert "verdict" in quality_score, "quality_score missing verdict"
        assert quality_score["verdict"] == "GOOD", "verdict mismatch"
        assert "enhancement_score" in quality_score, "quality_score missing enhancement_score"
        assert quality_score["enhancement_score"] == 7.6, "enhancement_score mismatch"

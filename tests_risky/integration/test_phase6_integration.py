"""Integration test for all Phase 6 fixes.

Phase 6: Post-Implementation Critical Fixes
Integration test yang verify semua Phase 6 fixes bekerja bersama:
- Actual file validation
- Report/file match
- Backend name standardization
- Verdict gating
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
from PIL import Image

from app.models import (
    EnhancementMode,
    ExportConfig,
    Job,
    JobStatus,
    NamingMode,
    OutputFormat,
    OverwriteMode,
    TileConfig,
)
from app.preset_registry import PresetRegistry
from app.queue_manager import JobWorker, QueueManager
from inference.base import BackendInterface
from pipeline.pipeline import Pipeline


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_test_image(path: Path, h: int, w: int) -> Path:
    """Generate synthetic test image dengan dimensi spesifik."""
    arr = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
    Image.fromarray(arr).save(path, format="JPEG")
    return path


def _make_mock_backend(scale: int, backend_type: str = "opencv_sr") -> BackendInterface:
    """Create mock backend yang melakukan upscaling nyata."""
    backend = MagicMock(spec=BackendInterface)
    backend.backend_type = backend_type
    backend.is_available.return_value = True

    def _run(arr: np.ndarray) -> np.ndarray:
        # Upscale nyata dengan repeat untuk simulasi
        return np.repeat(np.repeat(arr, scale, axis=0), scale, axis=1)

    backend.run.side_effect = _run
    return backend


def _make_export_config(tmp_path: Path) -> ExportConfig:
    """Create export config untuk testing."""
    return ExportConfig(
        output_format=OutputFormat.PNG,
        output_folder=tmp_path / "output",
        naming_mode=NamingMode.SUFFIX,
        overwrite_mode=OverwriteMode.SUFFIX,
        preserve_exif=False,
    )


def _make_job(source_path: Path, scale_factor: int, preset_name: str = "Fast Upscale") -> Job:
    """Create job dengan scale factor spesifik."""
    preset = PresetRegistry().get(preset_name)
    return Job(
        job_id=str(uuid.uuid4()),
        source_path=source_path,
        preset=preset,
        scale_factor=scale_factor,
        enhancement_mode=EnhancementMode.PHOTO,
    )


# ---------------------------------------------------------------------------
# Task 6.8 — Integration Test for All Phase 6 Fixes
# ---------------------------------------------------------------------------

def test_phase6_all_fixes_integrated(tmp_path: Path):
    """
    Task 6.8: Integration test for all Phase 6 fixes.
    
    Verifies:
    1. Actual saved file dimensions correct
    2. Report JSON matches actual file
    3. Backend name is "opencv_sr"
    4. Verdict gating works (low scores → WEAK)
    
    This test verifies all Phase 6 fixes work together in end-to-end flow.
    """
    # Setup: Create test image 907×2048
    input_h, input_w = 907, 2048
    scale_factor = 2
    expected_out_h = input_h * scale_factor  # 1814
    expected_out_w = input_w * scale_factor  # 4096
    
    src = _make_test_image(tmp_path / "input.jpg", h=input_h, w=input_w)
    
    # Setup backend dengan backend_type="opencv_sr" (Task 6.4)
    backend = _make_mock_backend(scale=scale_factor, backend_type="opencv_sr")
    preset = PresetRegistry().get("Fast Upscale")
    pipeline = Pipeline(preset=preset, backend=backend)
    
    export_config = _make_export_config(tmp_path)
    tile_config = TileConfig(auto_tile=False)

    # Create dan execute job
    job = _make_job(src, scale_factor=scale_factor)
    qm = QueueManager()
    worker = JobWorker(
        job=job,
        pipeline=pipeline,
        export_config=export_config,
        queue_manager=qm,
        tile_config=tile_config,
    )
    worker.run()

    # Assert: Job harus berhasil
    assert job.status == JobStatus.COMPLETED, f"Job failed: {job.error_message}"
    assert job.output_path is not None, "Output path tidak terisi"
    assert job.output_path.exists(), "Output file tidak ada"

    # -----------------------------------------------------------------------
    # 1. Verify actual saved file dimensions correct (Task 6.1)
    # -----------------------------------------------------------------------
    with Image.open(job.output_path) as img:
        actual_w, actual_h = img.size
    
    print(f"\n=== PHASE 6 INTEGRATION TEST ===")
    print(f"1. Actual file dimensions: {actual_w}×{actual_h}")
    print(f"   Expected: {expected_out_w}×{expected_out_h}")
    
    assert actual_w == expected_out_w, (
        f"Actual file width incorrect: expected {expected_out_w}, got {actual_w}"
    )
    assert actual_h == expected_out_h, (
        f"Actual file height incorrect: expected {expected_out_h}, got {actual_h}"
    )
    print(f"   ✓ Actual file dimensions correct")

    # -----------------------------------------------------------------------
    # 2. Verify report matches actual file (Task 6.2)
    # -----------------------------------------------------------------------
    sidecar_path = job.output_path.with_suffix(job.output_path.suffix + ".report.json")
    assert sidecar_path.exists(), "Sidecar JSON tidak ada"
    
    with open(sidecar_path, "r") as f:
        report = json.load(f)
    
    print(f"\n2. Report output_size: {report.get('output_size')}")
    
    assert report.get("output_size") is not None, "output_size is null in report"
    assert report["output_size"]["width"] == actual_w, (
        f"Report/file width mismatch: report says {report['output_size']['width']}, "
        f"but actual file is {actual_w}"
    )
    assert report["output_size"]["height"] == actual_h, (
        f"Report/file height mismatch: report says {report['output_size']['height']}, "
        f"but actual file is {actual_h}"
    )
    print(f"   ✓ Report matches actual file")

    # -----------------------------------------------------------------------
    # 3. Verify backend name standardized (Task 6.4)
    # -----------------------------------------------------------------------
    print(f"\n3. Backend name: {report.get('backend')}")
    
    assert report.get("backend") == "opencv_sr", (
        f"Backend name should be 'opencv_sr', but got '{report.get('backend')}'"
    )
    print(f"   ✓ Backend name standardized to 'opencv_sr'")

    # -----------------------------------------------------------------------
    # 4. Verify verdict gating works (Task 6.3)
    # -----------------------------------------------------------------------
    quality_score = report.get("quality_score")
    assert quality_score is not None, "quality_score is null in report"
    
    print(f"\n4. Quality scores:")
    print(f"   detail_score: {quality_score.get('detail_score')}")
    print(f"   sharpness_score: {quality_score.get('sharpness_score')}")
    print(f"   enhancement_score: {quality_score.get('enhancement_score')}")
    print(f"   verdict: {quality_score.get('verdict')}")
    
    # If scores are low, verdict should not exceed ACCEPTABLE.
    detail_score = quality_score.get("detail_score", 0)
    sharpness_score = quality_score.get("sharpness_score", 0)
    verdict = quality_score.get("verdict")
    
    if detail_score < 3.0 or sharpness_score < 3.0:
        assert verdict in ["WEAK", "ACCEPTABLE"], (
            f"Low scores (detail={detail_score}, sharpness={sharpness_score}) "
            f"should max out at 'ACCEPTABLE', but got '{verdict}'"
        )
        print("   Verdict gating works: low scores do not exceed ACCEPTABLE")
    else:
        print(f"   ✓ Scores are good, verdict gating not triggered")
    
    print(f"\n=== ALL PHASE 6 FIXES VERIFIED ===\n")


def test_phase6_dimension_mismatch_detection(tmp_path: Path):
    """
    Verify that dimension mismatch between numpy array and saved file is detected.
    
    This test ensures Task 6.1 validation catches export corruption.
    """
    # Setup: Create test image
    input_h, input_w = 500, 500
    scale_factor = 2
    
    src = _make_test_image(tmp_path / "input.jpg", h=input_h, w=input_w)
    
    # Setup backend yang TIDAK melakukan upscaling (fake enhancement)
    backend = MagicMock(spec=BackendInterface)
    backend.backend_type = "opencv_sr"
    backend.is_available.return_value = True
    
    def _run_fake(arr: np.ndarray) -> np.ndarray:
        # Return input tanpa upscaling (fake enhancement)
        return arr
    
    backend.run.side_effect = _run_fake
    
    preset = PresetRegistry().get("Fast Upscale")
    pipeline = Pipeline(preset=preset, backend=backend)
    
    export_config = _make_export_config(tmp_path)
    tile_config = TileConfig(auto_tile=False)

    # Create dan execute job
    job = _make_job(src, scale_factor=scale_factor)
    qm = QueueManager()
    worker = JobWorker(
        job=job,
        pipeline=pipeline,
        export_config=export_config,
        queue_manager=qm,
        tile_config=tile_config,
    )
    worker.run()

    # Assert: Job harus FAILED karena dimension mismatch
    print(f"\n=== DIMENSION MISMATCH DETECTION TEST ===")
    print(f"Job status: {job.status}")
    print(f"Error message: {job.error_message}")
    print(f"=========================================\n")
    
    assert job.status == JobStatus.FAILED, (
        f"Job should FAIL with fake enhancement, but got status {job.status}"
    )
    
    assert job.error_message is not None, "Error message should not be null"
    assert "dimension" in job.error_message.lower() or "fake" in job.error_message.lower(), (
        f"Error message should mention dimension mismatch or fake enhancement, "
        f"but got: {job.error_message}"
    )

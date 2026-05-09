"""Fix verification tests for fake enhancement integration bug.

Phase 3: Fix Verification Tests
Tests verify bahwa fix untuk fake enhancement bug bekerja dengan benar:
- Output dimensi sesuai scale factor
- Metadata lengkap dikirim ke exporter
- QualityScorer dipanggil dengan parameters yang benar
"""
from __future__ import annotations

import uuid
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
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


def _make_mock_backend(scale: int) -> BackendInterface:
    """Create mock backend yang melakukan upscaling nyata."""
    backend = MagicMock(spec=BackendInterface)
    backend.backend_type = "onnx_cpu"
    backend.scale = scale  # expose scale so Pipeline can validate dimensions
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
# Task 1.1 — Exploratory Test for Dimension Validation
# ---------------------------------------------------------------------------

class TestFakeEnhancementBugVerification:
    """
    Phase 3: Fix Verification Tests
    
    Tests verify bahwa fix untuk fake enhancement bug bekerja dengan benar.
    Semua tests harus PASS pada fixed code.
    """

    def test_scale_4x_dimension_validation(self, tmp_path: Path):
        """
        Test memproses gambar 907×2048 dengan scale 4x.
        
        Verifies: Output dimensi 3628×8192 (sesuai scale factor)
        Verifies: Sidecar JSON terisi dengan metadata lengkap
        Verifies: QualityScorer dipanggil dan quality_score tidak null
        
        This test verifies the fix for fake enhancement bug.
        """
        # Setup: Create test image 907×2048
        input_h, input_w = 907, 2048
        scale_factor = 4
        expected_h = input_h * scale_factor  # 3628
        expected_w = input_w * scale_factor  # 8192

        src = _make_test_image(tmp_path / "input.jpg", h=input_h, w=input_w)
        
        # Setup backend yang melakukan upscaling nyata
        backend = _make_mock_backend(scale=scale_factor)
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

        # Assert: Output dimensi harus sesuai scale factor
        with Image.open(job.output_path) as out_img:
            actual_w, actual_h = out_img.size
            
            print(f"\n=== DIMENSION CHECK ===")
            print(f"Input: {input_w}×{input_h}")
            print(f"Scale factor: {scale_factor}")
            print(f"Expected output: {expected_w}×{expected_h}")
            print(f"Actual output: {actual_w}×{actual_h}")
            
            # Check for sidecar JSON
            sidecar_path = job.output_path.with_suffix(job.output_path.suffix + ".report.json")
            print(f"Sidecar JSON exists: {sidecar_path.exists()}")
            
            if sidecar_path.exists():
                import json
                with open(sidecar_path, "r") as f:
                    metadata = json.load(f)
                print(f"Metadata: {json.dumps(metadata, indent=2)}")
            
            print(f"======================\n")
            
            assert actual_h == expected_h, (
                f"Fake enhancement detected: expected height {expected_h}, "
                f"got {actual_h}. Output dimensi tidak berubah!"
            )
            assert actual_w == expected_w, (
                f"Fake enhancement detected: expected width {expected_w}, "
                f"got {actual_w}. Output dimensi tidak berubah!"
            )
            
            # Assert: Sidecar JSON harus ada dan metadata tidak null
            # EXPECTED TO FAIL pada unfixed code
            assert sidecar_path.exists(), (
                "Sidecar JSON tidak ada! Metadata tidak diekspor."
            )
            
            with open(sidecar_path, "r") as f:
                metadata = json.load(f)
            
            # Check metadata fields tidak null
            assert metadata.get("scale_factor") is not None, "scale_factor is null"
            assert metadata.get("quality_score") is not None, "quality_score is null (QualityScorer tidak dipanggil)"

    # ---------------------------------------------------------------------------
    # Task 1.2 — Exploratory Test for Metadata Null
    # ---------------------------------------------------------------------------

    def test_metadata_not_null(self, tmp_path: Path):
        """
        Test memproses gambar dan check sidecar JSON, assert metadata tidak null.
        
        Verifies: Sidecar JSON terisi dengan metadata lengkap
        Verifies: scale_factor, quality_score, preset, backend, input_size, output_size tidak null
        Verifies: input_size dan output_size memiliki struktur yang benar
        
        This test verifies the fix for metadata integration bug.
        
        **Validates: Requirements 1.3, 1.4, 1.5, 1.6, 1.7**
        """
        # Setup: Create test image
        input_h, input_w = 500, 500
        scale_factor = 2
        
        src = _make_test_image(tmp_path / "input.jpg", h=input_h, w=input_w)
        
        # Setup backend yang melakukan upscaling nyata
        backend = _make_mock_backend(scale=scale_factor)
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
        
        # Assert: Sidecar JSON harus ada
        sidecar_path = job.output_path.with_suffix(job.output_path.suffix + ".report.json")
        assert sidecar_path.exists(), (
            "Sidecar JSON tidak ada! Exporter tidak membuat sidecar file."
        )
        
        # Read sidecar JSON
        import json
        with open(sidecar_path, "r") as f:
            sidecar_json = json.load(f)
        
        print(f"\n=== METADATA CHECK ===")
        print(f"Sidecar JSON content: {json.dumps(sidecar_json, indent=2)}")
        print(f"======================\n")
        
        # Assert: scale_factor tidak null
        # EXPECTED TO FAIL pada unfixed code
        assert sidecar_json.get("scale_factor") is not None, (
            "scale_factor is null! Metadata tidak dikirim ke exporter."
        )
        
        # Assert: quality_score tidak null
        # EXPECTED TO FAIL pada unfixed code
        assert sidecar_json.get("quality_score") is not None, (
            "quality_score is null! QualityScorer tidak dipanggil atau "
            "quality_report tidak dikirim ke exporter."
        )
        
        # Additional checks untuk metadata lainnya
        assert sidecar_json.get("preset") is not None, "preset is null"
        assert sidecar_json.get("backend") is not None, "backend is null"
        assert sidecar_json.get("input_size") is not None, "input_size is null"
        assert sidecar_json.get("output_size") is not None, "output_size is null"
        
        # Verify input_size dan output_size structure
        input_size = sidecar_json.get("input_size")
        if input_size is not None:
            assert "width" in input_size, "input_size missing width"
            assert "height" in input_size, "input_size missing height"
            assert input_size["width"] == input_w, f"input_size width mismatch: expected {input_w}, got {input_size['width']}"
            assert input_size["height"] == input_h, f"input_size height mismatch: expected {input_h}, got {input_size['height']}"
        
        output_size = sidecar_json.get("output_size")
        if output_size is not None:
            assert "width" in output_size, "output_size missing width"
            assert "height" in output_size, "output_size missing height"
            expected_out_w = input_w * scale_factor
            expected_out_h = input_h * scale_factor
            assert output_size["width"] == expected_out_w, f"output_size width mismatch: expected {expected_out_w}, got {output_size['width']}"
            assert output_size["height"] == expected_out_h, f"output_size height mismatch: expected {expected_out_h}, got {output_size['height']}"

    # ---------------------------------------------------------------------------
    # Task 1.3 — Exploratory Test for QualityScorer Called
    # ---------------------------------------------------------------------------

    def test_quality_scorer_called(self, tmp_path: Path):
        """
        Test mock QualityScorer dan verify dipanggil dengan parameters yang benar.
        
        Verifies: QualityScorer.score() dipanggil dengan before, after, scale_factor
        Verifies: Parameters memiliki dimensi yang benar
        Verifies: Call count adalah 1 (dipanggil sekali per job)
        
        This test verifies the fix for QualityScorer integration bug.
        
        **Validates: Requirements 1.6, 1.7, 2.7**
        """
        from unittest.mock import patch, MagicMock
        from app.models import QualityReport
        
        # Setup: Create test image
        input_h, input_w = 500, 500
        scale_factor = 2
        
        src = _make_test_image(tmp_path / "input.jpg", h=input_h, w=input_w)
        
        # Setup backend yang melakukan upscaling nyata
        backend = _make_mock_backend(scale=scale_factor)
        preset = PresetRegistry().get("Fast Upscale")
        pipeline = Pipeline(preset=preset, backend=backend)
        
        export_config = _make_export_config(tmp_path)
        tile_config = TileConfig(auto_tile=False)

        # Create job
        job = _make_job(src, scale_factor=scale_factor)
        qm = QueueManager()
        
        # Mock QualityScorer.score() untuk track calls
        mock_quality_report = QualityReport(
            detail_score=8.5,
            sharpness_score=8.0,
            noise_score=7.5,
            artifact_score=8.0,
            naturalness_score=8.5,
            color_score=9.0,
            enhancement_score=8.2,
            verdict="EXCELLENT",
            notes=[],
        )
        
        with patch("app.quality_scorer.QualityScorer.score", return_value=mock_quality_report) as mock_score:
            # Execute job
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
            
            print(f"\n=== QUALITY SCORER CALL CHECK ===")
            print(f"QualityScorer.score() called: {mock_score.called}")
            print(f"Call count: {mock_score.call_count}")
            
            if mock_score.called:
                print(f"Call args: {mock_score.call_args}")
                # Extract call arguments
                call_kwargs = mock_score.call_args.kwargs if mock_score.call_args else {}
                print(f"  before shape: {call_kwargs.get('before', 'NOT PROVIDED').shape if hasattr(call_kwargs.get('before', None), 'shape') else 'NOT PROVIDED'}")
                print(f"  after shape: {call_kwargs.get('after', 'NOT PROVIDED').shape if hasattr(call_kwargs.get('after', None), 'shape') else 'NOT PROVIDED'}")
                print(f"  scale_factor: {call_kwargs.get('scale_factor', 'NOT PROVIDED')}")
            
            print(f"=================================\n")
            
            # Assert: QualityScorer.score() HARUS dipanggil
            # EXPECTED TO FAIL pada unfixed code
            assert mock_score.called, (
                "QualityScorer.score() tidak dipanggil! "
                "JobWorker._execute() tidak mengintegrasikan QualityScorer."
            )
            
            # Assert: QualityScorer.score() dipanggil dengan parameters yang benar
            assert mock_score.call_count == 1, (
                f"QualityScorer.score() dipanggil {mock_score.call_count} kali, "
                f"expected 1 kali."
            )
            
            # Verify call arguments
            call_kwargs = mock_score.call_args.kwargs
            
            # Check 'before' parameter (input image)
            assert "before" in call_kwargs, (
                "QualityScorer.score() tidak menerima parameter 'before'"
            )
            before_img = call_kwargs["before"]
            assert hasattr(before_img, "shape"), (
                "Parameter 'before' bukan numpy array"
            )
            assert before_img.shape[:2] == (input_h, input_w), (
                f"Parameter 'before' dimensi salah: expected ({input_h}, {input_w}), "
                f"got {before_img.shape[:2]}"
            )
            
            # Check 'after' parameter (output image)
            assert "after" in call_kwargs, (
                "QualityScorer.score() tidak menerima parameter 'after'"
            )
            after_img = call_kwargs["after"]
            assert hasattr(after_img, "shape"), (
                "Parameter 'after' bukan numpy array"
            )
            expected_out_h = input_h * scale_factor
            expected_out_w = input_w * scale_factor
            assert after_img.shape[:2] == (expected_out_h, expected_out_w), (
                f"Parameter 'after' dimensi salah: expected ({expected_out_h}, {expected_out_w}), "
                f"got {after_img.shape[:2]}"
            )
            
            # Check 'scale_factor' parameter
            assert "scale_factor" in call_kwargs, (
                "QualityScorer.score() tidak menerima parameter 'scale_factor'"
            )
            assert call_kwargs["scale_factor"] == scale_factor, (
                f"Parameter 'scale_factor' salah: expected {scale_factor}, "
                f"got {call_kwargs['scale_factor']}"
            )



# ---------------------------------------------------------------------------
# Task 6.5 — Test Report Matches Actual Saved File
# ---------------------------------------------------------------------------

class TestPhase6Fixes:
    """
    Phase 6: Post-Implementation Critical Fixes
    
    Tests verify bahwa fixes untuk report/file mismatch, QualityScorer gating,
    dan backend name standardization bekerja dengan benar.
    """

    def test_report_matches_actual_saved_file(self, tmp_path: Path):
        """
        Task 6.5: Verify report JSON output_size matches actual saved file dimensions.
        
        Verifies: Report JSON output_size sama dengan ukuran file output aktual
        Verifies: Tidak ada mismatch antara report dan file yang tersimpan
        
        This test verifies the fix for report/file dimension mismatch bug.
        """
        # Setup: Create test image
        input_h, input_w = 907, 2048
        scale_factor = 2
        expected_out_h = input_h * scale_factor  # 1814
        expected_out_w = input_w * scale_factor  # 4096
        
        src = _make_test_image(tmp_path / "input.jpg", h=input_h, w=input_w)
        
        # Setup backend yang melakukan upscaling nyata
        backend = _make_mock_backend(scale=scale_factor)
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

        # Read sidecar JSON
        import json
        sidecar_path = job.output_path.with_suffix(job.output_path.suffix + ".report.json")
        assert sidecar_path.exists(), "Sidecar JSON tidak ada"
        
        with open(sidecar_path, "r") as f:
            report = json.load(f)
        
        # Open actual saved file
        with Image.open(job.output_path) as img:
            actual_w, actual_h = img.size
        
        print(f"\n=== REPORT/FILE MATCH CHECK ===")
        print(f"Report output_size: {report.get('output_size')}")
        print(f"Actual file size: {actual_w}×{actual_h}")
        print(f"Expected size: {expected_out_w}×{expected_out_h}")
        print(f"================================\n")
        
        # Assert: Report output_size harus match dengan actual file
        assert report.get("output_size") is not None, "output_size is null in report"
        assert report["output_size"]["width"] == actual_w, (
            f"Report/file width mismatch: report says {report['output_size']['width']}, "
            f"but actual file is {actual_w}"
        )
        assert report["output_size"]["height"] == actual_h, (
            f"Report/file height mismatch: report says {report['output_size']['height']}, "
            f"but actual file is {actual_h}"
        )
        
        # Also verify actual file has correct dimensions
        assert actual_w == expected_out_w, (
            f"Actual file width incorrect: expected {expected_out_w}, got {actual_w}"
        )
        assert actual_h == expected_out_h, (
            f"Actual file height incorrect: expected {expected_out_h}, got {actual_h}"
        )

    def test_saved_file_same_as_input_size_fails_job(self, tmp_path: Path):
        """
        Verify a job cannot complete when the pipeline result is 2x but the
        exporter writes a physical file with the original input dimensions.
        """
        from unittest.mock import patch

        input_h, input_w = 64, 48
        scale_factor = 2
        src = _make_test_image(tmp_path / "input.jpg", h=input_h, w=input_w)

        backend = _make_mock_backend(scale=scale_factor)
        preset = PresetRegistry().get("Fast Upscale")
        pipeline = Pipeline(preset=preset, backend=backend)

        export_config = _make_export_config(tmp_path)
        tile_config = TileConfig(auto_tile=False)
        job = _make_job(src, scale_factor=scale_factor)
        qm = QueueManager()

        wrong_output = tmp_path / "output" / "wrong_size.png"

        def export_original_size(*args, **kwargs):
            wrong_output.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (input_w, input_h)).save(wrong_output)
            return wrong_output

        with patch("app.queue_manager.Exporter") as MockExporter:
            MockExporter.return_value.export.side_effect = export_original_size
            worker = JobWorker(
                job=job,
                pipeline=pipeline,
                export_config=export_config,
                queue_manager=qm,
                tile_config=tile_config,
            )
            worker.run()

        assert job.status == JobStatus.FAILED
        assert job.error_message is not None
        assert "Fake enhancement detected: saved file has same dimensions as input" in job.error_message
        assert not Path(str(wrong_output) + ".report.json").exists()

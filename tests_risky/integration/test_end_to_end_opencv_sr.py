"""Integration test 15.1: End-to-end JPEG → OpenCVSR → output PNG + sidecar JSON.

Validates:
- Requirements 12.1, 12.2: Sidecar JSON dibuat dengan semua required fields
- Requirements 2.1, 2.2, 2.3: OpenCVSR menggunakan model_path yang benar
- Requirements 11.1: Output dimensions sesuai scale factor
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path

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
from app.quality_scorer import QualityScorer
from app.queue_manager import JobWorker, QueueManager
from inference.opencv_sr import OpenCVSRBackend
from inference.registry import BackendRegistry, BackendType
from pipeline.exporter import Exporter
from pipeline.pipeline import Pipeline


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_jpeg(path: Path, h: int = 64, w: int = 64) -> Path:
    """Create a test JPEG file with random content."""
    arr = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
    Image.fromarray(arr).save(path, format="JPEG")
    return path


def _make_export_config(tmp_path: Path) -> ExportConfig:
    """Create export config for PNG output."""
    return ExportConfig(
        output_format=OutputFormat.PNG,
        output_folder=tmp_path / "output",
        naming_mode=NamingMode.SUFFIX,
        overwrite_mode=OverwriteMode.SUFFIX,
        preserve_exif=False,
    )


def _make_job(source_path: Path, preset_name: str = "Fast Upscale") -> Job:
    """Create a Job instance with the given preset."""
    preset = PresetRegistry().get(preset_name)
    return Job(
        job_id=str(uuid.uuid4()),
        source_path=source_path,
        preset=preset,
        scale_factor=2,
        enhancement_mode=EnhancementMode.PHOTO,
    )


# ---------------------------------------------------------------------------
# Test 15.1: End-to-end OpenCV SR with sidecar JSON
# ---------------------------------------------------------------------------

class TestEndToEndOpenCVSR:
    """Integration test: JPEG → OpenCVSR → output PNG + sidecar JSON."""

    @pytest.fixture
    def opencv_backend(self) -> OpenCVSRBackend:
        """Create and initialize OpenCVSR backend with edsr_x2 model."""
        backend = OpenCVSRBackend()
        if not backend.is_available():
            pytest.skip("OpenCV DNN Super Resolution not available")
        
        # Use edsr_x2.pb model
        model_path = "models/edsr_x2.pb"
        if not Path(model_path).exists():
            pytest.skip(f"Model not found: {model_path}")
        
        backend.initialize(model_path, {"scale": 2, "algorithm": "edsr"})
        return backend

    def test_jpeg_to_opencv_sr_produces_png_output(
        self, tmp_path: Path, opencv_backend: OpenCVSRBackend
    ):
        """Test that JPEG input is processed by OpenCVSR and produces PNG output."""
        src = _make_jpeg(tmp_path / "input.jpg", h=32, w=48)
        preset = PresetRegistry().get("Fast Upscale")
        pipeline = Pipeline(preset=preset, backend=opencv_backend)
        export_config = _make_export_config(tmp_path)
        tile_config = TileConfig(auto_tile=False)

        job = _make_job(src)
        qm = QueueManager()
        worker = JobWorker(
            job=job,
            pipeline=pipeline,
            export_config=export_config,
            queue_manager=qm,
            tile_config=tile_config,
        )
        worker.run()

        assert job.status == JobStatus.COMPLETED
        assert job.output_path is not None
        assert job.output_path.exists()
        assert job.output_path.suffix == ".png"

    def test_output_has_correct_dimensions(
        self, tmp_path: Path, opencv_backend: OpenCVSRBackend
    ):
        """Test that output dimensions match scale factor (2x)."""
        src = _make_jpeg(tmp_path / "input.jpg", h=32, w=48)
        preset = PresetRegistry().get("Fast Upscale")
        pipeline = Pipeline(preset=preset, backend=opencv_backend)
        export_config = _make_export_config(tmp_path)
        tile_config = TileConfig(auto_tile=False)

        job = _make_job(src)
        qm = QueueManager()
        worker = JobWorker(
            job=job,
            pipeline=pipeline,
            export_config=export_config,
            queue_manager=qm,
            tile_config=tile_config,
        )
        worker.run()

        assert job.status == JobStatus.COMPLETED
        with Image.open(job.output_path) as out_img:
            # Input: 48x32 (w, h), scale 2 → output: 96x64 (w, h)
            assert out_img.size == (96, 64)

    def test_sidecar_json_created(
        self, tmp_path: Path, opencv_backend: OpenCVSRBackend
    ):
        """Test that sidecar JSON is created after successful export."""
        src = _make_jpeg(tmp_path / "input.jpg", h=32, w=48)
        
        # Process image through pipeline
        preset = PresetRegistry().get("Fast Upscale")
        pipeline = Pipeline(preset=preset, backend=opencv_backend)
        
        # Read and process image
        pil_img = Image.open(src)
        image_np = np.array(pil_img).astype(np.float32) / 255.0
        result_np = pipeline.process(image_np, TileConfig(auto_tile=False))
        
        # Export with quality report and metadata
        export_config = _make_export_config(tmp_path)
        exporter = Exporter()
        
        # Create quality report
        scorer = QualityScorer()
        quality_report = scorer.score(image_np, result_np, scale_factor=2)
        
        # Create enhancement metadata
        enhancement_meta = {
            "scale_factor": 2,
            "preset": preset.name,
            "backend": "opencv_sr",
            "model": "opencv_edsr_x2",
            "input_size": {"width": 48, "height": 32},
            "output_size": {"width": 96, "height": 64},
        }
        
        output_path = exporter.export(
            result_np,
            src,
            export_config,
            quality_report=quality_report,
            enhancement_meta=enhancement_meta,
        )
        
        # Check sidecar JSON exists
        sidecar_path = Path(str(output_path) + ".report.json")
        assert sidecar_path.exists()

    def test_sidecar_json_has_required_fields(
        self, tmp_path: Path, opencv_backend: OpenCVSRBackend
    ):
        """Test that sidecar JSON contains all required fields."""
        src = _make_jpeg(tmp_path / "input.jpg", h=32, w=48)
        
        # Process image through pipeline
        preset = PresetRegistry().get("Fast Upscale")
        pipeline = Pipeline(preset=preset, backend=opencv_backend)
        
        # Read and process image
        pil_img = Image.open(src)
        image_np = np.array(pil_img).astype(np.float32) / 255.0
        result_np = pipeline.process(image_np, TileConfig(auto_tile=False))
        
        # Export with quality report and metadata
        export_config = _make_export_config(tmp_path)
        exporter = Exporter()
        
        # Create quality report
        scorer = QualityScorer()
        quality_report = scorer.score(image_np, result_np, scale_factor=2)
        
        # Create enhancement metadata
        enhancement_meta = {
            "scale_factor": 2,
            "preset": preset.name,
            "backend": "opencv_sr",
            "model": "opencv_edsr_x2",
            "input_size": {"width": 48, "height": 32},
            "output_size": {"width": 96, "height": 64},
        }
        
        output_path = exporter.export(
            result_np,
            src,
            export_config,
            quality_report=quality_report,
            enhancement_meta=enhancement_meta,
        )
        
        # Read and validate sidecar JSON
        sidecar_path = Path(str(output_path) + ".report.json")
        with open(sidecar_path, "r", encoding="utf-8") as f:
            report = json.load(f)
        
        # Validate required fields
        assert "source" in report
        assert "output" in report
        assert "scale_factor" in report
        assert "preset" in report
        assert "backend" in report
        assert "model" in report
        assert "input_size" in report
        assert "output_size" in report
        assert "quality_score" in report
        
        # Validate values
        assert report["scale_factor"] == 2
        assert report["preset"] == "Fast Upscale"
        assert report["backend"] == "opencv_sr"
        assert report["model"] == "opencv_edsr_x2"
        assert report["input_size"]["width"] == 48
        assert report["input_size"]["height"] == 32
        assert report["output_size"]["width"] == 96
        assert report["output_size"]["height"] == 64
        
        # Validate quality_score structure
        quality_score = report["quality_score"]
        assert "detail_score" in quality_score
        assert "sharpness_score" in quality_score
        assert "noise_score" in quality_score
        assert "artifact_score" in quality_score
        assert "naturalness_score" in quality_score
        assert "color_score" in quality_score
        assert "enhancement_score" in quality_score
        assert "verdict" in quality_score
        assert "notes" in quality_score

    def test_backend_type_is_opencv_sr(
        self, tmp_path: Path, opencv_backend: OpenCVSRBackend
    ):
        """Test that backend_type property returns 'opencv_sr'."""
        assert opencv_backend.backend_type == "opencv_sr"

    def test_opencv_sr_registered_in_backend_registry(self):
        """Test that OPENCV_SR is registered in BackendRegistry."""
        registry = BackendRegistry()
        
        # Check that OPENCV_SR is in FALLBACK_CHAIN
        assert BackendType.OPENCV_SR in registry.FALLBACK_CHAIN
        
        # Check position in fallback chain (should be 3rd: CUDA → DirectML → OpenCV → CPU)
        assert registry.FALLBACK_CHAIN[2] == BackendType.OPENCV_SR

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

from app.model_resolver import AIModelUnavailableError, resolve_model
from app.models import (
    EnhancementMode,
    ExportConfig,
    Job,
    JobStatus,
    NamingMode,
    Operation,
    OperationType,
    OutputFormat,
    Preset,
    ProcessingMode,
)
from app.queue_manager import JobWorker, QueueManager
from app.quality_scorer import QualityScorer


class _Backend:
    def __init__(
        self,
        *,
        model_type: str,
        is_real_enhancer: bool,
        fallback_used: bool,
        model_id: str = "stub_model",
    ) -> None:
        self.backend_type = "onnx_cpu"
        self.model_type = model_type
        self.is_real_enhancer = is_real_enhancer
        self.fallback_used = fallback_used
        self.model_id = model_id
        self.model_requested = model_id
        self.model_actual = model_id
        self.provider_used = "CPUExecutionProvider"
        self.fallback_reason = "AI model failed to load" if fallback_used else None


class _Pipeline:
    def __init__(self, backend: _Backend) -> None:
        self.backend = backend
        self.calls = 0

    def process(self, image: np.ndarray, tile_config, progress_callback=None) -> np.ndarray:
        self.calls += 1
        if progress_callback is not None:
            progress_callback(1, 1)
        return np.repeat(np.repeat(image, 2, axis=0), 2, axis=1)


def _preset() -> Preset:
    return Preset(
        name="High Quality",
        operations=[Operation(OperationType.UPSCALE)],
        model_id="opencv_edsr_x2",
        enhancement_mode=EnhancementMode.PHOTO,
    )


def _job(tmp_path: Path, *, processing_mode: ProcessingMode, strict: bool) -> Job:
    source = tmp_path / "input.jpg"
    Image.new("RGB", (12, 10), color=(128, 128, 128)).save(source)
    return Job(
        job_id="job-1",
        source_path=source,
        preset=_preset(),
        scale_factor=2,
        enhancement_mode=EnhancementMode.PHOTO,
        processing_mode=processing_mode,
        strict_ai_mode=strict,
        backend_selected="AMD GPU (DirectML)",
        model_requested="realesrgan-x4plus.onnx",
    )


def _export_config(tmp_path: Path) -> ExportConfig:
    return ExportConfig(
        output_format=OutputFormat.JPG,
        output_folder=tmp_path,
        naming_mode=NamingMode.SUFFIX,
        preserve_exif=False,
    )


def test_strict_directml_uses_installed_real_onnx_backend_when_available():
    _path, config = resolve_model(
        "opencv_edsr_x2",
        scale=2,
        backend_type="onnx_directml",
        allow_fallback=False,
        processing_mode=ProcessingMode.AI_ENHANCE,
        strict_ai_mode=True,
    )

    assert config["backend"] == "onnx_directml"
    assert config["model_actual"] in {
        "realesrgan_photo_x2_onnx",
        "realesrgan_photo_x2_via_x4_onnx",
    }
    assert config["model_type"] == "super_resolution"
    assert config["is_real_enhancer"] is True
    assert config["fallback"] is False


def test_strict_off_directml_can_return_visible_resize_fallback():
    with patch("app.model_resolver.model_file_exists", return_value=False):
        _path, config = resolve_model(
            "opencv_edsr_x2",
            scale=2,
            backend_type="onnx_directml",
            allow_fallback=True,
            processing_mode=ProcessingMode.AI_ENHANCE,
            strict_ai_mode=False,
        )

    assert config["model_actual"] == "directml_resize_fallback_x2"
    assert config["model_type"] == "resize"
    assert config["is_real_enhancer"] is False
    assert config["fallback"] is True
    assert config["fallback_reason"] == "AI model failed to load"


def test_quality_scorer_separates_resize_only_from_fallback():
    before = np.ones((8, 8, 3), dtype=np.float32) * 0.5
    after = np.repeat(np.repeat(before, 2, axis=0), 2, axis=1)

    resize_report = QualityScorer().score(
        before,
        after,
        scale_factor=2,
        model_type="resize",
        is_real_enhancer=False,
        fallback_used=False,
        processing_mode=ProcessingMode.RESIZE_ONLY,
    )
    fallback_report = QualityScorer().score(
        before,
        after,
        scale_factor=2,
        model_type="resize",
        is_real_enhancer=False,
        fallback_used=True,
        processing_mode=ProcessingMode.AI_ENHANCE,
    )

    assert resize_report.verdict == "RESIZE_ONLY"
    assert fallback_report.verdict == "UPSCALE_ONLY"
    assert fallback_report.enhancement_score == 0.0


def test_strict_ai_fallback_resize_fails_without_export(tmp_path):
    job = _job(tmp_path, processing_mode=ProcessingMode.AI_ENHANCE, strict=True)
    pipeline = _Pipeline(
        _Backend(
            model_type="resize",
            is_real_enhancer=False,
            fallback_used=True,
            model_id="directml_resize_fallback_x2",
        )
    )
    qm = QueueManager()
    worker = JobWorker(job, pipeline, _export_config(tmp_path), qm)

    worker.run()

    assert job.status == JobStatus.FAILED_MODEL_UNAVAILABLE
    assert job.output_path is None
    assert pipeline.calls == 0


def test_resize_only_completes_as_resize_only_with_report(tmp_path):
    job = _job(tmp_path, processing_mode=ProcessingMode.RESIZE_ONLY, strict=True)
    pipeline = _Pipeline(
        _Backend(
            model_type="resize",
            is_real_enhancer=False,
            fallback_used=False,
            model_id="directml_resize_fallback_x2",
        )
    )
    qm = QueueManager()
    worker = JobWorker(job, pipeline, _export_config(tmp_path), qm)

    worker.run()

    assert job.status == JobStatus.COMPLETED_RESIZE_ONLY
    assert job.output_path is not None
    report = json.loads(Path(str(job.output_path) + ".report.json").read_text(encoding="utf-8"))
    assert report["status"] == "completed_resize_only"
    assert report["model_type"] == "resize"
    assert report["is_real_enhancer"] is False
    assert report["fallback_used"] is False
    assert report["quality_score"]["verdict"] == "RESIZE_ONLY"


def test_strict_off_fallback_completes_with_fallback_warning_report(tmp_path):
    job = _job(tmp_path, processing_mode=ProcessingMode.AI_ENHANCE, strict=False)
    pipeline = _Pipeline(
        _Backend(
            model_type="resize",
            is_real_enhancer=False,
            fallback_used=True,
            model_id="directml_resize_fallback_x2",
        )
    )
    qm = QueueManager()
    worker = JobWorker(job, pipeline, _export_config(tmp_path), qm)

    worker.run()

    assert job.status == JobStatus.COMPLETED_WITH_FALLBACK
    assert job.output_path is not None
    report = json.loads(Path(str(job.output_path) + ".report.json").read_text(encoding="utf-8"))
    assert report["status"] == "completed_with_fallback"
    assert report["model_actual"] == "directml_resize_fallback_x2"
    assert report["fallback_used"] is True
    assert report["fallback_reason"] == "AI model failed to load"
    assert report["quality_score"]["verdict"] == "UPSCALE_ONLY"

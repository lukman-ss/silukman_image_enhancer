import json
import math
import pytest
from pathlib import Path

from research.models.research_run import (
    ResearchRun,
    ResearchIdentity,
    ResearchInput,
    ResearchRouting,
    ResearchExecution,
    ResearchArtifacts,
    ResearchDecisions,
    ResearchEvaluation,
    ResearchPerformance,
    StageMetrics,
    ArtifactLineageRecord
)

# Optional: if jsonschema is installed, test against schema
try:
    import jsonschema
    HAS_JSONSCHEMA = True
except ImportError:
    HAS_JSONSCHEMA = False

def get_valid_run() -> ResearchRun:
    return ResearchRun(
        identity=ResearchIdentity(
            schema_version="1.0.0",
            experiment_id="exp_001",
            run_id="run_001",
            timestamp_utc="2026-07-25T12:00:00Z",
            git_commit="abcdef",
            git_dirty=False,
            config_hash="xyz123",
            seed=42
        ),
        input=ResearchInput(
            image_id="img_001",
            input_path="input/img_001.png",
            input_sha256="sha_input",
            reference_path=None,
            reference_sha256=None,
            declared_category="photo",
            detected_category="photo",
            width=512,
            height=512,
            color_mode="RGB",
            has_alpha=False,
            degradation_type=None,
            degradation_parameters=None,
            requested_scale=2
        ),
        routing=ResearchRouting(
            requested_preset="high_quality",
            resolved_preset="high_quality",
            routing_strategy="default",
            routing_reason="preset match",
            candidate_models=["realesrgan-x4plus"],
            selected_model="realesrgan-x4plus",
            category_validation_result=None
        ),
        execution=ResearchExecution(
            requested_model="realesrgan-x4plus",
            actual_model="realesrgan-x4plus",
            model_sha256="sha_model",
            requested_backend="onnx_directml",
            actual_backend="onnx_directml",
            execution_provider="DmlExecutionProvider",
            native_model_scale=4,
            scale_adapter="lanczos_downscale",
            strict_model_match=True,
            fallback_attempted=False
        ),
        artifacts=ResearchArtifacts(
            baseline_bicubic_path="baselines/img_001_bicubic.png",
            baseline_lanczos_path=None,
            raw_model_output_path="raw_model/img_001_raw.png",
            scale_adapted_output_path="scale_adapted/img_001_adapted.png",
            postprocessed_output_path=None,
            face_safe_output_path=None,
            final_user_output_path="final/img_001_final.png",
            final_output_source="scale_adapted_output",
            artifact_lineage={
                "baseline_bicubic": ArtifactLineageRecord(path="baselines/img_001_bicubic.png", sha256="sha_bicubic"),
                "raw_model_output": ArtifactLineageRecord(path="raw_model/img_001_raw.png", sha256="sha_raw"),
                "scale_adapted_output": ArtifactLineageRecord(path="scale_adapted/img_001_adapted.png", sha256="sha_adapted"),
                "final_user_output": ArtifactLineageRecord(path="final/img_001_final.png", sha256="sha_adapted")
            }
        ),
        decisions=ResearchDecisions(
            quality_gate_enabled=True,
            production_gate_verdict="GOOD",
            fallback_enabled=True,
            fallback_used=False,
            fallback_reason=None
        ),
        evaluation=ResearchEvaluation(
            research_quality_result="acceptable",
            research_verdict_policy={}
        ),
        performance=ResearchPerformance(
            model_load_ms=150.5,
            warmup_ms=20.0,
            inference_ms=1200.0,
            scale_adapter_ms=45.0,
            postprocessing_ms=0.0,
            face_processing_ms=0.0,
            quality_gate_ms=30.0,
            export_ms=100.0,
            total_ms=1545.5,
            peak_ram_mb=450.0,
            peak_vram_mb=800.0
        ),
        metrics={
            "raw_model_output": StageMetrics(independent_research_metrics={"psnr": 28.5, "ssim": 0.89}),
            "final_user_output": StageMetrics(independent_research_metrics={"psnr": 28.5, "ssim": 0.89}, error="None")
        }
    )

def test_valid_report_accepted():
    run = get_valid_run()
    data = run.to_dict()
    assert data["identity"]["experiment_id"] == "exp_001"
    
    if HAS_JSONSCHEMA:
        schema_path = Path("research/schemas/research_run.schema.json")
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        jsonschema.validate(instance=data, schema=schema)

def test_missing_required_fields_rejected():
    # Because we use dataclasses without default values for these, missing them at instantiation throws TypeError
    with pytest.raises(TypeError):
        # Missing schema_version
        ResearchIdentity(
            experiment_id="exp_001",
            run_id="run_001",
            timestamp_utc="2026-07-25T12:00:00Z",
            git_commit="abcdef",
            git_dirty=False,
            config_hash="xyz123",
            seed=42
        )
        
def test_schema_version_mandatory():
    run = get_valid_run()
    run.identity.schema_version = "" # empty string
    with pytest.raises(ValueError, match="schema_version wajib ada."):
        run.validate()

def test_nan_infinity_sanitization():
    run = get_valid_run()
    # Set a metric to Infinity
    run.metrics["raw_model_output"].independent_research_metrics["psnr"] = float('inf')
    run.metrics["final_user_output"].independent_research_metrics["ssim"] = float('nan')
    run.performance.inference_ms = float('inf')
    
    data = run.to_dict()
    
    assert data["metrics"]["raw_model_output"]["independent_research_metrics"]["psnr"] is None
    assert data["metrics"]["final_user_output"]["independent_research_metrics"]["ssim"] is None
    assert data["performance"]["inference_ms"] is None
    
    # Should dump to JSON successfully as nulls, without crashing
    json_str = run.to_json()
    assert "Infinity" not in json_str
    assert "NaN" not in json_str

def test_paths_must_be_relative():
    run = get_valid_run()
    run.artifacts.raw_model_output_path = "/absolute/path/to/img.png"
    with pytest.raises(ValueError, match="Path untuk raw_model_output_path harus relatif"):
        run.validate()

    run = get_valid_run()
    run.artifacts.raw_model_output_path = "C:\\Windows\\path\\img.png"
    with pytest.raises(ValueError, match="Path untuk raw_model_output_path harus relatif"):
        run.validate()
        
    run = get_valid_run()
    run.input.input_path = "/absolute/input.png"
    with pytest.raises(ValueError, match="Path untuk input_path harus relatif"):
        run.validate()

def test_checksum_required_if_artifact_exists():
    run = get_valid_run()
    # Path is present but we remove it from lineage
    del run.artifacts.artifact_lineage["raw_model_output"]
    with pytest.raises(ValueError, match="Checksum wajib untuk artifact raw_model_output karena path tersedia."):
        run.validate()
        
    run = get_valid_run()
    run.artifacts.artifact_lineage["raw_model_output"].sha256 = ""
    with pytest.raises(ValueError, match="Checksum sha256 wajib untuk artifact raw_model_output."):
        run.validate()

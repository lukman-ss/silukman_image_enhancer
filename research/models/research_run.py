import json
import math
from dataclasses import dataclass, field, asdict
from typing import Optional, Dict, Any, List
from pathlib import Path


def _sanitize_float(val: Any) -> Any:
    """Konversi NaN atau Infinity menjadi None (null di JSON)."""
    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            return None
    return val


def _validate_relative_path(path_str: Optional[str], field_name: str) -> None:
    """Pastikan path adalah relatif, bukan absolut (mengandung root seperti '/' atau 'C:')."""
    if not path_str:
        return
    p = Path(path_str)
    if p.is_absolute() or path_str.startswith("/") or path_str.startswith("\\"):
        raise ValueError(f"Path untuk {field_name} harus relatif, got absolute: {path_str}")


@dataclass
class ResearchIdentity:
    schema_version: str
    experiment_id: str
    run_id: str
    timestamp_utc: str
    git_commit: str
    git_dirty: bool
    config_hash: str
    seed: Optional[int]


@dataclass
class ResearchInput:
    image_id: str
    input_path: str
    input_sha256: str
    reference_path: Optional[str]
    reference_sha256: Optional[str]
    declared_category: Optional[str]
    detected_category: Optional[str]
    width: int
    height: int
    color_mode: str
    has_alpha: bool
    degradation_type: Optional[str]
    degradation_parameters: Optional[Dict[str, Any]]
    requested_scale: int


@dataclass
class ResearchRouting:
    requested_preset: str
    resolved_preset: str
    routing_strategy: str
    routing_reason: str
    candidate_models: List[str]
    selected_model: str
    category_validation_result: Optional[Dict[str, Any]]


@dataclass
class ResearchExecution:
    requested_model: str
    actual_model: str
    model_sha256: Optional[str]
    requested_backend: str
    actual_backend: str
    execution_provider: str
    native_model_scale: int
    scale_adapter: Optional[str]
    strict_model_match: bool
    fallback_attempted: bool


@dataclass
class ArtifactLineageRecord:
    path: str
    sha256: str


@dataclass
class ResearchArtifacts:
    baseline_bicubic_path: Optional[str]
    baseline_lanczos_path: Optional[str]
    raw_model_output_path: Optional[str]
    scale_adapted_output_path: Optional[str]
    postprocessed_output_path: Optional[str]
    face_safe_output_path: Optional[str]
    final_user_output_path: Optional[str]
    final_output_source: Optional[str]
    artifact_lineage: Dict[str, ArtifactLineageRecord]

    def validate(self):
        for field_name in [
            "baseline_bicubic_path", "baseline_lanczos_path", "raw_model_output_path",
            "scale_adapted_output_path", "postprocessed_output_path",
            "face_safe_output_path", "final_user_output_path"
        ]:
            val = getattr(self, field_name)
            if val is not None:
                _validate_relative_path(val, field_name)
                # Ensure it exists in artifact_lineage and has a valid checksum
                # Wait, mapping path field name to artifact_lineage key might be tricky if keys are stage names,
                # e.g., 'raw_model_output' vs 'raw_model_output_path'. 
                # Let's assume artifact_lineage keys match the stage name (e.g., 'raw_model_output')
                stage_name = field_name.replace('_path', '')
                if stage_name not in self.artifact_lineage:
                    raise ValueError(f"Checksum wajib untuk artifact {stage_name} karena path tersedia.")
                if not self.artifact_lineage[stage_name].sha256:
                    raise ValueError(f"Checksum sha256 wajib untuk artifact {stage_name}.")
                _validate_relative_path(self.artifact_lineage[stage_name].path, f"artifact_lineage[{stage_name}].path")


@dataclass
class ResearchDecisions:
    quality_gate_enabled: bool
    production_gate_verdict: Optional[str]
    fallback_enabled: bool
    fallback_used: bool
    fallback_reason: Optional[str]

@dataclass
class ResearchEvaluation:
    research_quality_result: str
    research_verdict_policy: Dict[str, Any]


@dataclass
class ResearchPerformance:
    model_load_ms: Optional[float]
    warmup_ms: Optional[float]
    inference_ms: Optional[float]
    scale_adapter_ms: Optional[float]
    postprocessing_ms: Optional[float]
    face_processing_ms: Optional[float]
    quality_gate_ms: Optional[float]
    export_ms: Optional[float]
    total_ms: Optional[float]
    peak_ram_mb: Optional[float]
    peak_vram_mb: Optional[float]


@dataclass
class StageMetrics:
    independent_research_metrics: Dict[str, Any] = field(default_factory=dict)
    internal_gate_metrics: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None

@dataclass
class ResearchRun:
    identity: ResearchIdentity
    input: ResearchInput
    routing: ResearchRouting
    execution: ResearchExecution
    artifacts: ResearchArtifacts
    decisions: ResearchDecisions
    evaluation: ResearchEvaluation
    performance: ResearchPerformance
    metrics: Dict[str, StageMetrics]

    def validate(self):
        # Trigger nested validation
        _validate_relative_path(self.input.input_path, "input_path")
        _validate_relative_path(self.input.reference_path, "reference_path")
        self.artifacts.validate()
        
        if not self.identity.schema_version:
            raise ValueError("schema_version wajib ada.")

    def to_dict(self) -> Dict[str, Any]:
        self.validate()
        
        def sanitize_dict(d: dict) -> dict:
            sanitized = {}
            for k, v in d.items():
                if isinstance(v, dict):
                    sanitized[k] = sanitize_dict(v)
                elif isinstance(v, list):
                    sanitized[k] = [sanitize_dict(item) if isinstance(item, dict) else _sanitize_float(item) for item in v]
                else:
                    sanitized[k] = _sanitize_float(v)
            return sanitized
        
        return sanitize_dict(asdict(self))

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

"""Data models for Image Enchanter application layer."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Optional


class JobStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed_ai"
    COMPLETED_AI = "completed_ai"
    COMPLETED_AI_STRONG = "completed_ai_strong"
    COMPLETED_AI_MODERATE = "completed_ai_moderate"
    COMPLETED_AI_WEAK = "completed_ai_weak"
    COMPLETED_AI_NOT_BETTER_THAN_RESIZE = "completed_ai_not_better_than_resize"
    COMPLETED_AI_CLEANER_BUT_NOT_SHARPER = "completed_ai_cleaner_but_not_sharper"
    COMPLETED_AI_BEAUTIFY_ONLY = "completed_ai_beautify_only"
    COMPLETED_AI_FACE_TOO_PLASTIC = "completed_ai_face_too_plastic"
    COMPLETED_AI_FAILED_DUE_TO_INTERNAL_DOWNSCALE = "completed_ai_failed_due_to_internal_downscale"
    SAFE_RESIZE_OUTPUT = "safe_resize_output"
    COMPLETED_AI_MODEL_FALLBACK_USED = "completed_ai_model_fallback_used"
    COMPLETED_RESIZE_ONLY = "fallback_resize"
    COMPLETED_WITH_FALLBACK = "fallback_resize"
    FALLBACK_RESIZE = "fallback_resize"
    FAILED = "failed_runtime_error"
    FAILED_EXPORT_VALIDATION = "failed_export_validation"
    FAILED_MODEL_UNAVAILABLE = "failed_model_load"
    FAILED_BACKEND_ERROR = "failed_provider"
    FAILED_RUNTIME_ERROR = "failed_runtime_error"
    LEGACY_FAILED = "failed"
    CANCELLED = "cancelled"


class ProcessingMode(Enum):
    RESIZE_ONLY = "resize_only"
    AI_ENHANCE = "ai_enhance"
    AI_DENOISE_UPSCALE = "ai_denoise_upscale"
    AI_FACE_RESTORE = "ai_face_restore"
    AI_PHOTO_RESTORE = "ai_photo_restore"
    PREVIEW = "preview"


class EnhancementMode(Enum):
    PHOTO = "photo"
    ANIME = "anime"
    TEXT_UI = "text_ui"
    OLD_PHOTO = "old_photo"
    COMPRESSED_RECOVERY = "compressed_recovery"
    TRANSPARENT_PNG = "transparent_png"
    AUTO = "auto"


class OperationType(Enum):
    DENOISE = "denoise"
    DEBLUR = "deblur"
    ARTIFACT_REDUCTION = "artifact_reduction"
    UPSCALE = "upscale"
    SHARPEN = "sharpen"
    EDGE_ENHANCEMENT = "edge_enhancement"
    TEXTURE_RECOVERY = "texture_recovery"
    COLOR_CLEANUP = "color_cleanup"
    FACE_ENHANCE = "face_enhance"


class OutputFormat(Enum):
    PNG = "png"
    JPG = "jpg"
    WEBP = "webp"
    TIFF = "tiff"


class NamingMode(Enum):
    SUFFIX = "suffix"
    TIMESTAMP = "timestamp"
    CUSTOM_PATTERN = "custom_pattern"


class OverwriteMode(Enum):
    OVERWRITE = "overwrite"
    SUFFIX = "suffix"
    TIMESTAMP = "timestamp"


@dataclass
class Operation:
    op_type: OperationType
    strength: float = 1.0
    params: dict = field(default_factory=dict)


@dataclass
class PostProcessingConfig:
    """Configuration for post-AI enhancement processing."""
    detail_strength: float = 0.6  # 0.0 - 1.0, detail enhancement strength
    sharpen_strength: float = 0.6  # 0.0 - 1.0, sharpening strength
    noise_control_strength: float = 0.3  # 0.0 - 1.0, noise reduction strength
    edge_enhancement_strength: float = 0.5  # 0.0 - 1.0, edge enhancement strength
    skin_smoothing_strength: float = 0.0
    unsharp_radius: float = 0.9
    local_contrast_strength: float = 0.0
    edge_boost_strength: float = 0.0
    face_protection: bool = False
    beautify_strength: float = 0.0
    deblur_enabled: bool = False


@dataclass
class Preset:
    name: str
    operations: list[Operation]
    model_id: str
    enhancement_mode: EnhancementMode
    description: str = ""
    post_processing_config: Optional[PostProcessingConfig] = None
    model_candidates: list[str] = field(default_factory=list)
    preferred_backend: Optional[str] = None
    model_strategy: str = ""
    allow_model_fallback: bool = True
    allow_scale_adapter: bool = False
    fast_max_input_side: int = 0
    face_safe: bool = False
    region_processing: dict = field(default_factory=dict)


@dataclass
class Job:
    job_id: str
    source_path: Path
    preset: Preset
    scale_factor: int  # 1, 2, 4, 8
    enhancement_mode: EnhancementMode
    status: JobStatus = JobStatus.PENDING
    error_message: Optional[str] = None
    output_path: Optional[Path] = None
    created_at: datetime = field(default_factory=datetime.now)
    processing_mode: ProcessingMode = ProcessingMode.AI_ENHANCE
    strict_ai_mode: bool = True
    backend_selected: str = "auto"
    model_requested: str = "auto"


@dataclass
class ExportConfig:
    output_format: OutputFormat
    output_folder: Optional[Path]
    naming_mode: NamingMode
    custom_pattern: str = "{name}_enhanced"
    overwrite_mode: OverwriteMode = OverwriteMode.SUFFIX
    jpg_quality: int = 95
    preserve_exif: bool = True


@dataclass
class AnalysisResult:
    recommended_mode: EnhancementMode
    recommended_preset: Preset
    noise_level: float   # 0.0 - 1.0
    blur_level: float    # 0.0 - 1.0
    artifact_level: float  # 0.0 - 1.0
    has_faces: bool
    has_thin_text: bool
    image_type: str      # "photo" | "anime" | "text"
    face_count: int = 0


@dataclass
class MemoryEstimate:
    estimated_ram_mb: float
    estimated_vram_mb: float
    estimated_output_size_mb: float
    exceeds_threshold: bool
    recommendation: str


@dataclass
class TileConfig:
    auto_tile: bool = True
    tile_size: int = 512   # pixels, manual override
    overlap: int = 32      # pixels, weighted blending overlap


@dataclass
class QualityReport:
    detail_score: float
    sharpness_score: float
    noise_score: float
    artifact_score: float
    naturalness_score: float
    color_score: float
    enhancement_score: float
    verdict: str
    notes: list[str] = field(default_factory=list)
    sharpness_delta: Optional[float] = None
    edge_detail_delta: Optional[float] = None
    texture_delta: Optional[float] = None
    # Anti-plastic face guard fields
    skin_texture_loss: Optional[float] = None
    face_naturalness: Optional[float] = None
    wrong_mode_detected: Optional[bool] = None
    # Routing diagnostic fields
    detected_image_type: Optional[str] = None
    requested_enhancement_mode: Optional[str] = None
    resolved_enhancement_mode: Optional[str] = None
    mode_override_applied: Optional[bool] = None
    mode_override_reason: Optional[str] = None


@dataclass
class ArtifactRecord:
    stage_name: str
    width: int
    height: int
    color_mode: str
    has_alpha: bool
    created: datetime = field(default_factory=datetime.now)
    path: Optional[Path] = None
    sha256: Optional[str] = None
    source_stage: Optional[str] = None
    transformation: Optional[str] = None
    failure_reason: Optional[str] = None
    data: Optional[object] = field(default=None, repr=False)  # holds the actual numpy array temporarily


@dataclass
class LineageMetadata:
    model_used: Optional[str] = None
    model_file: Optional[str] = None
    model_checksum: Optional[str] = None
    backend: Optional[str] = None
    execution_provider: Optional[str] = None
    scale_native: int = 1
    scale_requested: int = 1
    scale_adapter: Optional[str] = None
    post_processing_applied: list[str] = field(default_factory=list)
    fallback_applied: Optional[str] = None
    final_output_source: Optional[str] = None


@dataclass
class PipelineArtifacts:
    input_image: Optional[ArtifactRecord] = None
    baseline_bicubic: Optional[ArtifactRecord] = None
    baseline_lanczos: Optional[ArtifactRecord] = None
    raw_model_output: Optional[ArtifactRecord] = None
    scale_adapted_output: Optional[ArtifactRecord] = None
    postprocessed_output: Optional[ArtifactRecord] = None
    face_safe_output: Optional[ArtifactRecord] = None
    final_user_output: Optional[ArtifactRecord] = None
    lineage: LineageMetadata = field(default_factory=LineageMetadata)


@dataclass
class ResearchOptions:
    enabled: bool = False
    preserve_intermediate: bool = False
    disable_quality_gate: bool = False
    disable_postprocessing: bool = False
    disable_face_safe_processing: bool = False
    disable_fallback: bool = False
    strict_model: bool = False
    fail_on_model_fallback: bool = False
    fail_on_resize_fallback: bool = False
    fail_on_fallback: bool = False
    deterministic: bool = False
    seed: Optional[int] = None
    experiment_id: str = "default_exp"
    run_id: str = "default_run"
    output_root: Optional[Path] = None
    
    # Portrait Ablation Study Overrides
    ablation_face_safe_enabled: Optional[bool] = None
    ablation_baseline_weight: Optional[float] = None
    ablation_ai_weight: Optional[float] = None
    ablation_skin_mask_enabled: Optional[bool] = None
    ablation_eye_region_enhancement_enabled: Optional[bool] = None
    ablation_sharpening_enabled: Optional[bool] = None
    ablation_anti_plastic_guard_enabled: Optional[bool] = None

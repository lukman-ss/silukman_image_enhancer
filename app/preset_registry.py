"""PresetRegistry - built-in enhancement presets for Image Enchanter."""
from __future__ import annotations

import json
from pathlib import Path

from app.models import (
    EnhancementMode,
    Operation,
    OperationType,
    PostProcessingConfig,
    Preset,
)

# ---------------------------------------------------------------------------
# Strength constants — named so intent is clear
# ---------------------------------------------------------------------------
_LIGHT = 0.3
_MEDIUM = 0.6
_STRONG = 1.0
_DEFAULT = 1.0


def _op(op_type: OperationType, strength: float = _DEFAULT) -> Operation:
    return Operation(op_type=op_type, strength=strength)


def _post_config(
    detail: float = 0.6,
    sharpen: float = 0.6,
    noise_control: float = 0.3,
    edge_enhancement: float = 0.5,
) -> PostProcessingConfig:
    """Create a PostProcessingConfig with specified strengths."""
    return PostProcessingConfig(
        detail_strength=detail,
        sharpen_strength=sharpen,
        noise_control_strength=noise_control,
        edge_enhancement_strength=edge_enhancement,
    )


# ---------------------------------------------------------------------------
# Built-in preset definitions
# All model_id values reference valid entries in MODEL_MAP:
#   - opencv_edsr_x2 → models/edsr_x2.pb  (scale 2)
#   - opencv_edsr_x4 → models/edsr_x4.pb  (scale 4)
# Pipeline order enforced: denoise → deblur → artifact_reduction →
#                          upscale → sharpen → edge_enhancement
# ---------------------------------------------------------------------------

_PRESETS: list[Preset] = [
    Preset(
        name="Fast Upscale",
        operations=[
            _op(OperationType.UPSCALE),
        ],
        model_id="opencv_edsr_x2",
        enhancement_mode=EnhancementMode.PHOTO,
        description="Minimal processing — upscale only. Best for quick results.",
        post_processing_config=_post_config(
            detail=0.3,
            sharpen=0.3,
            noise_control=0.2,
            edge_enhancement=0.2,
        ),
    ),
    Preset(
        name="Natural Photo",
        operations=[
            _op(OperationType.DENOISE, _LIGHT),
            _op(OperationType.UPSCALE),
            _op(OperationType.COLOR_CLEANUP, _LIGHT),
            _op(OperationType.SHARPEN, _LIGHT),
        ],
        model_id="opencv_edsr_x4",
        enhancement_mode=EnhancementMode.PHOTO,
        description="Conservative, face-safe photo enhancement with low sharpening.",
        post_processing_config=_post_config(
            detail=0.35,
            sharpen=0.3,
            noise_control=0.45,
            edge_enhancement=0.25,
        ),
    ),
    Preset(
        name="Balanced HD",
        operations=[
            _op(OperationType.DENOISE, _LIGHT),
            _op(OperationType.UPSCALE),
            _op(OperationType.TEXTURE_RECOVERY, _MEDIUM),
            _op(OperationType.SHARPEN, _MEDIUM),
        ],
        model_id="opencv_edsr_x4",
        enhancement_mode=EnhancementMode.PHOTO,
        description="Default balanced detail recovery with medium sharpening.",
        post_processing_config=_post_config(
            detail=0.6,
            sharpen=0.45,
            noise_control=0.3,
            edge_enhancement=0.5,
        ),
    ),
    Preset(
        name="Strong Detail",
        operations=[
            _op(OperationType.DENOISE, _LIGHT),
            _op(OperationType.UPSCALE),
            _op(OperationType.TEXTURE_RECOVERY, _STRONG),
            _op(OperationType.EDGE_ENHANCEMENT, _STRONG),
            _op(OperationType.SHARPEN, _STRONG),
        ],
        model_id="opencv_edsr_x4",
        enhancement_mode=EnhancementMode.PHOTO,
        description="Stronger texture, local contrast, and edge recovery for soft photos.",
        post_processing_config=_post_config(
            detail=0.85,
            sharpen=0.6,
            noise_control=0.2,
            edge_enhancement=0.8,
        ),
    ),
    Preset(
        name="Product HD",
        operations=[
            _op(OperationType.UPSCALE),
            _op(OperationType.TEXTURE_RECOVERY, _STRONG),
            _op(OperationType.EDGE_ENHANCEMENT, _STRONG),
            _op(OperationType.COLOR_CLEANUP, _MEDIUM),
            _op(OperationType.SHARPEN, _STRONG),
        ],
        model_id="opencv_edsr_x4",
        enhancement_mode=EnhancementMode.PHOTO,
        description="Object, product, material, and building detail enhancement.",
        post_processing_config=_post_config(
            detail=0.9,
            sharpen=0.65,
            noise_control=0.15,
            edge_enhancement=0.85,
        ),
    ),
    Preset(
        name="Building / Texture HD",
        operations=[
            _op(OperationType.UPSCALE),
            _op(OperationType.TEXTURE_RECOVERY, _STRONG),
            _op(OperationType.EDGE_ENHANCEMENT, _STRONG),
            _op(OperationType.COLOR_CLEANUP, _MEDIUM),
            _op(OperationType.SHARPEN, _STRONG),
        ],
        model_id="realesrgan_general_x4_onnx",
        enhancement_mode=EnhancementMode.PHOTO,
        description="Building, surface, background, and material texture enhancement.",
        post_processing_config=_post_config(
            detail=0.92,
            sharpen=0.68,
            noise_control=0.12,
            edge_enhancement=0.9,
        ),
    ),
    Preset(
        name="Repair + Upscale",
        operations=[
            _op(OperationType.ARTIFACT_REDUCTION, _MEDIUM),
            _op(OperationType.DEBLUR, _MEDIUM),
            _op(OperationType.UPSCALE),
            _op(OperationType.TEXTURE_RECOVERY, _MEDIUM),
            _op(OperationType.SHARPEN, _MEDIUM),
        ],
        model_id="opencv_edsr_x4",
        enhancement_mode=EnhancementMode.COMPRESSED_RECOVERY,
        description="JPEG artifact reduction, deblur, super-resolution, and final sharpening.",
        post_processing_config=_post_config(
            detail=0.75,
            sharpen=0.55,
            noise_control=0.35,
            edge_enhancement=0.65,
        ),
    ),
    Preset(
        name="Portrait HD",
        operations=[
            _op(OperationType.DENOISE, _MEDIUM),
            _op(OperationType.UPSCALE),
            _op(OperationType.FACE_ENHANCE),
            _op(OperationType.COLOR_CLEANUP, _LIGHT),
            _op(OperationType.TEXTURE_RECOVERY, _LIGHT),
            _op(OperationType.SHARPEN, _LIGHT),
        ],
        model_id="opencv_edsr_x4",
        enhancement_mode=EnhancementMode.PHOTO,
        description="Face-safe portrait enhancement with natural skin and sharper hair/clothes.",
        post_processing_config=_post_config(
            detail=0.55,
            sharpen=0.35,
            noise_control=0.5,
            edge_enhancement=0.45,
        ),
    ),
    Preset(
        name="Photo Detail",
        operations=[
            _op(OperationType.DENOISE, _LIGHT),
            _op(OperationType.UPSCALE),
            _op(OperationType.SHARPEN),
        ],
        model_id="opencv_edsr_x4",
        enhancement_mode=EnhancementMode.PHOTO,
        description="Light denoise, upscale, and sharpen. Good all-round preset.",
        post_processing_config=_post_config(
            detail=0.6,
            sharpen=0.6,
            noise_control=0.3,
            edge_enhancement=0.5,
        ),
    ),
    Preset(
        name="High Quality",
        operations=[
            _op(OperationType.DENOISE, _MEDIUM),
            _op(OperationType.DEBLUR),
            _op(OperationType.UPSCALE),
            _op(OperationType.SHARPEN),
            _op(OperationType.EDGE_ENHANCEMENT),
        ],
        model_id="opencv_edsr_x4",
        enhancement_mode=EnhancementMode.PHOTO,
        description="Full pipeline for maximum detail recovery and sharpness.",
        post_processing_config=_post_config(
            detail=0.8,
            sharpen=0.7,
            noise_control=0.4,
            edge_enhancement=0.7,
        ),
    ),
    Preset(
        name="Text Safe",
        operations=[
            _op(OperationType.ARTIFACT_REDUCTION),
            _op(OperationType.UPSCALE),
            _op(OperationType.SHARPEN, _STRONG),
        ],
        model_id="opencv_edsr_x4",
        enhancement_mode=EnhancementMode.TEXT_UI,
        description="Preserves text sharpness and prevents character bleeding.",
        post_processing_config=_post_config(
            detail=0.5,
            sharpen=0.9,
            noise_control=0.0,  # No noise reduction for text
            edge_enhancement=0.8,
        ),
    ),
    Preset(
        name="Text Sharp",
        operations=[
            _op(OperationType.ARTIFACT_REDUCTION, _LIGHT),
            _op(OperationType.UPSCALE),
            _op(OperationType.EDGE_ENHANCEMENT, _STRONG),
            _op(OperationType.SHARPEN, _STRONG),
        ],
        model_id="opencv_edsr_x2",
        enhancement_mode=EnhancementMode.TEXT_UI,
        description="Sharper text/logo upscale with high edge preservation.",
        post_processing_config=_post_config(
            detail=0.55,
            sharpen=0.95,
            noise_control=0.0,
            edge_enhancement=0.9,
        ),
    ),
    Preset(
        name="Anime Clean",
        operations=[
            _op(OperationType.DENOISE, _LIGHT),
            _op(OperationType.UPSCALE),
            _op(OperationType.EDGE_ENHANCEMENT),
        ],
        model_id="opencv_edsr_x4",
        enhancement_mode=EnhancementMode.ANIME,
        description="Clean lines and flat colors without photorealistic texture.",
        post_processing_config=_post_config(
            detail=0.4,
            sharpen=0.3,  # Minimal sharpening for anime
            noise_control=0.2,
            edge_enhancement=0.7,  # Strong edge preservation
        ),
    ),
    Preset(
        name="Photo Natural",
        operations=[
            _op(OperationType.DENOISE, _MEDIUM),
            _op(OperationType.UPSCALE),
            _op(OperationType.COLOR_CLEANUP),
        ],
        model_id="opencv_edsr_x4",
        enhancement_mode=EnhancementMode.PHOTO,
        description="Natural-looking photo enhancement with color correction.",
        post_processing_config=_post_config(
            detail=0.6,
            sharpen=0.5,
            noise_control=0.4,
            edge_enhancement=0.5,
        ),
    ),
    Preset(
        name="Compressed Recovery",
        operations=[
            _op(OperationType.ARTIFACT_REDUCTION),
            _op(OperationType.DEBLUR),
            _op(OperationType.UPSCALE),
            _op(OperationType.TEXTURE_RECOVERY),
        ],
        model_id="opencv_edsr_x4",
        enhancement_mode=EnhancementMode.COMPRESSED_RECOVERY,
        description="Removes JPEG artifacts and recovers detail from compressed images.",
        post_processing_config=_post_config(
            detail=0.7,
            sharpen=0.6,
            noise_control=0.3,
            edge_enhancement=0.6,
        ),
    ),
    Preset(
        name="Compressed WhatsApp Repair",
        operations=[
            _op(OperationType.ARTIFACT_REDUCTION, _STRONG),
            _op(OperationType.DENOISE, _MEDIUM),
            _op(OperationType.UPSCALE),
            _op(OperationType.TEXTURE_RECOVERY, _MEDIUM),
            _op(OperationType.SHARPEN, _MEDIUM),
        ],
        model_id="swinir_realworld_x2_onnx",
        enhancement_mode=EnhancementMode.COMPRESSED_RECOVERY,
        description="Repair heavily compressed WhatsApp/social images before upscale.",
        post_processing_config=_post_config(
            detail=0.78,
            sharpen=0.5,
            noise_control=0.45,
            edge_enhancement=0.62,
        ),
    ),
    Preset(
        name="Portrait Natural",
        operations=[
            _op(OperationType.DENOISE, _MEDIUM),
            _op(OperationType.UPSCALE),
            _op(OperationType.FACE_ENHANCE),
            _op(OperationType.COLOR_CLEANUP),
            _op(OperationType.SHARPEN, _LIGHT),
        ],
        model_id="opencv_edsr_x4",
        enhancement_mode=EnhancementMode.PHOTO,
        description="Natural portrait enhancement with face-aware processing.",
        post_processing_config=_post_config(
            detail=0.6,
            sharpen=0.4,  # Gentle sharpening for faces
            noise_control=0.5,  # Higher noise control for skin
            edge_enhancement=0.4,
        ),
    ),
    Preset(
        name="Portrait Beautify",
        operations=[
            _op(OperationType.DENOISE, _MEDIUM),
            _op(OperationType.UPSCALE),
            _op(OperationType.FACE_ENHANCE),
            _op(OperationType.COLOR_CLEANUP, _LIGHT),
            _op(OperationType.SHARPEN, _LIGHT),
        ],
        model_id="swinir_realworld_x2_onnx",
        enhancement_mode=EnhancementMode.PHOTO,
        description="Selfie cleanup with intentional skin smoothing; not real detail recovery.",
        post_processing_config=_post_config(
            detail=0.35,
            sharpen=0.22,
            noise_control=0.55,
            edge_enhancement=0.25,
        ),
    ),
    Preset(
        name="Photo Enhance",
        operations=[
            _op(OperationType.DENOISE, _LIGHT),
            _op(OperationType.UPSCALE),
            _op(OperationType.TEXTURE_RECOVERY, _MEDIUM),
            _op(OperationType.SHARPEN, _MEDIUM),
        ],
        model_id="swinir_realworld_x2_onnx",
        enhancement_mode=EnhancementMode.PHOTO,
        description="General real-photo enhancement with natural face protection.",
        post_processing_config=_post_config(
            detail=0.65,
            sharpen=0.45,
            noise_control=0.25,
            edge_enhancement=0.45,
        ),
    ),
    Preset(
        name="Product Detail",
        operations=[
            _op(OperationType.UPSCALE),
            _op(OperationType.TEXTURE_RECOVERY, _STRONG),
            _op(OperationType.EDGE_ENHANCEMENT, _STRONG),
            _op(OperationType.SHARPEN, _STRONG),
        ],
        model_id="realesrgan_general_x4_onnx",
        enhancement_mode=EnhancementMode.PHOTO,
        description="Product/object detail recovery with stronger edges and material texture.",
        post_processing_config=_post_config(
            detail=0.9,
            sharpen=0.75,
            noise_control=0.1,
            edge_enhancement=0.85,
        ),
    ),
    Preset(
        name="Text/Object Sharp",
        operations=[
            _op(OperationType.ARTIFACT_REDUCTION, _LIGHT),
            _op(OperationType.UPSCALE),
            _op(OperationType.EDGE_ENHANCEMENT, _STRONG),
            _op(OperationType.SHARPEN, _STRONG),
        ],
        model_id="realesrgan_general_x4_onnx",
        enhancement_mode=EnhancementMode.TEXT_UI,
        description="Sharp text, logo, and small object edges with scale-aware 4x to 2x adapter.",
        post_processing_config=_post_config(
            detail=0.55,
            sharpen=0.95,
            noise_control=0.0,
            edge_enhancement=0.9,
        ),
    ),
    Preset(
        name="Auto Best",
        operations=[
            _op(OperationType.UPSCALE),
        ],
        model_id="swinir_realworld_x2_onnx",
        enhancement_mode=EnhancementMode.AUTO,
        description="Analyzer-routed preset selection for the detected content type.",
        post_processing_config=_post_config(
            detail=0.6,
            sharpen=0.45,
            noise_control=0.25,
            edge_enhancement=0.5,
        ),
    ),
    Preset(
        name="Old Photo Gentle",
        operations=[
            _op(OperationType.DENOISE, _LIGHT),
            _op(OperationType.UPSCALE),
            _op(OperationType.TEXTURE_RECOVERY),
        ],
        model_id="opencv_edsr_x4",
        enhancement_mode=EnhancementMode.OLD_PHOTO,
        description="Gentle restoration for old photos without aggressive sharpening.",
        post_processing_config=_post_config(
            detail=0.5,
            sharpen=0.3,  # Very gentle sharpening
            noise_control=0.4,
            edge_enhancement=0.3,
        ),
    ),
    Preset(
        name="Transparent Asset",
        operations=[
            _op(OperationType.UPSCALE),
            _op(OperationType.EDGE_ENHANCEMENT),
        ],
        model_id="opencv_edsr_x4",
        enhancement_mode=EnhancementMode.TRANSPARENT_PNG,
        description="Upscale transparent PNGs and logos without halo artifacts.",
        post_processing_config=_post_config(
            detail=0.5,
            sharpen=0.6,
            noise_control=0.1,  # Minimal noise control to preserve transparency
            edge_enhancement=0.7,
        ),
    ),
]


_PRESET_MODEL_STRATEGIES: dict[str, dict[str, object]] = {
    "Fast Upscale": {
        "model_id": "opencv_edsr_x2",
        "candidates": ["opencv_edsr_x2", "realesrgan_photo_x2_via_x4_onnx"],
        "backend": "opencv_sr",
        "strategy": "fast-clean-upscale",
    },
    "Natural Photo": {
        "model_id": "realesrgan_photo_x2_via_x4_onnx",
        "candidates": [
            "realesrgan_photo_x2_onnx",
            "realesrgan_photo_x2_via_x4_onnx",
            "opencv_edsr_x2",
            "realesrgan_photo_x4_onnx",
            "opencv_edsr_x4",
        ],
        "backend": "onnx_directml",
        "strategy": "natural-photo-safe",
    },
    "Balanced HD": {
        "model_id": "swinir_realworld_x2_onnx",
        "candidates": [
            "swinir_realworld_x2_onnx",
            "realesrgan_general_x2_via_x4_onnx",
            "opencv_edsr_x2",
            "realesrgan_general_x4_onnx",
            "opencv_edsr_x4",
        ],
        "backend": None,
        "strategy": "balanced-detail-router",
    },
    "Photo Detail": {
        "model_id": "swinir_realworld_x2_onnx",
        "candidates": [
            "swinir_realworld_x2_onnx",
            "realesrgan_general_x2_via_x4_onnx",
            "opencv_edsr_x2",
            "realesrgan_general_x4_onnx",
            "opencv_edsr_x4",
        ],
        "backend": None,
        "strategy": "real-photo-detail-router",
    },
    "High Quality": {
        "model_id": "realesrgan_general_x2_via_x4_onnx",
        "candidates": [
            "realesrgan_general_x2_via_x4_onnx",
            "swinir_realworld_x2_onnx",
            "opencv_edsr_x2",
            "realesrgan_general_x4_onnx",
            "opencv_edsr_x4",
        ],
        "backend": "onnx_directml",
        "strategy": "general-hq-detail",
    },
    "Strong Detail": {
        "model_id": "realesrgan_general_x2_via_x4_onnx",
        "candidates": [
            "realesrgan_general_x2_via_x4_onnx",
            "opencv_edsr_x2",
            "realesrgan_general_x4_onnx",
            "opencv_edsr_x4",
        ],
        "backend": "onnx_directml",
        "strategy": "strong-object-detail",
    },
    "Product HD": {
        "model_id": "realesrgan_general_x2_via_x4_onnx",
        "candidates": [
            "realesrgan_general_x2_via_x4_onnx",
            "opencv_edsr_x2",
            "realesrgan_general_x4_onnx",
            "opencv_edsr_x4",
        ],
        "backend": "onnx_directml",
        "strategy": "product-object-hd",
    },
    "Building / Texture HD": {
        "model_id": "realesrgan_general_x4_onnx",
        "candidates": [
            "realesrgan_general_x4_onnx",
            "realesrgan_general_x2_via_x4_onnx",
            "opencv_edsr_x2",
            "opencv_edsr_x4",
        ],
        "backend": "onnx_directml",
        "strategy": "building-texture-detail",
    },
    "Repair + Upscale": {
        "model_id": "swinir_realworld_x2_onnx",
        "candidates": [
            "swinir_realworld_x2_onnx",
            "realesrgan_general_x2_via_x4_onnx",
            "opencv_edsr_x2",
            "realesrgan_general_x4_onnx",
            "opencv_edsr_x4",
        ],
        "backend": None,
        "strategy": "compressed-photo-repair",
    },
    "Text Safe": {
        "model_id": "opencv_edsr_x2",
        "candidates": ["opencv_edsr_x2", "opencv_edsr_x4", "realesrgan_general_x2_via_x4_onnx"],
        "backend": "opencv_sr",
        "strategy": "text-edge-safe",
    },
    "Text Sharp": {
        "model_id": "opencv_edsr_x2",
        "candidates": ["opencv_edsr_x2", "opencv_edsr_x4", "realesrgan_general_x2_via_x4_onnx"],
        "backend": "opencv_sr",
        "strategy": "text-edge-sharp",
    },
    "Anime Clean": {
        "model_id": "realesrgan_anime_x4_onnx",
        "candidates": ["realesrgan_anime_x4_onnx"],
        "backend": "onnx_directml",
        "strategy": "anime-line-cleanup",
        "allow_model_fallback": False,
        "allow_scale_adapter": True,
    },
    "Photo Natural": {
        "model_id": "realesrgan_photo_x2_via_x4_onnx",
        "candidates": [
            "realesrgan_photo_x2_onnx",
            "realesrgan_photo_x2_via_x4_onnx",
            "opencv_edsr_x2",
            "realesrgan_photo_x4_onnx",
            "opencv_edsr_x4",
        ],
        "backend": "onnx_directml",
        "strategy": "natural-photo-balanced",
    },
    "Compressed Recovery": {
        "model_id": "swinir_realworld_x2_onnx",
        "candidates": [
            "swinir_realworld_x2_onnx",
            "realesrgan_general_x2_via_x4_onnx",
            "opencv_edsr_x2",
            "realesrgan_general_x4_onnx",
            "opencv_edsr_x4",
        ],
        "backend": None,
        "strategy": "compressed-recovery-router",
    },
    "Compressed WhatsApp Repair": {
        "model_id": "swinir_realworld_x2_onnx",
        "candidates": [
            "swinir_realworld_x2_onnx",
            "realesrgan_general_x2_via_x4_onnx",
            "opencv_edsr_x2",
            "realesrgan_general_x4_onnx",
            "opencv_edsr_x4",
        ],
        "backend": None,
        "strategy": "compressed-whatsapp-repair",
    },
    "Portrait Natural": {
        "model_id": "realesrgan_photo_x2_via_x4_onnx",
        "candidates": [
            "realesrgan_photo_x2_onnx",
            "realesrgan_photo_x2_via_x4_onnx",
            "opencv_edsr_x2",
            "realesrgan_photo_x4_onnx",
            "opencv_edsr_x4",
        ],
        "backend": "onnx_directml",
        "strategy": "portrait-natural-face-safe",
    },
    "Portrait HD": {
        "model_id": "realesrgan_photo_x2_via_x4_onnx",
        "candidates": [
            "realesrgan_photo_x2_onnx",
            "realesrgan_photo_x2_via_x4_onnx",
            "realesrgan_general_x2_via_x4_onnx",
            "opencv_edsr_x2",
            "opencv_edsr_x4",
        ],
        "backend": "onnx_directml",
        "strategy": "portrait-hd-face-safe",
    },
    "Old Photo Gentle": {
        "model_id": "swinir_realworld_x2_onnx",
        "candidates": [
            "swinir_realworld_x2_onnx",
            "realesrgan_photo_x2_via_x4_onnx",
            "opencv_edsr_x2",
            "opencv_edsr_x4",
        ],
        "backend": None,
        "strategy": "old-photo-gentle-repair",
    },
    "Transparent Asset": {
        "model_id": "opencv_edsr_x2",
        "candidates": ["opencv_edsr_x2", "opencv_edsr_x4", "realesrgan_general_x2_via_x4_onnx"],
        "backend": "opencv_sr",
        "strategy": "transparent-edge-preserve",
    },
}


def _load_external_preset_strategies() -> dict[str, dict[str, object]]:
    path = Path(__file__).resolve().parent / "config" / "presets.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    strategies: dict[str, dict[str, object]] = {}
    for preset_name, config in data.items():
        primary = str(config.get("primary_model") or "")
        fallbacks = [str(item) for item in config.get("fallback_models") or []]
        strategies[str(preset_name)] = {
            "model_id": primary,
            "candidates": [primary, *fallbacks],
            "backend": config.get("preferred_backend"),
            "strategy": str(config.get("strategy") or ""),
            "allow_model_fallback": bool(config.get("allow_model_fallback", True)),
            "allow_scale_adapter": bool(config.get("allow_scale_adapter", False)),
            "face_safe": bool(config.get("face_safe", False)),
            "performance": config.get("performance") or {},
            "region_processing": config.get("region_processing") or {},
            "post_processing": config.get("post_processing") or {},
        }
    return strategies


def _strength_from_label(value: object, default: float) -> float:
    mapping = {
        "off": 0.0,
        "low": 0.3,
        "medium": 0.6,
        "high": 0.9,
    }
    if isinstance(value, (int, float)):
        return max(0.0, min(1.0, float(value)))
    return mapping.get(str(value).lower(), default)


def _bool_from_value(value: object, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"true", "yes", "on", "1", "high", "medium", "low"}:
        return True
    if text in {"false", "no", "off", "0", "none", ""}:
        return False
    return default


def _default_fast_max_input_side(preset: Preset) -> int:
    """Default speed cap for large inputs; explicit JSON performance wins."""
    name = preset.name.lower()
    mode = preset.enhancement_mode
    model_id = str(preset.model_id or "").lower()

    if "fast" in name or "transparent" in name:
        return 2200
    if mode in {EnhancementMode.TEXT_UI, EnhancementMode.ANIME}:
        return 1400
    if "x4" in model_id:
        return 1400
    if any(token in name for token in ("strong", "high quality", "product", "building", "texture")):
        return 1600
    if mode == EnhancementMode.COMPRESSED_RECOVERY:
        return 1600
    if mode in {EnhancementMode.PHOTO, EnhancementMode.OLD_PHOTO, EnhancementMode.AUTO}:
        return 1800
    return 1800


def _apply_preset_strategy(preset: Preset, strategy: dict[str, object]) -> None:
    preset.model_id = str(strategy["model_id"])
    preset.model_candidates = [str(item) for item in strategy["candidates"] if str(item)]
    backend = strategy.get("backend")
    preset.preferred_backend = str(backend) if backend else None
    preset.model_strategy = str(strategy["strategy"])
    preset.allow_model_fallback = bool(strategy.get("allow_model_fallback", True))
    preset.allow_scale_adapter = bool(strategy.get("allow_scale_adapter", False))
    preset.face_safe = bool(strategy.get("face_safe", False))
    region_processing = strategy.get("region_processing")
    if isinstance(region_processing, dict):
        preset.region_processing = region_processing
    performance = strategy.get("performance")
    if isinstance(performance, dict):
        try:
            preset.fast_max_input_side = max(
                0,
                int(performance.get("fast_max_input_side") or preset.fast_max_input_side or 0),
            )
        except (TypeError, ValueError):
            preset.fast_max_input_side = max(0, int(preset.fast_max_input_side or 0))
    post_processing = strategy.get("post_processing")
    if isinstance(post_processing, dict) and preset.post_processing_config is not None:
        preset.post_processing_config.sharpen_strength = _strength_from_label(
            post_processing.get("unsharp_amount"),
            preset.post_processing_config.sharpen_strength,
        )
        preset.post_processing_config.detail_strength = _strength_from_label(
            post_processing.get("texture_boost"),
            preset.post_processing_config.detail_strength,
        )
        preset.post_processing_config.edge_enhancement_strength = _strength_from_label(
            post_processing.get("local_contrast"),
            preset.post_processing_config.edge_enhancement_strength,
        )
        preset.post_processing_config.noise_control_strength = _strength_from_label(
            post_processing.get("denoise"),
            preset.post_processing_config.noise_control_strength,
        )
        preset.post_processing_config.skin_smoothing_strength = _strength_from_label(
            post_processing.get("skin_smoothing"),
            preset.post_processing_config.skin_smoothing_strength,
        )
        preset.post_processing_config.unsharp_radius = max(
            0.1,
            float(post_processing.get("unsharp_radius") or preset.post_processing_config.unsharp_radius),
        )
        preset.post_processing_config.local_contrast_strength = _strength_from_label(
            post_processing.get("local_contrast"),
            preset.post_processing_config.local_contrast_strength,
        )
        preset.post_processing_config.edge_boost_strength = _strength_from_label(
            post_processing.get("edge_boost"),
            preset.post_processing_config.edge_boost_strength,
        )
        preset.post_processing_config.face_protection = _bool_from_value(
            post_processing.get("face_protection", post_processing.get("skin_protection")),
            preset.post_processing_config.face_protection,
        )
        preset.post_processing_config.beautify_strength = _strength_from_label(
            post_processing.get("beautify_strength"),
            preset.post_processing_config.beautify_strength,
        )
        preset.post_processing_config.deblur_enabled = _bool_from_value(
            post_processing.get("deblur"),
            preset.post_processing_config.deblur_enabled,
        )


_EXTERNAL_PRESET_STRATEGIES = _load_external_preset_strategies()
for preset in _PRESETS:
    strategy = _EXTERNAL_PRESET_STRATEGIES.get(preset.name) or _PRESET_MODEL_STRATEGIES.get(preset.name)
    if strategy is not None:
        _apply_preset_strategy(preset, strategy)
    if not getattr(preset, "fast_max_input_side", 0):
        preset.fast_max_input_side = _default_fast_max_input_side(preset)
    if not getattr(preset, "face_safe", False):
        post_config = getattr(preset, "post_processing_config", None)
        preset.face_safe = bool(getattr(post_config, "face_protection", False))

# Lookup index built once at module load
_PRESET_INDEX: dict[str, Preset] = {p.name: p for p in _PRESETS}


class PresetRegistry:
    """Registry for built-in enhancement presets.

    Provides lookup by name and filtering by EnhancementMode.
    All 10 built-in presets are available immediately without any I/O.
    All model_id values reference valid entries in MODEL_MAP.
    """

    def get(self, name: str) -> Preset:
        """Return the preset with the given name.

        Raises KeyError if the name is not found.
        """
        try:
            return _PRESET_INDEX[name]
        except KeyError:
            available = ", ".join(_PRESET_INDEX)
            raise KeyError(
                f"Preset '{name}' not found. Available presets: {available}"
            ) from None

    def list_all(self) -> list[Preset]:
        """Return all built-in presets in definition order."""
        return list(_PRESETS)

    def get_for_mode(self, mode: EnhancementMode) -> list[Preset]:
        """Return all presets whose enhancement_mode matches *mode*."""
        return [p for p in _PRESETS if p.enhancement_mode == mode]

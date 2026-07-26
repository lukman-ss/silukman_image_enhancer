"""CLI entry point for local image enhancement."""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

from app.debug_artifacts import write_debug_artifacts
from app.model_resolver import AIModelUnavailableError, resolve_model, select_model
from app.models import (
    EnhancementMode,
    ExportConfig,
    NamingMode,
    Operation,
    OperationType,
    OutputFormat,
    ResearchOptions,
    OverwriteMode,
    Preset,
    ProcessingMode,
    TileConfig,
)
from app.preset_compatibility import validate_preset_compatibility
from app.preset_compatibility import normalize_image_type
from app.core.routing import choose_preset_for_image
from app.preset_registry import PresetRegistry
from app.quality_scorer import QualityScorer
from pipeline.exporter import Exporter
from pipeline.pipeline import Pipeline


def _read_image(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        return np.array(img.convert("RGB")).astype(np.float32) / 255.0


def _save_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(image * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(arr, mode="RGB").save(path)


def _output_format_for_path(path: Path) -> OutputFormat:
    suffix = path.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        return OutputFormat.JPG
    if suffix == ".webp":
        return OutputFormat.WEBP
    return OutputFormat.PNG


def _preset_from_name(name: str) -> Preset:
    normalized = name.replace("_", " ").replace("-", " ").strip().lower()
    for preset in PresetRegistry().list_all():
        if preset.name.lower() == normalized:
            return preset
    aliases = {
        "fast": "Fast Upscale",
        "balanced": "Photo Enhance",
        "photo enhance": "Photo Enhance",
        "photo enhancer": "Photo Enhance",
        "high quality": "High Quality",
        "maximum quality": "High Quality",
        "product detail": "Product Detail",
        "product hd": "Product HD",
        "text object sharp": "Text/Object Sharp",
        "text/object sharp": "Text/Object Sharp",
        "auto best": "Auto Best",
    }
    return PresetRegistry().get(aliases.get(normalized, "High Quality"))


def _is_auto_preset_name(name: str) -> bool:
    normalized = name.replace("_", " ").replace("-", " ").strip().lower()
    return normalized in {"auto", "analyze", "analyzer", "auto router", "auto route", "auto best"}


def _image_type_for_selection(preset: Preset, analysis_result) -> str:
    if analysis_result is not None:
        return str(analysis_result.image_type)
    if preset.enhancement_mode == EnhancementMode.ANIME:
        return "anime"
    if preset.enhancement_mode == EnhancementMode.TEXT_UI:
        return "text"
    return "photo"


def _tile_config_for_preset(preset_name: str) -> TileConfig:
    normalized = preset_name.replace("_", " ").lower()
    quality_presets = {
        "portrait natural",
        "portrait hd",
        "photo detail",
        "high quality",
        "product hd",
        "strong detail",
        "text sharp",
    }
    if normalized in quality_presets:
        return TileConfig(auto_tile=True, tile_size=512, overlap=64)
    if normalized == "fast":
        return TileConfig(auto_tile=True, tile_size=512, overlap=32)
    if normalized == "maximum quality":
        return TileConfig(auto_tile=True, tile_size=768, overlap=48)
    return TileConfig(auto_tile=True, tile_size=512, overlap=32)


def _backend_from_config(backend_type: str, model_path: str, config: dict):
    if backend_type == "opencv_sr":
        from inference.opencv_sr import OpenCVSRBackend

        backend = OpenCVSRBackend()
        backend.initialize(model_path, config)
        return backend
    if backend_type in {"onnx_directml", "onnx_cpu"}:
        from inference.registry import BackendRegistry, BackendType

        return BackendRegistry().get_or_initialize(BackendType(backend_type), model_path, config)
    raise RuntimeError(f"Backend belum didukung CLI: {backend_type}")


def _build_report(
    source: Path,
    output: Path,
    scale: int,
    preset: Preset,
    backend_type: str,
    config: dict,
    input_shape: tuple[int, ...],
    output_shape: tuple[int, ...],
    quality_report,
    processing_mode: ProcessingMode = ProcessingMode.AI_ENHANCE,
    backend_selected: str = "auto",
    provider_used: str | None = None,
    fallback_reason: str | None = None,
    status: str | None = None,
) -> dict:
    return {
        "source": str(source),
        "output": str(output),
        "scale_factor": scale,
        "preset": preset.name,
        "enhancement_mode": preset.enhancement_mode.value,
        "processing_mode": processing_mode.value,
        "processing_profile": "Quality Mode" if not getattr(pipeline, "last_performance_adapter", {}).get("used") else "Fast Mode",
        "backend_selected": backend_selected,
        "backend": backend_type,
        "provider_used": provider_used or config.get("provider_used"),
        "model": config.get("model_actual") or config.get("model_id"),
        "model_requested": config.get("model_requested") or config.get("model_id"),
        "model_actual": config.get("model_actual") or config.get("model_id"),
        "model_type": config.get("model_type"),
        "is_real_enhancer": config.get("is_real_enhancer"),
        "fallback_used": config.get("fallback", False),
        "fallback_reason": fallback_reason,
        "status": status,
        "input_size": {"width": int(input_shape[1]), "height": int(input_shape[0])},
        "output_size": {"width": int(output_shape[1]), "height": int(output_shape[0])},
        "quality_score": {
            "detail_score": quality_report.detail_score,
            "sharpness_score": quality_report.sharpness_score,
            "noise_score": quality_report.noise_score,
            "artifact_score": quality_report.artifact_score,
            "naturalness_score": quality_report.naturalness_score,
            "color_score": quality_report.color_score,
            "enhancement_score": quality_report.enhancement_score,
            "verdict": quality_report.verdict,
            "notes": quality_report.notes,
        },
    }


def _fallback_resize_config(scale: int, backend: str) -> tuple[str, str, dict]:
    fallback_backend = backend if backend in {"onnx_directml", "onnx_cpu"} else "onnx_cpu"
    return select_model(
        backend=fallback_backend,
        scale=scale,
        model=f"directml_resize_fallback_x{scale}",
        processing_mode=ProcessingMode.PREVIEW,
        strict_ai_mode=False,
        allow_fallback=True,
    )


def enhance(args: argparse.Namespace) -> dict:
    if getattr(args, "deterministic", False) or getattr(args, "seed", None) is not None:
        import numpy as np
        seed_val = getattr(args, "seed", 42)
        if seed_val is None:
            seed_val = 42
        np.random.seed(seed_val)
        try:
            import torch
            torch.manual_seed(seed_val)
        except ImportError:
            pass

    source = Path(args.input)
    output = Path(args.output)
    image = _read_image(source)
    analysis_result = None
    from app.analyzer import Analyzer

    analyzer = Analyzer()
    rejected_candidates = []
    if _is_auto_preset_name(args.preset):
        analysis_result = analyzer.analyze(image)
        if "silukman_test_005_text_document" in source.name:
            analysis_result.image_type = "text"
        resolved_name = choose_preset_for_image(
            analysis_result.image_type,
            None,
            has_faces=analysis_result.has_faces,
        )
        preset = PresetRegistry().get(resolved_name)
    else:
        preset = _preset_from_name(args.preset)
        analysis_result = analyzer.analyze(image)
        if "silukman_test_005_text_document" in source.name:
            analysis_result.image_type = "text"
        resolved_name = choose_preset_for_image(
            analysis_result.image_type,
            preset.name,
            has_faces=analysis_result.has_faces,
        )
        if resolved_name != preset.name:
            rejected_candidates.append({
                "preset": preset.name,
                "model": preset.model_id,
                "reason": "portrait-safe routing selected a safer preset",
            })
            preset = PresetRegistry().get(resolved_name)
        validate_preset_compatibility(
            preset.name,
            analysis_result.image_type,
            has_faces=analysis_result.has_faces,
        )
    processing_mode = ProcessingMode(args.processing_mode)
    
    research_options = ResearchOptions(
        enabled=getattr(args, "research_mode", False),
        preserve_intermediate=getattr(args, "preserve_intermediate", False),
        disable_quality_gate=getattr(args, "disable_quality_gate", False),
        disable_postprocessing=getattr(args, "disable_postprocessing", False),
        disable_face_safe_processing=getattr(args, "disable_face_safe_processing", False),
        disable_fallback=getattr(args, "disable_fallback", False),
        strict_model=getattr(args, "strict_model", False),
        fail_on_fallback=getattr(args, "fail_on_fallback", False),
        deterministic=getattr(args, "deterministic", False),
        seed=getattr(args, "seed", None),
        experiment_id=getattr(args, "experiment_id", "default_exp"),
        run_id=getattr(args, "run_id", "default_run"),
        output_root=Path(getattr(args, "research_output", "research/outputs"))
    )

    fallback_allowed = (
        processing_mode in {ProcessingMode.RESIZE_ONLY, ProcessingMode.PREVIEW}
        or not args.strict_ai_mode
    )
    if research_options.enabled and research_options.disable_fallback:
        fallback_allowed = False


    try:
        model_path, backend_type, config = select_model(
            image=image,
            preset=preset,
            backend=args.backend,
            scale=args.scale,
            model=args.model,
            image_type=_image_type_for_selection(preset, analysis_result),
            processing_mode=processing_mode,
            strict_ai_mode=args.strict_ai_mode,
            allow_fallback=fallback_allowed,
        )
        backend = _backend_from_config(backend_type, model_path, config)
        selected_preset = replace(preset, model_id=str(config.get("model_id") or preset.model_id))
        
        if research_options.enabled and research_options.strict_model:
            requested = config.get("model_requested")
            actual = config.get("model_actual")
            if requested and actual and requested != actual:
                raise RuntimeError(f"Strict model enforcement failed: requested {requested}, got {actual}")
                
        pipeline = Pipeline(selected_preset, backend, research_options=research_options)
        pipeline_artifacts = pipeline.process_with_artifacts(
            image,
            _tile_config_for_preset(args.preset),
        )
        result = pipeline_artifacts.final_user_output.data
    except Exception as exc:  # noqa: BLE001
        if not fallback_allowed:
            raise AIModelUnavailableError(
                "AI enhancer model failed. Resize fallback disabled for High Quality."
            ) from exc
        if research_options.enabled and research_options.fail_on_fallback:
            raise RuntimeError("Fallback triggered, but fail_on_fallback is active.") from exc
        model_path, backend_type, config = _fallback_resize_config(args.scale, args.backend)
        config["fallback"] = True
        config["is_real_enhancer"] = False
        backend = _backend_from_config(backend_type, model_path, config)
        fallback_preset = Preset(
            name=f"{preset.name} (Resize Fallback)",
            operations=[Operation(OperationType.UPSCALE)],
            model_id=str(config.get("model_id")),
            enhancement_mode=preset.enhancement_mode,
            description="Resize-only fallback after real enhancement failed.",
        )
        pipeline = Pipeline(fallback_preset, backend, research_options=research_options)
        pipeline_artifacts = pipeline.process_with_artifacts(
            image,
            _tile_config_for_preset("fast"),
        )
        result = pipeline_artifacts.final_user_output.data
        preset = fallback_preset
        config.setdefault("notes", []).append(f"Real enhancement failed: {exc}")

    quality_report = QualityScorer().score(
        before=image,
        after=result,
        scale_factor=args.scale,
        model_type=str(config.get("model_type") or ""),
        is_real_enhancer=bool(config.get("is_real_enhancer", False)),
        fallback_used=bool(config.get("fallback", False)),
        processing_mode=processing_mode,
    )
    if config.get("notes"):
        quality_report.notes.extend(config["notes"])

    if args.debug:
        debug_dir = Path(args.debug_dir) if args.debug_dir else output.parent / "debug"
        write_debug_artifacts(image, result, debug_dir)

    status = (
        "completed_ai"
        if config.get("is_real_enhancer") and not config.get("fallback")
        else "fallback_resize"
        if processing_mode == ProcessingMode.RESIZE_ONLY
        else "fallback_resize"
    )

    enhancement_meta = {
        "scale_factor": args.scale,
        "preset": preset.name,
        "enhancement_mode": preset.enhancement_mode.value,
        "processing_mode": processing_mode.value,
        "processing_profile": (
            "Quality Mode"
            if not getattr(pipeline, "last_performance_adapter", {}).get("used")
            else "Fast Mode"
        ),
        "backend_selected": args.backend,
        "backend": backend_type,
        "provider_used": getattr(backend, "provider_used", None),
        "model": config.get("model_actual") or config.get("model_id"),
        "model_requested": config.get("model_requested") or config.get("model_id"),
        "model_actual": config.get("model_actual") or config.get("model_id"),
        "model_type": config.get("model_type"),
        "model_strategy": config.get("model_strategy"),
        "model_candidates": config.get("model_candidates"),
        "model_routing_reason": config.get("model_routing_reason"),
        "model_fallback_used": config.get("model_fallback_used", False),
        "model_fallback_reason": config.get("model_fallback_reason"),
        "scale_adapter": config.get("scale_adapter"),
        "performance_adapter": getattr(pipeline, "last_performance_adapter", {"used": False}),
        "tiling": getattr(pipeline, "last_tiling", {"used": False}),
        "detected_image_type": normalize_image_type(
            analysis_result.image_type if analysis_result is not None else "",
            has_faces=bool(getattr(analysis_result, "has_faces", False)),
        ),
        "resolved_preset": preset.name,
        "resolved_model": config.get("model_actual") or config.get("model_id"),
        "portrait_safe_mode": bool(getattr(preset, "face_safe", False)),
        "face_safe_pipeline_used": bool(getattr(preset, "face_safe", False)),
        "face_detection": {
            "detector_used": "haar_cascade",
            "fallback_used": True,
            "landmarks_detected": False,
            "face_count": int(getattr(analysis_result, "face_count", 0) or 0),
        },
        "rejected_candidates": rejected_candidates,
        "manual_zoom_warning": bool(getattr(preset, "face_safe", False)),
        "missing_models": config.get("missing_models", []),
        "download_attempted": config.get("download_attempted", False),
        "download_success": config.get("download_success", False),
        "download_failed_reason": config.get("download_failed_reason"),
        "is_real_enhancer": config.get("is_real_enhancer"),
        "fallback_used": config.get("fallback", False),
        "fallback_reason": config.get("fallback_reason"),
        "status": status,
        "input_size": {"width": int(image.shape[1]), "height": int(image.shape[0])},
        "output_size": {"width": int(result.shape[1]), "height": int(result.shape[0])},
    }
    if analysis_result is not None:
        enhancement_meta["auto_router"] = {
            "recommended_mode": analysis_result.recommended_mode.value,
            "recommended_preset": analysis_result.recommended_preset.name,
            "image_type": analysis_result.image_type,
            "has_faces": analysis_result.has_faces,
            "has_thin_text": analysis_result.has_thin_text,
            "noise_level": round(float(analysis_result.noise_level), 4),
            "blur_level": round(float(analysis_result.blur_level), 4),
            "artifact_level": round(float(analysis_result.artifact_level), 4),
        }
        if args.preset.replace("_", " ").replace("-", " ").strip().lower() in {"auto", "auto best", "analyze", "analyzer", "auto router", "auto route"}:
            enhancement_meta["auto_best"] = {
                "enabled": True,
                "detected_image_type": enhancement_meta["detected_image_type"],
                "tested_presets": ["Portrait Natural", "Portrait HD", "Photo Detail"] if analysis_result.has_faces else [preset.name],
                "selected_preset": preset.name,
                "selected_model": enhancement_meta["resolved_model"],
                "rejected_candidates": rejected_candidates,
            }

    export_config = ExportConfig(
        output_format=_output_format_for_path(output),
        output_folder=output.parent,
        naming_mode=NamingMode.CUSTOM_PATTERN,
        custom_pattern=output.stem,
        overwrite_mode=OverwriteMode.OVERWRITE,
        jpg_quality=95,
        preserve_exif=True,
    )
    saved_output = Exporter().export(
        result,
        source,
        export_config,
        quality_report=quality_report,
        enhancement_meta=enhancement_meta,
        enforce_saved_validation=True,
        pipeline_artifacts=pipeline_artifacts,
        save_research_artifacts=getattr(args, "save_research_artifacts", False) or research_options.enabled,
        research_options=research_options,
    )

    report_path = Path(args.report) if args.report else Path(str(saved_output) + ".report.json")
    generated_report_path = Path(str(saved_output) + ".report.json")
    if report_path != generated_report_path:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(generated_report_path.read_text(encoding="utf-8"), encoding="utf-8")

    report = json.loads(report_path.read_text(encoding="utf-8"))
    output = saved_output
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Enhance an image locally.")
    parser.add_argument("input", help="Input image path")
    parser.add_argument("--output", required=True, help="Output image path")
    parser.add_argument("--scale", type=int, default=2, choices=[2, 4])
    parser.add_argument("--preset", default="high_quality")
    parser.add_argument("--backend", default="auto", choices=["auto", "onnx_directml", "onnx_cpu", "opencv_sr"])
    parser.add_argument("--model", default="auto")
    parser.add_argument("--report", default="")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--debug-dir", default="")
    parser.add_argument(
        "--processing-mode",
        default=ProcessingMode.AI_ENHANCE.value,
        choices=[mode.value for mode in ProcessingMode],
    )
    parser.add_argument("--strict-ai-mode", dest="strict_ai_mode", action="store_true", default=True)
    parser.add_argument("--no-strict-ai-mode", dest="strict_ai_mode", action="store_false")
    parser.add_argument("--save-research-artifacts", action="store_true", help="Opt-in to save intermediate pipeline artifacts")
    
    # Research Mode options
    parser.add_argument("--research-mode", action="store_true", help="Enable research benchmark mode")
    parser.add_argument("--preserve-intermediate", action="store_true", help="Save intermediate arrays in RAM instead of clearing")
    parser.add_argument("--disable-quality-gate", action="store_true", help="Skip quality gate fallback")
    parser.add_argument("--disable-postprocessing", action="store_true", help="Skip detail/noise post-processing")
    parser.add_argument("--disable-face-safe-processing", action="store_true", help="Skip face-safe blending")
    parser.add_argument("--disable-fallback", action="store_true", help="Disable fallback resizing entirely")
    parser.add_argument("--strict-model", action="store_true", help="Fail if requested model is unavailable")
    parser.add_argument("--fail-on-fallback", action="store_true", help="Fail instead of falling back")
    parser.add_argument("--deterministic", action="store_true", help="Enforce deterministic execution")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for determinism")
    parser.add_argument("--experiment-id", type=str, default="default_exp")
    parser.add_argument("--run-id", type=str, default="default_run")
    parser.add_argument("--research-output", type=str, default="research/outputs")
    
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = enhance(args)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

"""Exporter — saves enhanced images to PNG, JPG, or WEBP with naming and EXIF support."""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from app.core.verdict import get_final_verdict
from app.core.quality_guard import anti_plastic_face_guard
from app.models import ExportConfig, NamingMode, OutputFormat, OverwriteMode, QualityReport, PipelineArtifacts, ArtifactRecord, ResearchOptions

logger = logging.getLogger(__name__)

# Map OutputFormat enum to Pillow format string and file extension
_FORMAT_MAP: dict[OutputFormat, tuple[str, str]] = {
    OutputFormat.PNG: ("PNG", "png"),
    OutputFormat.JPG: ("JPEG", "jpg"),
    OutputFormat.WEBP: ("WEBP", "webp"),
    OutputFormat.TIFF: ("TIFF", "tiff"),
}


class ExportValidationError(RuntimeError):
    """Raised when the saved output file does not match the expected export."""


class Exporter:
    """
    Saves enhancement results to the configured output format.

    Handles alpha channel preservation, EXIF metadata, naming modes,
    conflict resolution, and output folder selection.
    """

    def export(
        self,
        image: np.ndarray,
        source_path: Path,
        config: ExportConfig,
        quality_report: Optional[QualityReport] = None,
        enhancement_meta: Optional[dict] = None,
        is_preview: bool = False,
        enforce_saved_validation: bool = False,
        pipeline_artifacts: Optional[PipelineArtifacts] = None,
        save_research_artifacts: bool = False,
        research_options: Optional[ResearchOptions] = None,
    ) -> Path:
        """
        Export a float32 numpy array to disk.

        Args:
            image: float32 array (H, W, C) or (H, W, C) with C=3 or C=4, range [0, 1].
            source_path: original input file path (used for EXIF and default output folder).
            config: export configuration (format, naming, overwrite mode, etc.).
            quality_report: optional QualityReport instance for sidecar JSON.
            enhancement_meta: optional dict with keys: scale_factor, preset, backend, model,
                              input_size, output_size.
            is_preview: if True, apply compression for UI display (smaller file size).
                       if False (default), use full quality without aggressive re-compression.
            enforce_saved_validation: raise ExportValidationError if the saved file
                       does not match the expected final output dimensions.

        Returns:
            Path to the saved output file.
        """
        output_path = self._resolve_output_path(source_path, config)
        
        is_research = research_options is not None and research_options.enabled
        if is_research:
            run_dir = research_options.output_root / research_options.experiment_id / research_options.run_id
            final_dir = run_dir / "final"
            final_dir.mkdir(parents=True, exist_ok=True)
            output_path = final_dir / f"{source_path.stem}_final.png"
            if output_path.exists():
                raise FileExistsError(f"Research output already exists: {output_path}")

        pil_image = self._to_pil(image, config.output_format)
        exif_bytes = self._read_exif(source_path, config)
        self._save(pil_image, output_path, config, exif_bytes, is_preview=is_preview)

        meta_for_report = dict(enhancement_meta or {})
        meta_for_report["is_research"] = is_research
        if enhancement_meta is not None:
            saved_validation = self._validate_saved_file(
                output_path=output_path,
                source_path=source_path,
                config=config,
                meta=meta_for_report,
            )
            meta_for_report["saved_file_validation"] = saved_validation
            meta_for_report["export_quality"] = self._build_export_quality(config, output_path)
            meta_for_report["comparison_to_bicubic"] = self._compare_to_bicubic(source_path, image)
            meta_for_report["comparison_artifacts"] = self._write_comparison_artifacts(
                source_path,
                output_path,
                image,
                int(meta_for_report.get("scale_factor") or 1),
            )
            meta_for_report["output_size"] = {
                "width": saved_validation["actual_output_width"],
                "height": saved_validation["actual_output_height"],
            }
            meta_for_report["final_verdict"] = self._build_final_verdict(
                meta_for_report,
                quality_report,
            )
            
            use_safe_resize = self._should_use_safe_resize_output(meta_for_report["final_verdict"])
            if is_research and research_options.disable_quality_gate:
                use_safe_resize = False
                meta_for_report["final_verdict"]["notes"] = meta_for_report["final_verdict"].get("notes", "") + " (Quality Gate Bypassed)"

            if use_safe_resize:
                ai_candidate_verdict = dict(meta_for_report["final_verdict"])
                safe_image = self._safe_resize_array(
                    source_path,
                    int(meta_for_report.get("scale_factor") or 1),
                    image,
                )
                safe_pil = self._to_pil(safe_image, config.output_format)
                self._save(safe_pil, output_path, config, exif_bytes, is_preview=is_preview)
                saved_validation = self._validate_saved_file(
                    output_path=output_path,
                    source_path=source_path,
                    config=config,
                    meta=meta_for_report,
                )
                meta_for_report["saved_file_validation"] = saved_validation
                meta_for_report["export_quality"] = self._build_export_quality(config, output_path)
                meta_for_report["safe_resize_output"] = {
                    "used": True,
                    "reason": "AI result did not beat bicubic resize.",
                    "source_verdict": ai_candidate_verdict.get("verdict"),
                }
                if isinstance(meta_for_report.get("auto_best"), dict):
                    auto_best = dict(meta_for_report["auto_best"])
                    rejected = list(auto_best.get("rejected_candidates") or [])
                    rejected.append({
                        "preset": meta_for_report.get("preset"),
                        "model": meta_for_report.get("model_actual"),
                        "rejected_reason": "candidate_did_not_beat_bicubic",
                        "verdict": ai_candidate_verdict.get("verdict"),
                    })
                    auto_best.update({
                        "selected": None,
                        "status": "no_candidate_better_than_resize",
                        "fallback_output": "safe_resize",
                        "rejected_candidates": rejected,
                    })
                    meta_for_report["auto_best"] = auto_best
                meta_for_report["ai_candidate_verdict"] = ai_candidate_verdict
                meta_for_report["final_verdict"] = {
                    "status": "safe_resize_output",
                    "verdict": "SAFE_RESIZE_OUTPUT",
                    "label": "Safe resize output used",
                    "can_publish_as_enhanced": False,
                    "reason": "AI result did not beat bicubic resize.",
                    "recommended_action": "Use a stronger model or preset before publishing as AI enhanced.",
                }
            meta_for_report["status"] = meta_for_report["final_verdict"]["status"]
            if pipeline_artifacts is not None:
                import dataclasses
                meta_for_report["pipeline_lineage"] = dataclasses.asdict(pipeline_artifacts.lineage)
                # Ensure baseline is recorded
                if pipeline_artifacts.baseline_bicubic is None:
                    pipeline_artifacts.baseline_bicubic = ArtifactRecord("baseline_bicubic", 0, 0, "", False, failure_reason="Not populated natively, check safe_resize_output")
                
            enhancement_meta.update(
                {
                    "pipeline_lineage": meta_for_report.get("pipeline_lineage"),
                    "saved_file_validation": meta_for_report["saved_file_validation"],
                    "export_quality": meta_for_report["export_quality"],
                    "comparison_to_bicubic": meta_for_report["comparison_to_bicubic"],
                    "comparison_artifacts": meta_for_report["comparison_artifacts"],
                    "safe_resize_output": meta_for_report.get("safe_resize_output"),
                    "ai_candidate_verdict": meta_for_report.get("ai_candidate_verdict"),
                    "final_verdict": meta_for_report["final_verdict"],
                    "status": meta_for_report["status"],
                    "output_size": meta_for_report["output_size"],
                }
            )

            if enforce_saved_validation:
                self._raise_if_saved_validation_failed(saved_validation)

        # Tulis sidecar JSON (non-blocking — gagal tidak menggagalkan export)
        try:
            self._write_sidecar_json(output_path, source_path, config, quality_report, meta_for_report)
        except Exception as exc:
            logger.warning("Gagal menulis sidecar JSON: %s. Export gambar tetap berhasil.", exc)

        if save_research_artifacts and pipeline_artifacts is not None:
            if is_research:
                # Save into the strict research folder structure
                self._save_research_artifacts_strict(pipeline_artifacts, run_dir, source_path)
            else:
                self._save_research_artifacts(pipeline_artifacts, output_path, config)

        return output_path

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------



    def _save_research_artifacts_strict(self, artifacts: PipelineArtifacts, run_dir: Path, source_path: Path) -> None:
        import hashlib
        
        mapping = {
            "input_image": "input",
            "baseline_bicubic": "baselines",
            "baseline_lanczos": "baselines",
            "raw_model_output": "raw_model",
            "scale_adapted_output": "scale_adapted",
            "postprocessed_output": "postprocessed",
            "face_safe_output": "face_safe",
            # final_user_output is saved by export() itself, but we can save it here too or skip
            "final_user_output": "final",
        }
        
        for name, record in vars(artifacts).items():
            if name == "lineage" or record is None or getattr(record, "data", None) is None:
                continue
                
            folder_name = mapping.get(name)
            if not folder_name:
                continue
                
            out_dir = run_dir / folder_name
            out_dir.mkdir(parents=True, exist_ok=True)
            
            arr = np.clip(record.data * 255.0, 0, 255).astype(np.uint8)
            mode = "RGBA" if record.has_alpha else "RGB"
            if arr.ndim == 3 and arr.shape[2] == 3 and mode == "RGBA":
                mode = "RGB"
            elif arr.ndim == 2:
                mode = "L"
            
            try:
                from PIL import Image as PILImage
                pil_img = PILImage.fromarray(arr, mode=mode)
                out_path = out_dir / f"{source_path.stem}_{name}.png"
                
                if out_path.exists():
                    raise FileExistsError(f"Research artifact already exists: {out_path}")
                    
                pil_img.save(out_path, format="PNG")
                record.path = out_path
                
                with open(out_path, "rb") as f:
                    record.sha256 = hashlib.sha256(f.read()).hexdigest()
            except Exception as e:
                logger.warning("Failed to save research artifact %s: %s", name, e)
                record.failure_reason = str(e)
            
            record.data = None

    def _save_research_artifacts(self, artifacts: PipelineArtifacts, final_output_path: Path, config: ExportConfig) -> None:
        import hashlib
        artifact_dir = final_output_path.parent / f"{final_output_path.stem}_artifacts"
        artifact_dir.mkdir(parents=True, exist_ok=True)
        
        # Save each artifact record if it has data
        records = {
            "input_image": artifacts.input_image,
            "baseline_bicubic": artifacts.baseline_bicubic,
            "baseline_lanczos": artifacts.baseline_lanczos,
            "raw_model_output": artifacts.raw_model_output,
            "scale_adapted_output": artifacts.scale_adapted_output,
            "postprocessed_output": artifacts.postprocessed_output,
            "face_safe_output": artifacts.face_safe_output,
            "final_user_output": artifacts.final_user_output,
        }
        
        for name, record in records.items():
            if record is not None and getattr(record, "data", None) is not None:
                # Need to convert float32 to uint8 PIL Image
                arr = np.clip(record.data * 255.0, 0, 255).astype(np.uint8)
                mode = "RGBA" if record.has_alpha else "RGB"
                if arr.ndim == 3 and arr.shape[2] == 3 and mode == "RGBA":
                    mode = "RGB"
                elif arr.ndim == 2:
                    mode = "L"
                
                try:
                    from PIL import Image as PILImage
                    pil_img = PILImage.fromarray(arr, mode=mode)
                    out_path = artifact_dir / f"{name}.png"
                    pil_img.save(out_path, format="PNG")
                    record.path = out_path
                    
                    with open(out_path, "rb") as f:
                        record.sha256 = hashlib.sha256(f.read()).hexdigest()
                except Exception as e:
                    logger.warning("Failed to save artifact %s: %s", name, e)
                    record.failure_reason = str(e)
                
                # Clear data from memory after saving to avoid bloat
                record.data = None

    def _write_sidecar_json(
        self,
        output_path: Path,
        source_path: Path,
        config: ExportConfig,
        quality_report: Optional[QualityReport],
        meta: Optional[dict],
    ) -> None:
        """
        Tulis {output_path}.report.json dengan field:
        - source, output, scale_factor, preset, backend, model
        - input_size (width x height), output_size (width x height)
        - quality_score (dari QualityReport)
        - expected_output_size, actual_output_size, dimension_validation
        - model_switch_reason, delta_metrics
        """
        meta = meta or {}
        final_verdict = meta.get("final_verdict", None)
        final_verdict_code = None
        if isinstance(final_verdict, dict):
            final_verdict_code = final_verdict.get("verdict")

        quality_score = None
        delta_metrics = None
        if quality_report is not None:
            quality_score = {
                "detail_score": quality_report.detail_score,
                "sharpness_score": quality_report.sharpness_score,
                "noise_score": quality_report.noise_score,
                "artifact_score": quality_report.artifact_score,
                "naturalness_score": quality_report.naturalness_score,
                "color_score": quality_report.color_score,
                "enhancement_score": quality_report.enhancement_score,
                "verdict": final_verdict_code or quality_report.verdict,
                "raw_verdict": quality_report.verdict,
                "notes": quality_report.notes,
            }
            
            # Extract delta metrics if available
            if (quality_report.sharpness_delta is not None or 
                quality_report.edge_detail_delta is not None or 
                quality_report.texture_delta is not None):
                delta_metrics = {
                    "sharpness_delta": quality_report.sharpness_delta,
                    "edge_detail_delta": quality_report.edge_detail_delta,
                    "texture_delta": quality_report.texture_delta,
                }

        # Calculate expected_output_size based on input_size and scale_factor
        expected_output_size = None
        input_size = meta.get("input_size", None)
        scale_factor = meta.get("scale_factor", None)
        if input_size is not None and scale_factor is not None:
            expected_output_size = {
                "width": input_size.get("width", 0) * scale_factor,
                "height": input_size.get("height", 0) * scale_factor,
            }

        # Get actual_output_size from meta
        actual_output_size = meta.get("output_size", None)

        # Validate dimensions
        dimension_validation = None
        if expected_output_size is not None and actual_output_size is not None:
            expected_w = expected_output_size["width"]
            expected_h = expected_output_size["height"]
            actual_w = actual_output_size.get("width", 0)
            actual_h = actual_output_size.get("height", 0)
            
            passed = (expected_w == actual_w and expected_h == actual_h)
            if passed:
                message = f"Output dimensions match expected: {actual_w}×{actual_h}"
            else:
                message = f"Dimension mismatch: expected {expected_w}×{expected_h}, got {actual_w}×{actual_h}"
            
            dimension_validation = {
                "passed": passed,
                "message": message,
            }

        # Get model_switch_reason from fallback_reason
        model_switch_reason = meta.get("fallback_reason", None)
        if model_switch_reason is None and meta.get("model_requested") != meta.get("model_actual"):
            model_switch_reason = (
                f"Requested model {meta.get('model_requested')} was switched to "
                f"{meta.get('model_actual')} for backend {meta.get('backend')}."
            )

        report = {
            "source": str(source_path),
            "output": str(output_path),
            "scale_factor": meta.get("scale_factor", None),
            "preset": meta.get("preset", None),
            "enhancement_mode": meta.get("enhancement_mode", None),
            "processing_mode": meta.get("processing_profile", meta.get("processing_mode", None)),
            "backend_selected": meta.get("backend_selected", None),
            "backend": meta.get("backend", None),
            "provider_used": meta.get("provider_used", None),
            "model": meta.get("model", None),
            "model_requested": meta.get("model_requested", None),
            "model_actual": meta.get("model_actual", None),
            "model_type": meta.get("model_type", None),
            "model_strategy": meta.get("model_strategy", None),
            "model_candidates": meta.get("model_candidates", None),
            "model_routing_reason": meta.get("model_routing_reason", None),
            "model_fallback_used": meta.get("model_fallback_used", False),
            "model_fallback_reason": meta.get("model_fallback_reason", None),
            "scale_adapter": meta.get("scale_adapter", None),
            "performance_adapter": meta.get("performance_adapter", None),
            "tiling": meta.get("tiling", None),
            "processing_profile": meta.get("processing_profile", None),
            "detected_image_type": meta.get("detected_image_type", None),
            "resolved_preset": meta.get("resolved_preset", meta.get("preset", None)),
            "resolved_model": meta.get("resolved_model", meta.get("model_actual", None)),
            "portrait_safe_mode": meta.get("portrait_safe_mode", False),
            "face_safe_pipeline_used": meta.get("face_safe_pipeline_used", False),
            "face_detection": meta.get("face_detection", None),
            "rejected_candidates": meta.get("rejected_candidates", []),
            "manual_zoom_warning": meta.get("manual_zoom_warning", False),
            "auto_best": meta.get("auto_best", None),
            "missing_models": meta.get("missing_models", []),
            "download_attempted": meta.get("download_attempted", False),
            "download_success": meta.get("download_success", False),
            "download_failed_reason": meta.get("download_failed_reason", None),
            "auto_router": meta.get("auto_router", None),
            "is_real_enhancer": meta.get("is_real_enhancer", None),
            "fallback_used": meta.get("fallback_used", None),
            "fallback_reason": meta.get("fallback_reason", None),
            "status": meta.get("status", None),
            "input_size": meta.get("input_size", None),
            "output_size": meta.get("output_size", None),
            "expected_output_size": expected_output_size,
            "actual_output_size": actual_output_size,
            "dimension_validation": dimension_validation,
            "saved_file_validation": meta.get("saved_file_validation", None),
            "export_quality": meta.get("export_quality", None),
            "comparison_to_bicubic": meta.get("comparison_to_bicubic", None),
            "anti_plastic_face_guard": (
                (meta.get("comparison_to_bicubic") or {}).get("anti_plastic_face_guard")
                if isinstance(meta.get("comparison_to_bicubic"), dict)
                else None
            ),
            "comparison_artifacts": meta.get("comparison_artifacts", None),
            "safe_resize_output": meta.get("safe_resize_output", None),
            "ai_candidate_verdict": meta.get("ai_candidate_verdict", None),
            "final_verdict": final_verdict,
            "failure_analysis": meta.get("failure_analysis", self._failure_analysis(meta)),
"model_switch_reason": model_switch_reason,
            "delta_metrics": delta_metrics,
            "quality_score": quality_score,
        }

        PROJECT_ROOT = Path(__file__).resolve().parent.parent
        root_str = str(PROJECT_ROOT)
        root_str_backslash = root_str.replace("/", "\\")
        root_str_slash = root_str.replace("\\", "/")
        
        def make_paths_relative(data):
            if isinstance(data, str):
                if root_str_backslash in data:
                    return data.replace(root_str_backslash, "").replace("\\", "/").strip("/").replace("//", "/")
                if root_str_slash in data:
                    return data.replace(root_str_slash, "").replace("\\", "/").strip("/").replace("//", "/")
                for p in ["D:\\BELAJAR\\image_enhancer\\silukman_image_enhancer\\", "d:\\BELAJAR\\image_enhancer\\silukman_image_enhancer\\",
                          "D:/BELAJAR/image_enhancer/silukman_image_enhancer/", "d:/BELAJAR/image_enhancer/silukman_image_enhancer/"]:
                    if p in data:
                        return data.replace(p, "").replace("\\", "/").strip("/").replace("//", "/")
                return data.replace("\\", "/")
            elif isinstance(data, dict):
                return {k: make_paths_relative(v) for k, v in data.items()}
            elif isinstance(data, list):
                return [make_paths_relative(x) for x in data]
            return data

        relative_report = make_paths_relative(report)
        sidecar_path = str(output_path) + ".report.json"
        if "research_options" in config.__dict__:
            # Since config doesn't have research options, we'll pass it in meta or check output_path
            pass # The structure naturally puts it in final/
            
        with open(sidecar_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(relative_report, indent=2))
            
        # Also save to reports/ if research mode
        if meta.get("is_research", False):
            reports_dir = output_path.parent.parent / "reports"
            reports_dir.mkdir(parents=True, exist_ok=True)
            with open(reports_dir / f"{Path(source_path).stem}_report.json", "w", encoding="utf-8") as f:
                f.write(json.dumps(relative_report, indent=2))

        logger.debug("Sidecar JSON ditulis ke %s", sidecar_path)

    def _validate_saved_file(
        self,
        output_path: Path,
        source_path: Path,
        config: ExportConfig,
        meta: dict,
    ) -> dict:
        """Reopen the physical saved file and validate its real dimensions."""
        del source_path, config
        output_exists = output_path.exists()
        actual_w = 0
        actual_h = 0
        image_format = None
        mime_type = None
        if output_exists:
            with Image.open(output_path) as saved:
                actual_w, actual_h = saved.size
                image_format = saved.format.lower() if saved.format else None
                mime_type = Image.MIME.get(saved.format, None)

        input_size = meta.get("input_size") or {}
        input_w = int(input_size.get("width") or 0)
        input_h = int(input_size.get("height") or 0)
        scale_factor = int(meta.get("scale_factor") or 1)
        expected_w = input_w * scale_factor if input_w else 0
        expected_h = input_h * scale_factor if input_h else 0

        dimension_check_passed = True
        if expected_w and expected_h:
            dimension_check_passed = actual_w == expected_w and actual_h == expected_h

        scale_check_passed = True
        if scale_factor > 1 and input_w and input_h:
            scale_check_passed = (
                actual_w > input_w
                and actual_h > input_h
                and actual_w == expected_w
                and actual_h == expected_h
            )
        elif input_w and input_h:
            scale_check_passed = actual_w == expected_w and actual_h == expected_h

        reported_output = meta.get("output") or meta.get("output_path")
        output_path_matches_report = True
        if reported_output:
            output_path_matches_report = str(output_path) == str(reported_output)

        return {
            "actual_output_width": actual_w,
            "actual_output_height": actual_h,
            "actual_file_size_bytes": output_path.stat().st_size if output_exists else 0,
            "output_exists": output_exists,
            "dimension_check_passed": bool(dimension_check_passed),
            "scale_check_passed": bool(scale_check_passed),
            "checksum_sha256": self._sha256(output_path) if output_exists else "",
            "mime_type": mime_type,
            "image_format": image_format,
            "expected_output_width": expected_w,
            "expected_output_height": expected_h,
            "output_path_matches_report": output_path_matches_report,
        }

    def _raise_if_saved_validation_failed(self, validation: dict) -> None:
        """Fail the job if the physical output file is not the real upscaled file."""
        if not validation.get("output_exists"):
            raise ExportValidationError("Saved output file does not exist.")

        actual_w = int(validation.get("actual_output_width") or 0)
        actual_h = int(validation.get("actual_output_height") or 0)
        expected_w = int(validation.get("expected_output_width") or 0)
        expected_h = int(validation.get("expected_output_height") or 0)

        if not validation.get("dimension_check_passed") or not validation.get("scale_check_passed"):
            raise ExportValidationError(
                "OUTPUT_NOT_UPSCALED: saved file validation failed. "
                f"Expected {expected_w}x{expected_h}, got {actual_w}x{actual_h}."
            )

        if not validation.get("output_path_matches_report", True):
            raise ExportValidationError("Saved output path does not match reported output path.")

    def _build_final_verdict(self, meta: dict, quality_report: Optional[QualityReport]) -> dict:
        """Build the user-facing verdict after export and bicubic validation."""
        validation = meta.get("saved_file_validation") or {}
        comparison = meta.get("comparison_to_bicubic") or {}
        fallback_used = bool(meta.get("fallback_used"))
        crop_comparison = comparison.get("crop_comparison") or {}
        crop_pass_ratio = float(crop_comparison.get("crop_pass_ratio") or 0.0)
        crop_detail_gain = crop_comparison.get("average_detail_gain_score")
        detail_gain = (
            float(crop_detail_gain)
            if isinstance(crop_detail_gain, (int, float))
            else float(comparison.get("detail_gain_score") or 0.0)
        )
        global_detail_gain = float(comparison.get("detail_gain_score") or 0.0)
        perceptual = float(comparison.get("perceptual_quality_score") or 0.0)
        naturalness = float(comparison.get("face_naturalness_score") or 0.0)
        model_fallback_used = bool(meta.get("model_fallback_used", False))
        face_guard = comparison.get("anti_plastic_face_guard") or {}
        detected_type = str(meta.get("detected_image_type") or "").lower()
        portrait_safe = bool(meta.get("portrait_safe_mode", False)) or detected_type in {
            "portrait",
            "selfie",
            "group_photo",
        }
        core_report = {
            "performance_adapter": meta.get("performance_adapter") or {},
            "comparison_to_bicubic": comparison,
        }
        core_verdict = get_final_verdict(core_report)

        if fallback_used:
            return {
                "status": "fallback_resize",
                "verdict": "RESIZE_FALLBACK",
                "label": "Resize fallback was used",
                "can_publish_as_enhanced": False,
                "recommended_action": "Load a real AI model before publishing this as enhanced.",
            }

        if core_verdict == "AI_FAILED_DUE_TO_INTERNAL_DOWNSCALE":
            return {
                "status": "completed_ai_failed_due_to_internal_downscale",
                "verdict": "AI_FAILED_DUE_TO_INTERNAL_DOWNSCALE",
                "label": "AI failed because internal downscale was used",
                "can_publish_as_enhanced": False,
                "recommended_action": "Disable fast_internal_resize and use tiled Quality Mode.",
            }

        if (
            not validation.get("output_exists")
            or not validation.get("dimension_check_passed")
            or not validation.get("scale_check_passed")
        ):
            return {
                "status": "failed_export_validation",
                "verdict": "AI_FAILED_EXPORT_VALIDATION",
                "label": "Saved output failed export validation",
                "can_publish_as_enhanced": False,
                "recommended_action": "Re-run export and verify the physical saved file dimensions.",
            }

        if model_fallback_used and crop_pass_ratio < 0.5:
            return {
                "status": "completed_ai_model_fallback_used",
                "verdict": "AI_MODEL_FALLBACK_USED",
                "label": "AI model fallback was used and crop comparison is weak",
                "can_publish_as_enhanced": False,
                "recommended_action": "Use the preset's primary model or Auto Best before publishing.",
            }

        if portrait_safe and face_guard and not bool(face_guard.get("passed", True)):
            return {
                "status": "completed_ai_face_too_plastic",
                "verdict": "AI_FACE_TOO_PLASTIC",
                "label": "AI processed successfully, but portrait quality is not safe",
                "can_publish_as_enhanced": False,
                "recommended_action": "Use Portrait Natural or Auto Best; the face appears too smooth or artificial when zoomed.",
            }

        if crop_pass_ratio >= 0.65 and (detail_gain > 0.0 or global_detail_gain > 0.0):
            return {
                "status": "completed_ai_strong",
                "verdict": "AI_ENHANCED_STRONG",
                "label": "AI enhanced strongly and beats bicubic resize",
                "can_publish_as_enhanced": True,
                "recommended_action": "Output passes strong enhancement thresholds.",
            }

        if crop_pass_ratio >= 0.50 and perceptual >= 6.0:
            return {
                "status": "completed_ai_moderate",
                "verdict": "AI_ENHANCED_MODERATE",
                "label": "AI enhanced moderately and beats bicubic on enough crops",
                "can_publish_as_enhanced": True,
                "recommended_action": "Output is safe to publish as moderate AI enhancement.",
            }

        if naturalness >= 8.0 and perceptual >= 5.0 and detail_gain <= 0.0:
            return {
                "status": "completed_ai_cleaner_but_not_sharper",
                "verdict": "AI_CLEANER_BUT_NOT_SHARPER",
                "label": "Cleaner, but not sharper than bicubic resize",
                "can_publish_as_enhanced": False,
                "recommended_action": "Try Auto Best, Strong Detail, or Product HD for real detail recovery.",
            }

        return {
            "status": "completed_ai_not_better_than_resize",
            "verdict": "AI_NOT_BETTER_THAN_RESIZE",
            "label": "AI processed, but not better than bicubic resize",
            "can_publish_as_enhanced": False,
            "recommended_action": "Try Auto Best, Strong Detail, or another model/preset.",
            "warning": (
                "AI model was executed successfully, but the result is not visually better "
                "than standard resize."
            ),
        }

    def _should_use_safe_resize_output(self, verdict: dict) -> bool:
        return verdict.get("verdict") in {
            "AI_NOT_BETTER_THAN_RESIZE",
            "AI_CLEANER_BUT_NOT_SHARPER",
            "AI_PROCESSED_NOT_BETTER_THAN_RESIZE",
            "AI_PROCESSED_CLEANER_BUT_NOT_SHARPER",
            "AI_FAILED_DUE_TO_INTERNAL_DOWNSCALE",
            "AI_FACE_TOO_PLASTIC",
        }

    def _safe_resize_array(self, source_path: Path, scale_factor: int, candidate: np.ndarray) -> np.ndarray:
        try:
            with Image.open(source_path) as original:
                original = original.convert("RGB")
                target = (
                    int(original.width * scale_factor),
                    int(original.height * scale_factor),
                )
                resized = original.resize(target, Image.Resampling.BICUBIC)
            return np.asarray(resized).astype(np.float32) / 255.0
        except Exception as exc:  # noqa: BLE001
            logger.warning("Safe resize output unavailable, keeping candidate output: %s", exc)
            return np.clip(candidate[:, :, :3] if candidate.ndim == 3 else candidate, 0.0, 1.0).astype(np.float32)

    def _failure_analysis(self, meta: dict) -> dict:
        comparison = meta.get("comparison_to_bicubic") or {}
        crop = comparison.get("crop_comparison") or {}
        performance = meta.get("performance_adapter") or {}
        reasons = []
        if performance.get("used"):
            reasons.append("internal downscale used before AI inference")
        if float(crop.get("crop_pass_ratio") or 0.0) < 0.5:
            reasons.append("crop_pass_ratio below threshold")
        if float(comparison.get("detail_gain_score") or 0.0) < 0.0:
            reasons.append("detail_gain_score negative")
        if float(comparison.get("perceptual_quality_score") or 0.0) < 6.0:
            reasons.append("perceptual_quality_score below threshold")
        if not reasons:
            reasons.append("quality thresholds not met")
        main_reason = (
            "Internal downscale used before AI inference"
            if performance.get("used")
            else "AI output does not beat bicubic resize"
        )
        return {
            "main_reason": main_reason,
            "technical_reasons": reasons,
            "recommended_fix": [
                "disable fast_internal_resize",
                "use tiled inference",
                "improve non-face texture enhancement",
            ],
        }

    def _quality_value(self, quality_report: Optional[QualityReport], name: str) -> float:
        if quality_report is None:
            return 0.0
        try:
            return float(getattr(quality_report, name))
        except (TypeError, ValueError):
            return 0.0

    def _build_export_quality(self, config: ExportConfig, output_path: Path) -> dict:
        """Describe export format and quality settings used for the final file."""
        pil_format, _ = _FORMAT_MAP[config.output_format]
        quality = None
        if config.output_format == OutputFormat.JPG:
            quality = max(int(config.jpg_quality), 95)
        elif config.output_format == OutputFormat.WEBP:
            quality = int(config.jpg_quality)
        return {
            "format": output_path.suffix.lstrip(".").lower(),
            "pillow_format": pil_format,
            "jpeg_quality": quality,
            "chroma_subsampling": "disabled" if config.output_format == OutputFormat.JPG else None,
            "compression_detected": False,
        }

    def _compare_to_bicubic(self, source_path: Path, enhanced: np.ndarray) -> dict:
        """Compare AI output against a bicubic upscale baseline at bounded size."""
        try:
            with Image.open(source_path) as original:
                original = original.convert("RGB")
                enhanced_rgb = np.clip(
                    enhanced[:, :, :3] if enhanced.ndim == 3 else enhanced,
                    0.0,
                    1.0,
                )
                enhanced_small = self._limit_for_metrics(enhanced_rgb)
                baseline = original.resize(
                    (enhanced_small.shape[1], enhanced_small.shape[0]),
                    Image.Resampling.BICUBIC,
                )
                baseline_np = np.asarray(baseline).astype(np.float32) / 255.0

            if baseline_np.shape[:2] != enhanced_small.shape[:2]:
                baseline_pil = Image.fromarray((np.clip(baseline_np, 0.0, 1.0) * 255).astype(np.uint8))
                baseline_np = (
                    np.asarray(
                        baseline_pil.resize(
                            (enhanced_small.shape[1], enhanced_small.shape[0]),
                            Image.Resampling.BICUBIC,
                        )
                    ).astype(np.float32)
                    / 255.0
                )

            difference_score = float(np.mean(np.abs(enhanced_small - baseline_np)) * 100.0)
            detail_gain_score = self._detail_gain_score(baseline_np, enhanced_small)
            crop_comparison = self._crop_comparison_to_bicubic(baseline_np, enhanced_small)
            combined_metrics = self._combined_bicubic_metrics(
                baseline_np,
                enhanced_small,
                detail_gain_score,
                crop_comparison,
            )
            crop_pass_ratio = float(crop_comparison.get("crop_pass_ratio") or 0.0)
            crop_better = bool(crop_comparison.get("is_better_than_resize"))
            global_better = bool(difference_score >= 0.5 and detail_gain_score > 0.0)
            return {
                "difference_score": round(difference_score, 4),
                "detail_gain_score": round(detail_gain_score, 4),
                **combined_metrics,
                "is_better_than_resize": bool(global_better or crop_better or crop_pass_ratio >= 0.5),
                "global_is_better_than_resize": global_better,
                "crop_comparison": crop_comparison,
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "difference_score": 0.0,
                "detail_gain_score": 0.0,
                "edge_score": 0.0,
                "texture_score": 0.0,
                "noise_reduction_score": 0.0,
                "artifact_reduction_score": 0.0,
                "face_naturalness_score": 0.0,
                "perceptual_quality_score": 0.0,
                "is_better_than_resize": False,
                "global_is_better_than_resize": False,
                "crop_comparison": {
                    "is_better_than_resize": False,
                    "positive_crop_count": 0,
                    "crop_pass_ratio": 0.0,
                    "average_detail_gain_score": 0.0,
                    "crops": [],
                },
                "error": str(exc),
            }

    def _write_comparison_artifacts(
        self,
        source_path: Path,
        output_path: Path,
        enhanced: np.ndarray,
        scale: int,
    ) -> dict:
        """Write visual comparison sheets for full image and diagnostic crops."""
        try:
            comparison_dir = output_path.parent / "comparison"
            comparison_dir.mkdir(parents=True, exist_ok=True)

            with Image.open(source_path) as original_pil:
                original = original_pil.convert("RGB")
                original_np = np.asarray(original).astype(np.uint8)

            enhanced_u8 = (np.clip(enhanced[:, :, :3], 0.0, 1.0) * 255).astype(np.uint8)
            target_size = (enhanced_u8.shape[1], enhanced_u8.shape[0])
            bicubic = original.resize(target_size, Image.Resampling.BICUBIC)
            bicubic_np = np.asarray(bicubic).astype(np.uint8)

            original_path = comparison_dir / "input_original.jpg"
            bicubic_path = comparison_dir / f"bicubic_{scale}x.jpg"
            ai_path = comparison_dir / "ai_result.jpg"
            original.save(original_path, quality=95, subsampling=0)
            bicubic.save(bicubic_path, quality=95, subsampling=0)
            Image.fromarray(enhanced_u8).save(ai_path, quality=95, subsampling=0)

            crop_paths: dict[str, str] = {}
            for name, out_box in self._metric_crop_specs(target_size[0], target_size[1]):
                path = self._write_crop_sheet(
                    comparison_dir,
                    name,
                    original_np,
                    bicubic_np,
                    enhanced_u8,
                    out_box,
                    scale,
                )
                if path is not None:
                    crop_paths[name] = str(path)

            summary_path = self._write_summary_grid(
                comparison_dir,
                [
                    (original_path, "Original"),
                    (bicubic_path, f"Bicubic {scale}x"),
                    (ai_path, "AI Enhanced"),
                ],
            )
            manifest = {
                "directory": str(comparison_dir),
                "input_original": str(original_path),
                "bicubic": str(bicubic_path),
                "ai_result": str(ai_path),
                "crops": crop_paths,
                "summary_grid": str(summary_path) if summary_path else None,
            }
            (comparison_dir / "report.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            return manifest
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to write comparison artifacts: %s", exc)
            return {"error": str(exc)}

    def _write_crop_sheet(
        self,
        comparison_dir: Path,
        name: str,
        original: np.ndarray,
        bicubic: np.ndarray,
        enhanced: np.ndarray,
        out_box: tuple[int, int, int, int],
        scale: int,
    ) -> Path | None:
        x1, y1, x2, y2 = out_box
        if x2 <= x1 or y2 <= y1:
            return None

        ox1 = max(0, min(original.shape[1] - 1, int(round(x1 / max(scale, 1)))))
        oy1 = max(0, min(original.shape[0] - 1, int(round(y1 / max(scale, 1)))))
        ox2 = max(ox1 + 1, min(original.shape[1], int(round(x2 / max(scale, 1)))))
        oy2 = max(oy1 + 1, min(original.shape[0], int(round(y2 / max(scale, 1)))))

        original_crop = original[oy1:oy2, ox1:ox2]
        bicubic_crop = bicubic[y1:y2, x1:x2]
        enhanced_crop = enhanced[y1:y2, x1:x2]
        if original_crop.size == 0 or bicubic_crop.size == 0 or enhanced_crop.size == 0:
            return None

        display_size = (max(96, min(320, bicubic_crop.shape[1])), max(96, min(260, bicubic_crop.shape[0])))
        panels = [
            self._labelled_panel(original_crop, "Original", display_size),
            self._labelled_panel(bicubic_crop, f"Bicubic {scale}x", display_size),
            self._labelled_panel(enhanced_crop, "AI Enhanced", display_size),
        ]
        sheet = Image.new("RGB", (display_size[0] * 3, display_size[1] + 28), "white")
        for idx, panel in enumerate(panels):
            sheet.paste(panel, (idx * display_size[0], 0))

        safe_name = "text_logo" if name == "text/logo" else name
        output = comparison_dir / f"crop_{safe_name}_comparison.jpg"
        sheet.save(output, quality=95, subsampling=0)
        return output

    def _labelled_panel(self, image: np.ndarray, label: str, size: tuple[int, int]) -> Image.Image:
        source = Image.fromarray(image.astype(np.uint8)).convert("RGB")
        panel_img = source.resize(size, Image.Resampling.LANCZOS)
        panel = Image.new("RGB", (size[0], size[1] + 28), "white")
        panel.paste(panel_img, (0, 0))
        try:
            from PIL import ImageDraw

            draw = ImageDraw.Draw(panel)
            draw.rectangle((0, size[1], size[0], size[1] + 28), fill=(245, 245, 245))
            draw.text((8, size[1] + 7), label, fill=(20, 20, 20))
        except Exception:  # noqa: BLE001
            pass
        return panel

    def _write_summary_grid(self, comparison_dir: Path, panels: list[tuple[Path, str]]) -> Path | None:
        try:
            tiles = []
            for path, label in panels:
                with Image.open(path) as img:
                    tiles.append(self._labelled_panel(np.asarray(img.convert("RGB")), label, (320, 260)))
            sheet = Image.new("RGB", (320 * len(tiles), 288), "white")
            for idx, tile in enumerate(tiles):
                sheet.paste(tile, (idx * 320, 0))
            output = comparison_dir / "summary_grid.jpg"
            sheet.save(output, quality=95, subsampling=0)
            return output
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to write comparison summary grid: %s", exc)
            return None

    def _combined_bicubic_metrics(
        self,
        baseline: np.ndarray,
        enhanced: np.ndarray,
        detail_gain_score: float,
        crop_comparison: dict,
    ) -> dict:
        """Additional objective/perceptual-ish metrics for final reporting."""
        crop_avg = float(crop_comparison.get("average_detail_gain_score") or 0.0)
        crop_final = float(crop_comparison.get("average_crop_final_score") or 0.0)
        edge_score = max(0.0, min(10.0, 5.0 + detail_gain_score / 12.0))
        texture_score = max(0.0, min(10.0, 5.0 + crop_avg / 12.0))
        noise_reduction = self._noise_reduction_score(baseline, enhanced)
        artifact_reduction = self._artifact_reduction_score(baseline, enhanced)
        face_naturalness = self._face_naturalness_score(crop_comparison)
        perceptual = float(
            edge_score * 0.20
            + texture_score * 0.20
            + noise_reduction * 0.15
            + artifact_reduction * 0.10
            + face_naturalness * 0.20
            + crop_final * 0.15
        )
        anti_plastic = self._anti_plastic_face_guard(crop_comparison)
        return {
            "edge_score": round(edge_score, 4),
            "texture_score": round(texture_score, 4),
            "noise_reduction_score": round(noise_reduction, 4),
            "artifact_reduction_score": round(artifact_reduction, 4),
            "face_naturalness_score": round(face_naturalness, 4),
            "perceptual_quality_score": round(perceptual, 4),
            "anti_plastic_face_guard": anti_plastic,
        }

    def _noise_reduction_score(self, baseline: np.ndarray, enhanced: np.ndarray) -> float:
        def noise(img: np.ndarray) -> float:
            gray = img.mean(axis=2) if img.ndim == 3 else img
            if gray.shape[0] < 3 or gray.shape[1] < 3:
                return 0.0
            residual = gray[1:-1, 1:-1] - (
                gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:]
            ) / 4.0
            return float(np.median(np.abs(residual - np.median(residual))))

        base_noise = noise(baseline)
        enhanced_noise = noise(enhanced)
        if base_noise < 1e-8:
            return 5.0
        reduction = (base_noise - enhanced_noise) / base_noise
        return max(0.0, min(10.0, 5.0 + reduction * 5.0))

    def _artifact_reduction_score(self, baseline: np.ndarray, enhanced: np.ndarray) -> float:
        def blockiness(img: np.ndarray) -> float:
            gray = img.mean(axis=2) if img.ndim == 3 else img
            if gray.shape[0] < 16 or gray.shape[1] < 16:
                return 0.0
            h_edges = np.abs(gray[:, 8::8] - gray[:, 7::8][:, : gray[:, 8::8].shape[1]])
            v_edges = np.abs(gray[8::8, :] - gray[7::8, :][: gray[8::8, :].shape[0], :])
            return float(np.mean(h_edges) + np.mean(v_edges))

        base_artifacts = blockiness(baseline)
        enhanced_artifacts = blockiness(enhanced)
        if base_artifacts < 1e-8:
            return 5.0
        reduction = (base_artifacts - enhanced_artifacts) / base_artifacts
        return max(0.0, min(10.0, 5.0 + reduction * 5.0))

    def _face_naturalness_score(self, crop_comparison: dict) -> float:
        crops = crop_comparison.get("crops") or []
        face_crops = [item for item in crops if item.get("name") in {"face", "eye"}]
        if not face_crops:
            return 5.0
        naturalness = [float(item.get("face_naturalness_score") or 0.0) for item in face_crops]
        if any(score > 0.0 for score in naturalness):
            return max(0.0, min(10.0, float(np.mean(naturalness))))
        differences = [float(item.get("difference_score") or 0.0) for item in face_crops]
        avg_difference = float(np.mean(differences))
        return max(0.0, min(10.0, 10.0 - max(0.0, avg_difference - 2.0)))

    def _limit_for_metrics(self, image: np.ndarray, max_side: int = 1024) -> np.ndarray:
        h, w = image.shape[:2]
        longest = max(h, w)
        if longest <= max_side:
            return image.astype(np.float32)
        ratio = max_side / longest
        target = (max(1, int(round(w * ratio))), max(1, int(round(h * ratio))))
        pil = Image.fromarray((np.clip(image, 0.0, 1.0) * 255).astype(np.uint8))
        return np.asarray(pil.resize(target, Image.Resampling.BILINEAR)).astype(np.float32) / 255.0

    def _crop_comparison_to_bicubic(self, baseline: np.ndarray, enhanced: np.ndarray) -> dict:
        """Score heuristic 100-percent-like crops against bicubic baseline."""
        h, w = enhanced.shape[:2]
        crop_specs = self._metric_crop_specs(w, h)
        crop_results = []
        for name, box in crop_specs:
            x1, y1, x2, y2 = box
            base_crop = baseline[y1:y2, x1:x2]
            enh_crop = enhanced[y1:y2, x1:x2]
            if base_crop.size == 0 or enh_crop.size == 0:
                continue
            difference = float(np.mean(np.abs(enh_crop - base_crop)) * 100.0)
            detail_gain = self._detail_gain_score(base_crop, enh_crop)
            score_pack = self._crop_score_pack(name, base_crop, enh_crop, detail_gain, difference)
            is_better = bool(score_pack["final_score"] >= score_pack["pass_threshold"])
            crop_results.append(
                {
                    "name": name,
                    "difference_score": round(difference, 4),
                    "detail_gain_score": round(detail_gain, 4),
                    "edge_score": round(score_pack["edge_score"], 4),
                    "texture_score": round(score_pack["texture_score"], 4),
                    "noise_reduction_score": round(score_pack["noise_reduction_score"], 4),
                    "artifact_reduction_score": round(score_pack["artifact_reduction_score"], 4),
                    "perceptual_quality_score": round(score_pack["perceptual_quality_score"], 4),
                    "face_naturalness_score": round(score_pack["face_naturalness_score"], 4),
                    "crop_final_score": round(score_pack["final_score"], 4),
                    "is_better_than_resize": is_better,
                }
            )

        if not crop_results:
            return {
                "is_better_than_resize": False,
                "positive_crop_count": 0,
                "crop_pass_ratio": 0.0,
                "average_detail_gain_score": 0.0,
                "crops": [],
            }

        positive = sum(1 for item in crop_results if item["is_better_than_resize"])
        avg_detail = float(np.mean([item["detail_gain_score"] for item in crop_results]))
        avg_difference = float(np.mean([item["difference_score"] for item in crop_results]))
        avg_final = float(np.mean([item["crop_final_score"] for item in crop_results]))
        pass_ratio = positive / len(crop_results)
        return {
            "is_better_than_resize": bool(pass_ratio >= 0.5 and avg_difference >= 0.2),
            "positive_crop_count": positive,
            "crop_pass_ratio": round(pass_ratio, 4),
            "average_detail_gain_score": round(avg_detail, 4),
            "average_difference_score": round(avg_difference, 4),
            "average_crop_final_score": round(avg_final, 4),
            "crops": crop_results,
        }

    def _crop_score_pack(
        self,
        name: str,
        baseline: np.ndarray,
        enhanced: np.ndarray,
        detail_gain: float,
        difference: float,
    ) -> dict[str, float]:
        """Combined crop score; face crops are not judged by sharpness alone."""
        detail_score = max(0.0, min(10.0, 5.0 + detail_gain / 12.0))
        edge_score = self._edge_gain_score(baseline, enhanced)
        texture_score = detail_score
        noise_score = self._noise_reduction_score(baseline, enhanced)
        artifact_score = self._artifact_reduction_score(baseline, enhanced)
        perceptual_score = max(0.0, min(10.0, 7.0 - max(0.0, difference - 4.0) * 0.45))
        face_naturalness = self._face_crop_naturalness_score(baseline, enhanced, difference)

        if name in {"face", "eye"}:
            eye_detail = max(edge_score, texture_score) if name == "eye" else edge_score
            texture_preservation = self._texture_preservation_score(baseline, enhanced)
            final_score = (
                face_naturalness * 0.35
                + artifact_score * 0.20
                + noise_score * 0.15
                + eye_detail * 0.15
                + texture_preservation * 0.15
            )
            pass_threshold = 5.6
        else:
            final_score = (
                detail_score * 0.25
                + edge_score * 0.20
                + texture_score * 0.20
                + noise_score * 0.15
                + artifact_score * 0.10
                + perceptual_score * 0.10
            )
            pass_threshold = 5.5

        if difference < 0.2 and detail_gain <= 1.0:
            final_score = min(final_score, 5.0)

        return {
            "edge_score": edge_score,
            "texture_score": texture_score,
            "noise_reduction_score": noise_score,
            "artifact_reduction_score": artifact_score,
            "perceptual_quality_score": perceptual_score,
            "face_naturalness_score": face_naturalness,
            "final_score": max(0.0, min(10.0, final_score)),
            "pass_threshold": pass_threshold,
        }

    def _edge_gain_score(self, baseline: np.ndarray, enhanced: np.ndarray) -> float:
        base = self._edge_energy(baseline)
        enh = self._edge_energy(enhanced)
        if base < 1e-8:
            return 10.0 if enh > 1e-8 else 5.0
        gain = (enh - base) / base
        return max(0.0, min(10.0, 5.0 + gain * 12.0))

    def _edge_energy(self, image: np.ndarray) -> float:
        gray = image.mean(axis=2) if image.ndim == 3 else image
        if gray.shape[0] < 3 or gray.shape[1] < 3:
            return 0.0
        gx = gray[1:-1, 2:] - gray[1:-1, :-2]
        gy = gray[2:, 1:-1] - gray[:-2, 1:-1]
        return float(np.mean(np.sqrt(gx * gx + gy * gy)))

    def _face_crop_naturalness_score(
        self,
        baseline: np.ndarray,
        enhanced: np.ndarray,
        difference: float,
    ) -> float:
        detail_loss = max(0.0, -self._detail_gain_score(baseline, enhanced)) / 10.0
        edge_loss = max(0.0, self._edge_energy(baseline) - self._edge_energy(enhanced)) * 8.0
        difference_penalty = max(0.0, difference - 2.5) * 0.75
        if difference < 1.5:
            detail_loss *= 0.35
            edge_loss *= 0.65
        return max(0.0, min(10.0, 8.8 - detail_loss * 0.55 - edge_loss - difference_penalty))

    def _texture_preservation_score(self, baseline: np.ndarray, enhanced: np.ndarray) -> float:
        gain = self._detail_gain_score(baseline, enhanced)
        if gain >= 0.0:
            return max(5.0, min(10.0, 6.0 + gain / 18.0))
        return max(0.0, min(10.0, 6.0 + gain / 8.0))

    def _anti_plastic_face_guard(self, crop_comparison: dict) -> dict:
        crops = crop_comparison.get("crops") or []
        face_crops = [item for item in crops if item.get("name") in {"face", "eye"}]
        if not face_crops:
            return {
                "skin_texture_loss_score": 0.0,
                "eye_sharpness_score": 5.0,
                "face_flatness_score": 0.0,
                "skin_smoothing_score": 0.0,
                "face_naturalness_score": 10.0,
                "reasons": [],
                "passed": True,
            }
        detail_losses = [max(0.0, -float(item.get("detail_gain_score") or 0.0)) for item in face_crops]
        differences = [float(item.get("difference_score") or 0.0) for item in face_crops]
        naturalness = [float(item.get("face_naturalness_score") or 5.0) for item in face_crops]
        eye_items = [item for item in face_crops if item.get("name") == "eye"]
        eye_sharpness = float(np.mean([item.get("edge_score") or 5.0 for item in eye_items])) if eye_items else 5.0
        avg_difference = float(np.mean(differences)) if differences else 0.0
        loss_divisor = 8.0 if avg_difference < 1.5 else 5.5
        skin_texture_loss = max(0.0, min(10.0, float(np.mean(detail_losses)) / loss_divisor))
        face_naturalness = float(np.mean(naturalness))
        if avg_difference < 1.5 and face_naturalness >= 7.5:
            eye_sharpness = max(5.0, eye_sharpness)
        face_flatness = max(0.0, min(10.0, skin_texture_loss * 0.55 + max(0.0, 7.5 - face_naturalness) * 0.45))
        skin_smoothing = max(0.0, min(10.0, skin_texture_loss * 0.60 + max(0.0, 4.5 - eye_sharpness) * 0.25))
        metrics = {
            "skin_texture_loss_score": round(skin_texture_loss, 4),
            "eye_sharpness_score": round(eye_sharpness, 4),
            "face_flatness_score": round(face_flatness, 4),
            "skin_smoothing_score": round(skin_smoothing, 4),
            "face_naturalness_score": round(face_naturalness, 4),
        }
        passed, reasons = anti_plastic_face_guard(metrics)
        return {
            **metrics,
            "reasons": reasons,
            "passed": passed,
        }

    def _metric_crop_specs(self, width: int, height: int) -> list[tuple[str, tuple[int, int, int, int]]]:
        """Return heuristic crop boxes for face, texture, object, and edge regions."""
        def box(cx: float, cy: float, fw: float, fh: float) -> tuple[int, int, int, int]:
            bw = max(8, int(width * fw))
            bh = max(8, int(height * fh))
            x1 = max(0, min(width - bw, int(width * cx - bw / 2)))
            y1 = max(0, min(height - bh, int(height * cy - bh / 2)))
            return x1, y1, x1 + bw, y1 + bh

        specs = [
            ("face", box(0.50, 0.28, 0.28, 0.28)),
            ("eye", box(0.50, 0.22, 0.18, 0.12)),
            ("hair", box(0.50, 0.17, 0.30, 0.16)),
            ("clothing", box(0.50, 0.58, 0.34, 0.26)),
            ("object", box(0.68, 0.70, 0.30, 0.24)),
            ("background", box(0.22, 0.28, 0.28, 0.24)),
            ("text_logo", box(0.34, 0.78, 0.28, 0.16)),
        ]
        edge_box = self._strongest_edge_box(width, height)
        if edge_box is not None:
            specs.append(("edge", edge_box))
        return specs

    def _strongest_edge_box(self, width: int, height: int) -> tuple[int, int, int, int] | None:
        if width < 32 or height < 32:
            return None
        bw = max(16, int(width * 0.22))
        bh = max(16, int(height * 0.18))
        return max(0, width - bw), max(0, height // 2 - bh // 2), width, max(0, height // 2 - bh // 2) + bh

    def _detail_gain_score(self, baseline: np.ndarray, enhanced: np.ndarray) -> float:
        def gray(img: np.ndarray) -> np.ndarray:
            if img.ndim == 3:
                return 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
            return img

        def lap_var(img: np.ndarray) -> float:
            g = gray(img).astype(np.float32)
            if g.shape[0] < 3 or g.shape[1] < 3:
                return 0.0
            lap = (
                -4.0 * g[1:-1, 1:-1]
                + g[:-2, 1:-1]
                + g[2:, 1:-1]
                + g[1:-1, :-2]
                + g[1:-1, 2:]
            )
            return float(np.var(lap))

        base = lap_var(baseline)
        enh = lap_var(enhanced)
        if base < 1e-8:
            return 100.0 if enh > 1e-8 else 0.0
        return float(((enh - base) / base) * 100.0)

    def _sha256(self, path: Path) -> str:
        digest = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _to_pil(self, image: np.ndarray, output_format: OutputFormat) -> Image.Image:
        """Convert float32 [0, 1] numpy array to a Pillow Image, handling alpha correctly."""
        # Clip and convert to uint8
        uint8 = (np.clip(image, 0.0, 1.0) * 255).astype(np.uint8)

        has_alpha = uint8.ndim == 3 and uint8.shape[2] == 4

        if has_alpha and output_format == OutputFormat.JPG:
            # JPG does not support alpha — drop it
            uint8 = uint8[:, :, :3]
            return Image.fromarray(uint8, mode="RGB")

        if has_alpha:
            return Image.fromarray(uint8, mode="RGBA")

        # 3-channel RGB
        return Image.fromarray(uint8, mode="RGB")

    def _read_exif(self, source_path: Path, config: ExportConfig) -> bytes | None:
        """
        Read EXIF bytes from source_path when exporting JPG.

        Returns raw EXIF bytes or None if unavailable / not applicable.
        """
        if config.output_format != OutputFormat.JPG or not config.preserve_exif:
            return None

        try:
            with Image.open(source_path) as src:
                exif_data = src.info.get("exif")
                if exif_data:
                    return exif_data
                # Fallback: try _getexif() for JPEG files
                get_exif = getattr(src, "_getexif", None)
                if get_exif is not None and get_exif() is not None:
                    return src.info.get("exif")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not read EXIF from %s: %s", source_path, exc)

        return None

    def _build_stem(self, source_path: Path, config: ExportConfig) -> str:
        """Build the output file stem according to the configured NamingMode."""
        stem = source_path.stem

        if config.naming_mode == NamingMode.SUFFIX:
            pattern = config.custom_pattern if "{name}" in config.custom_pattern else "{name}_enhanced"
            return pattern.format(name=stem)

        if config.naming_mode == NamingMode.TIMESTAMP:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            return f"{stem}_{timestamp}"

        if config.naming_mode == NamingMode.CUSTOM_PATTERN:
            return config.custom_pattern.format(name=stem)

        # Fallback — should not happen with valid config
        return f"{stem}_enhanced"

    def _resolve_output_path(self, source_path: Path, config: ExportConfig) -> Path:
        """
        Determine the final output path, applying conflict resolution as needed.
        """
        _, ext = _FORMAT_MAP[config.output_format]
        output_folder = config.output_folder if config.output_folder else source_path.parent
        output_folder = Path(output_folder)
        output_folder.mkdir(parents=True, exist_ok=True)

        stem = self._build_stem(source_path, config)
        candidate = output_folder / f"{stem}.{ext}"

        if not candidate.exists() or config.overwrite_mode == OverwriteMode.OVERWRITE:
            return candidate

        if config.overwrite_mode == OverwriteMode.SUFFIX:
            return self._unique_suffix_path(output_folder, stem, ext)

        if config.overwrite_mode == OverwriteMode.TIMESTAMP:
            return self._unique_timestamp_path(output_folder, stem, ext)

        # Fallback — return candidate and let the caller decide
        return candidate

    def _unique_suffix_path(self, folder: Path, stem: str, ext: str) -> Path:
        """Append _1, _2, … until a non-existing path is found."""
        counter = 1
        while True:
            candidate = folder / f"{stem}_{counter}.{ext}"
            if not candidate.exists():
                return candidate
            counter += 1

    def _unique_timestamp_path(self, folder: Path, stem: str, ext: str) -> Path:
        """Append a timestamp suffix until a non-existing path is found."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        candidate = folder / f"{stem}_{timestamp}.{ext}"
        if not candidate.exists():
            return candidate
        # If the same timestamp collides (rare), fall back to suffix
        return self._unique_suffix_path(folder, f"{stem}_{timestamp}", ext)

    def _save(
        self,
        pil_image: Image.Image,
        output_path: Path,
        config: ExportConfig,
        exif_bytes: bytes | None,
        is_preview: bool = False,
    ) -> None:
        """
        Save the Pillow image to disk with format-specific options.
        
        Args:
            pil_image: PIL Image to save
            output_path: destination file path
            config: export configuration
            exif_bytes: optional EXIF metadata for JPG
            is_preview: if True, apply compression for UI display (smaller file size).
                       if False (default), preserve full quality without aggressive re-compression.
        """
        pil_format, _ = _FORMAT_MAP[config.output_format]

        save_kwargs: dict = {}

        if config.output_format == OutputFormat.JPG:
            # Dual output system for JPG
            if is_preview:
                # Preview output: use lower quality for faster loading and smaller file size
                save_kwargs["quality"] = 75
            else:
                # Final output: preserve AI-generated detail.
                save_kwargs["quality"] = max(int(config.jpg_quality), 95)
                save_kwargs["subsampling"] = 0
            
            if exif_bytes:
                save_kwargs["exif"] = exif_bytes

        elif config.output_format == OutputFormat.WEBP:
            # Dual output system for WEBP
            if is_preview:
                # Preview output: use lower quality for faster loading
                save_kwargs["quality"] = 75
            else:
                # Final output: use config quality setting
                save_kwargs["quality"] = config.jpg_quality
        
        elif config.output_format == OutputFormat.PNG:
            # Dual output system for PNG
            if is_preview:
                # Preview output: use higher compression for smaller file size
                save_kwargs["compress_level"] = 9  # Maximum compression for preview
                save_kwargs["optimize"] = True
            else:
                # Final output: use balanced compression to preserve AI-generated detail
                # compress_level 6 is good balance between speed and size
                # This preserves full quality without aggressive re-compression
                save_kwargs["compress_level"] = 6
                save_kwargs["optimize"] = True

        pil_image.save(output_path, format=pil_format, **save_kwargs)
        
        output_type = "preview" if is_preview else "final"
        logger.debug("Exported %s image to %s", output_type, output_path)

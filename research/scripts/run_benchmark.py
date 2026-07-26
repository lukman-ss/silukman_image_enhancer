#!/usr/bin/env python
import argparse
import csv
import itertools
import json
import yaml
import logging
import subprocess
import time
import sys
from datetime import datetime, timezone
from pathlib import Path
import hashlib
from typing import Dict, Any, List, Optional

# Setup root path to import project modules
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.models import ResearchOptions, ExportConfig, OutputFormat, OverwriteMode, TileConfig, ArtifactRecord, ProcessingMode
from pipeline.pipeline import Pipeline
from pipeline.exporter import Exporter
from app.preset_registry import PresetRegistry
from app.model_resolver import select_model
from app.analyzer import Analyzer
from app.preset_compatibility import check_preset_compatibility, CompatibilityStatus
from enhance import _backend_from_config, _image_type_for_selection
from research.models.research_run import (
    ResearchRun, ResearchIdentity, ResearchInput, ResearchRouting, 
    ResearchExecution, ResearchArtifacts, ResearchDecisions, 
    ResearchEvaluation, ResearchPerformance, StageMetrics, ArtifactLineageRecord
)
from research.evaluation.verdict import evaluate_research_quality, VerdictPolicy
from research.metrics.registry import MetricRegistry, MetricLabel
from research.metrics.common import MetricStatus
from research.scripts.preflight import StrictPreflightValidator, ResearchPreflightError
import research.metrics.full_reference
import research.metrics.perceptual
import research.metrics.category
import research.metrics.internal

logger = logging.getLogger(__name__)

def setup_logger():
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s: %(message)s"
    )

def get_git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"]).decode("utf-8").strip()
    except Exception:
        return "unknown"

def is_git_dirty() -> bool:
    try:
        return bool(subprocess.check_output(["git", "status", "--porcelain"]).strip())
    except Exception:
        return False

def evaluate_all_metrics(ref_path: Optional[Path], out_path: Path, config: dict) -> StageMetrics:
    stage_metrics = StageMetrics()
    if not out_path or not out_path.exists():
        stage_metrics.error = "Output image does not exist"
        return stage_metrics

    try:
        from PIL import Image
        import numpy as np
        
        # Load images
        with Image.open(out_path) as out_img:
            out_arr = np.array(out_img)
            
        ref_arr = None
        if ref_path and ref_path.exists():
            with Image.open(ref_path) as ref_img:
                ref_arr = np.array(ref_img)
                
        # Run through all registered metrics
        metrics = MetricRegistry.get_all()
        for metric in metrics:
            result = metric.calculate(ref_arr, out_arr, **config)
            
            # Place in the correct label group
            if metric.label == MetricLabel.INDEPENDENT_RESEARCH:
                stage_metrics.independent_research_metrics[metric.name] = result.to_dict()
            elif metric.label == MetricLabel.INTERNAL_GATE:
                stage_metrics.internal_gate_metrics[metric.name] = result.to_dict()
                
    except Exception as e:
        stage_metrics.error = f"Evaluation failed: {str(e)}"
        
    return stage_metrics

def run_preflight(preset_id: str, config_backend: str, ro: ResearchOptions, run_key: str) -> None:
    # Setup pipeline components
    registry = PresetRegistry()
    registry.load_from_json(PROJECT_ROOT / "app" / "config" / "presets.json")
    
    preset = registry.get_preset(preset_id)
    if not preset:
        logger.error(f"Preset {preset_id} not found")
        return
        
    requested_backend = config_backend if config_backend != "auto" else (preset.preferred_backend or "auto")
    
    # 2. Preflight validations
    validator = StrictPreflightValidator(ro)
    try:
        validator.run_all(preset.model_id, requested_backend)
    except ResearchPreflightError as e:
        logger.error(f"Preflight Validation Failed for run {run_key}: {e}")
        raise

def get_relative_path(path: Path) -> str:
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()

def execute_run(
    image_record: Dict[str, str], 
    preset_id: str, 
    backend_id: str, 
    model_id: str, 
    scale: int, 
    run_key: str, 
    config: Dict[str, Any], 
    args: argparse.Namespace,
    config_hash: str
) -> None:
    exp_id = config.get("experiment_id", "default_exp")
    run_id = f"run_{run_key}"
    
    ro_dict = config.get("research_options", {})
    output_root = Path(ro_dict.get("output_root", PROJECT_ROOT / "research" / "outputs"))
    
    ro = ResearchOptions(
        enabled=True,
        preserve_intermediate=ro_dict.get("preserve_intermediate", False),
        disable_quality_gate=ro_dict.get("disable_quality_gate", False),
        disable_postprocessing=ro_dict.get("disable_postprocessing", False),
        disable_face_safe_processing=ro_dict.get("disable_face_safe_processing", False),
        disable_fallback=ro_dict.get("disable_fallback", False),
        strict_model=config.get("strict_model", ro_dict.get("strict_model", False)),
        fail_on_model_fallback=config.get("fail_on_model_fallback", ro_dict.get("fail_on_model_fallback", False)),
        fail_on_resize_fallback=config.get("fail_on_resize_fallback", ro_dict.get("fail_on_resize_fallback", False)),
        fail_on_fallback=ro_dict.get("fail_on_fallback", False),
        deterministic=ro_dict.get("deterministic", True),
        seed=ro_dict.get("seed", 42),
        experiment_id=exp_id,
        run_id=run_id,
        output_root=output_root
    )

    out_dir = ro.output_root / ro.experiment_id / ro.run_id
    report_file = out_dir / "reports" / f"{run_key}_report.json"
    
    if args.resume and report_file.exists():
        logger.info(f"Skipping {run_key} (already exists)")
        return
        
    logger.info(f"Executing run: {run_key}")
    if args.dry_run:
        return

    run_start = time.perf_counter()
    
    # Init Models
    try:
        run_preflight(preset_id, backend_id, ro, run_key)
    except Exception as e:
        logger.error(f"Preflight failed for {run_key}: {e}")
        _create_failed_report(image_record, preset_id, backend_id, model_id, scale, run_key, config, config_hash, str(e), out_dir, report_file, ro)
        return

    try:
        import numpy as np
        from PIL import Image
        
        # Load input image
        in_path = PROJECT_ROOT / image_record["input_path"]
        with Image.open(in_path) as img:
            input_array = np.array(img.convert("RGB")).astype(np.float32) / 255.0
            width, height = img.size
            has_alpha = img.mode in ("RGBA", "LA")
            
        preset = PresetRegistry().get(preset_id)
        
        # 2b. Analyze image for routing diagnostics
        analyzer = Analyzer()
        analysis = analyzer.analyze(input_array)
        compat_result = check_preset_compatibility(preset.name, analysis.image_type, has_faces=analysis.has_faces)
        
        if compat_result.status == CompatibilityStatus.REJECTED and not ro.strict_model:
            raise ValueError(f"Preset rejected in non-strict mode: {compat_result.reason}")
        
        # Resolve model
        model_path, actual_backend_type, backend_config = select_model(
            backend=backend_id,
            scale=scale,
            model=model_id,
            processing_mode=ProcessingMode.AI_ENHANCE,
            image_type=analysis.image_type,
            strict_ai_mode=True,
            allow_fallback=not ro.disable_fallback
        )
        
        backend = _backend_from_config(actual_backend_type, model_path, backend_config)
        preset.model_id = str(backend_config.get("model_id") or preset.model_id)
        
        # 3. Runtime Guard
        actual_model = backend.model_spec.id if hasattr(backend, "model_spec") and backend.model_spec else model_id
        if ro.strict_model and actual_model != preset.model_id and preset.model_id != "auto":
            raise ResearchPreflightError(f"Strict Model mismatch: requested {preset.model_id}, actual {actual_model}")
            
        if ro.fail_on_model_fallback and backend.fallback_used:
            raise ResearchPreflightError("Strict Model fallback explicitly forbidden, but fallback was triggered.")
        
        pipeline = Pipeline(preset=preset, backend=backend, research_options=ro)
        
        artifacts = pipeline.process_with_artifacts(input_array, TileConfig(auto_tile=False))
        
        # Calculate metric processing time roughly
        inference_ms = (time.perf_counter() - run_start) * 1000

        # Export
        exporter = Exporter()
        export_config = ExportConfig(
            output_format=OutputFormat.PNG,
            output_folder=out_dir, 
            overwrite_mode=OverwriteMode.OVERWRITE
        )
        
        final_path = exporter.export(
            image=artifacts.final_user_output.data,
            source_path=in_path,
            config=export_config,
            pipeline_artifacts=artifacts,
            save_research_artifacts=True,
            research_options=ro
        )
        
        total_ms = (time.perf_counter() - run_start) * 1000
        
        # Construct metrics
        ref_path_str = image_record.get("reference_path")
        ref_path = PROJECT_ROOT / ref_path_str if ref_path_str else None
        
        metrics = {}
        for stage_name, art_path_str in [
            ("baseline_bicubic", exporter._get_artifact_path(out_dir, in_path, "baseline_bicubic")),
            ("baseline_lanczos", exporter._get_artifact_path(out_dir, in_path, "baseline_lanczos")),
            ("raw_model_output", exporter._get_artifact_path(out_dir, in_path, "raw_model_output")),
            ("scale_adapted_output", exporter._get_artifact_path(out_dir, in_path, "scale_adapted_output")),
            ("postprocessed_output", exporter._get_artifact_path(out_dir, in_path, "postprocessed_output")),
            ("face_safe_output", exporter._get_artifact_path(out_dir, in_path, "face_safe_output")),
            ("final_user_output", exporter._get_artifact_path(out_dir, in_path, "final_user_output"))
        ]:
            if art_path_str and Path(art_path_str).exists():
                metric_config = {
                    "allow_alignment": True,
                    "category": image_record.get("category", "")
                }
                metrics[stage_name] = evaluate_all_metrics(ref_path, Path(art_path_str), metric_config)

        # Hash helpers
        def _hash_file(p: Path) -> str:
            if not p or not p.exists(): return ""
            h = hashlib.sha256()
            h.update(p.read_bytes())
            return h.hexdigest()
            
        def _rec_to_lineage(stage: str) -> ArtifactLineageRecord:
            p_str = exporter._get_artifact_path(out_dir, in_path, stage)
            if not p_str or not Path(p_str).exists():
                return None
            return ArtifactLineageRecord(path=get_relative_path(Path(p_str)), sha256=_hash_file(Path(p_str)))

        lineage = {}
        for stage in ["baseline_bicubic", "baseline_lanczos", "raw_model_output", "scale_adapted_output", "postprocessed_output", "face_safe_output", "final_user_output"]:
            lin = _rec_to_lineage(stage)
            if lin:
                lineage[stage] = lin
                
        # Build ResearchRun
        rr = ResearchRun(
            identity=ResearchIdentity(
                schema_version="1.0.0",
                experiment_id=exp_id,
                run_id=run_id,
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
                git_commit=get_git_commit(),
                git_dirty=is_git_dirty(),
                config_hash=config_hash,
                seed=ro.seed
            ),
            input=ResearchInput(
                image_id=image_record["image_id"],
                input_path=image_record["input_path"],
                input_sha256=_hash_file(in_path),
                reference_path=image_record.get("reference_path"),
                reference_sha256=_hash_file(ref_path) if ref_path else None,
                declared_category=image_record.get("category"),
                detected_category=None,
                width=width,
                height=height,
                color_mode=img.mode,
                has_alpha=has_alpha,
                degradation_type=image_record.get("degradation_type"),
                degradation_parameters=json.loads(image_record.get("degradation_parameters", "{}") or "{}"),
                requested_scale=scale
            ),
            routing=ResearchRouting(
                requested_preset=preset_id,
                resolved_preset=preset.name,
                routing_strategy="explicit",
                routing_reason=compat_result.reason,
                candidate_models=[model_id],
                selected_model=backend.model_id,
                category_validation_result=compat_result.status.value
            ),
            execution=ResearchExecution(
                requested_model=model_id,
                actual_model=backend_config.get("model_actual") or backend_config.get("model_id"),
                model_sha256=None,
                requested_backend=backend_id,
                actual_backend=actual_backend_type,
                execution_provider=getattr(backend, "_execution_provider", "unknown"),
                native_model_scale=preset.scale_factor if hasattr(preset, "scale_factor") else 1,
                scale_adapter="internal_downscale" if backend.fallback_used else None,
                strict_model_match=(actual_model == preset.model_id) if preset.model_id != "auto" else False,
                fallback_attempted=backend.fallback_used
            ),
            artifacts=ResearchArtifacts(
                baseline_bicubic_path=lineage.get("baseline_bicubic").path if "baseline_bicubic" in lineage else None,
                baseline_lanczos_path=lineage.get("baseline_lanczos").path if "baseline_lanczos" in lineage else None,
                raw_model_output_path=lineage.get("raw_model_output").path if "raw_model_output" in lineage else None,
                scale_adapted_output_path=lineage.get("scale_adapted_output").path if "scale_adapted_output" in lineage else None,
                postprocessed_output_path=lineage.get("postprocessed_output").path if "postprocessed_output" in lineage else None,
                face_safe_output_path=lineage.get("face_safe_output").path if "face_safe_output" in lineage else None,
                final_user_output_path=lineage.get("final_user_output").path if "final_user_output" in lineage else None,
                final_output_source=artifacts.final_user_output.source_stage,
                artifact_lineage=lineage
            ),
            decisions=ResearchDecisions(
                quality_gate_enabled=not ro.disable_quality_gate,
                production_gate_verdict=backend._last_verdict if hasattr(backend, "_last_verdict") else "ACCEPT",
                fallback_enabled=not ro.disable_fallback,
                fallback_used=backend.fallback_used,
                fallback_reason=None
            ),
            evaluation=ResearchEvaluation(
                research_quality_result=evaluate_research_quality(
                    metrics.get("baseline_bicubic", StageMetrics()),
                    metrics.get("final_user_output", StageMetrics()),
                    VerdictPolicy()
                ),
                research_verdict_policy=VerdictPolicy().to_dict()
            ),
            performance=ResearchPerformance(
                model_load_ms=None,
                warmup_ms=None,
                inference_ms=inference_ms,
                scale_adapter_ms=None,
                postprocessing_ms=None,
                face_processing_ms=None,
                quality_gate_ms=None,
                export_ms=None,
                total_ms=total_ms,
                peak_ram_mb=None,
                peak_vram_mb=None
            ),
            metrics=metrics
        )
        
        # Make reports dir
        report_file.parent.mkdir(parents=True, exist_ok=True)
        report_file.write_text(rr.to_json(), encoding="utf-8")
        
    except Exception as e:
        logger.error(f"Run failed for {run_key}: {e}", exc_info=True)
        _create_failed_report(image_record, preset_id, backend_id, model_id, scale, run_key, config, config_hash, str(e), out_dir, report_file, ro)


def _create_failed_report(image_record, preset_id, backend_id, model_id, scale, run_key, config, config_hash, error_msg, out_dir, report_file, ro):
    # Construct a minimalist failed report
    exp_id = config.get("experiment_id", "default_exp")
    rr = ResearchRun(
        identity=ResearchIdentity(
            schema_version="1.0.0",
            experiment_id=exp_id,
            run_id=f"run_{run_key}",
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            git_commit=get_git_commit(),
            git_dirty=is_git_dirty(),
            config_hash=config_hash,
            seed=ro.seed
        ),
        input=ResearchInput(
            image_id=image_record["image_id"],
            input_path=image_record["input_path"],
            input_sha256="",
            reference_path=image_record.get("reference_path"),
            reference_sha256=None,
            declared_category=image_record.get("category"),
            detected_category=None,
            width=0,
            height=0,
            color_mode="RGB",
            has_alpha=False,
            degradation_type=image_record.get("degradation_type"),
            degradation_parameters=None,
            requested_scale=scale
        ),
        routing=ResearchRouting(
            requested_preset=preset_id,
            resolved_preset=preset_id,
            routing_strategy="explicit",
            routing_reason="failed preflight",
            candidate_models=[model_id],
            selected_model=model_id,
            category_validation_result=None
        ),
        execution=ResearchExecution(
            requested_model=model_id,
            actual_model=model_id,
            model_sha256=None,
            requested_backend=backend_id,
            actual_backend=backend_id,
            execution_provider="unknown",
            native_model_scale=scale,
            scale_adapter=None,
            strict_model_match=ro.strict_model,
            fallback_attempted=False
        ),
        artifacts=ResearchArtifacts(
            baseline_bicubic_path=None,
            baseline_lanczos_path=None,
            raw_model_output_path=None,
            scale_adapted_output_path=None,
            postprocessed_output_path=None,
            face_safe_output_path=None,
            final_user_output_path=None,
            final_output_source=None,
            artifact_lineage={}
        ),
        decisions=ResearchDecisions(
            quality_gate_enabled=not ro.disable_quality_gate,
            production_gate_verdict="FAIL",
            fallback_enabled=not ro.disable_fallback,
            fallback_used=False,
            fallback_reason=error_msg
        ),
        evaluation=ResearchEvaluation(
            research_quality_result="METRIC_ERROR",
            research_verdict_policy=VerdictPolicy().to_dict()
        ),
        performance=ResearchPerformance(
            model_load_ms=None, warmup_ms=None, inference_ms=None, scale_adapter_ms=None,
            postprocessing_ms=None, face_processing_ms=None, quality_gate_ms=None,
            export_ms=None, total_ms=None, peak_ram_mb=None, peak_vram_mb=None
        ),
        metrics={"final_user_output": StageMetrics(error=error_msg)}
    )
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(rr.to_json(), encoding="utf-8")


def generate_csv_summary(exp_id: str):
    import pandas as pd
    report_dir = PROJECT_ROOT / "research" / "outputs" / exp_id
    if not report_dir.exists():
        return
        
    rows = []
    for report_file in report_dir.rglob("*_report.json"):
        if "reports" not in report_file.parts:
            continue
        with open(report_file, "r") as f:
            data = json.load(f)
            
        row = {
            "experiment_id": data["identity"]["experiment_id"],
            "run_id": data["identity"]["run_id"],
            "image_id": data["input"]["image_id"],
            "preset": data["routing"]["requested_preset"],
            "backend": data["execution"]["requested_backend"],
            "model": data["execution"]["actual_model"],
            "scale": data["input"]["requested_scale"],
            "psnr": data["metrics"].get("final_user_output", {}).get("independent_research_metrics", {}).get("psnr", {}).get("value"),
            "ssim": data["metrics"].get("final_user_output", {}).get("independent_research_metrics", {}).get("ssim", {}).get("value"),
            "error": data["metrics"].get("final_user_output", {}).get("error"),
            "time_ms": data["performance"]["total_ms"]
        }
        rows.append(row)
        
    if rows:
        df = pd.DataFrame(rows)
        csv_path = PROJECT_ROOT / "research" / "analysis" / f"{exp_id}_summary.csv"
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(csv_path, index=False)
        logger.info(f"Summary CSV generated at {csv_path}")


def main():
    parser = argparse.ArgumentParser(description="Config-Driven Research Benchmark Runner")
    parser.add_argument("--config", required=True, type=str, help="Path to experiment config JSON/YAML")
    parser.add_argument("--manifest", type=str, default="research/datasets/manifest.csv", help="Dataset manifest CSV")
    parser.add_argument("--dry-run", action="store_true", help="Calculate matrix but do not run")
    parser.add_argument("--resume", action="store_true", help="Skip completed runs")
    parser.add_argument("--force", action="store_true", help="Force overwrite (ignore resume)")
    parser.add_argument("--only-image", type=str, help="Run only specific image_id")
    parser.add_argument("--only-method", type=str, help="Run only specific preset")
    parser.add_argument("--only-backend", type=str, help="Run only specific backend")
    
    # Strict fallback arguments
    parser.add_argument("--strict-model", action="store_true", help="Enable strict model preflight matching")
    parser.add_argument("--fail-on-model-fallback", action="store_true", help="Abort if AI model fallback is triggered")
    parser.add_argument("--fail-on-resize-fallback", action="store_true", help="Abort if standard resize fallback is triggered")
    
    args = parser.parse_args()
    setup_logger()
    
    config_path = PROJECT_ROOT / args.config
    
    with open(config_path, "r", encoding="utf-8") as f:
        if config_path.suffix in [".yaml", ".yml"]:
            config = yaml.safe_load(f)
        else:
            config = json.load(f)
            
    # Resolve manifest from config if present
    if "dataset" in config and isinstance(config["dataset"], dict):
        manifest_str = config["dataset"].get("manifest", args.manifest)
        target_split = config["dataset"].get("split")
    else:
        manifest_str = args.manifest
        target_split = None
        
    manifest_path = PROJECT_ROOT / manifest_str
        
    # Inject CLI args into config to override options
    if args.strict_model:
        config["strict_model"] = True
    if args.fail_on_model_fallback:
        config["fail_on_model_fallback"] = True
    if args.fail_on_resize_fallback:
        config["fail_on_resize_fallback"] = True

    with open(config_path, "r", encoding="utf-8") as f:
        config_str = f.read()
        config_hash = hashlib.sha256(config_str.encode()).hexdigest()[:8]
        
    images = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if args.only_image and row["image_id"] != args.only_image:
                continue
            if target_split and row.get("dataset_split") != target_split:
                continue
            images.append(row)
            
    # Resolve execution params from config
    exec_cfg = config.get("execution", config)
    scales = exec_cfg.get("scales", [2])
    presets = exec_cfg.get("presets", ["High Quality"])
    if args.only_method:
        presets = [args.only_method]
        
    backends = exec_cfg.get("backends", ["onnx_directml"])
    if args.only_backend:
        backends = [args.only_backend]
        
    models = exec_cfg.get("models", ["auto"])
    
    combinations = list(itertools.product(images, presets, backends, models, scales))
    logger.info(f"Calculated {len(combinations)} total combinations for config '{config_path.name}'.")
    if target_split:
        logger.info(f"Targeting split '{target_split}', found {len(images)} images.")
        
    if args.dry_run:
        logger.info("DRY-RUN mode active. Expected runs:")
        for (img_record, preset, backend, model, scale) in combinations:
            print(f" - {img_record['image_id']} | preset={preset} | backend={backend} | model={model} | scale={scale}x")
        logger.info("Exiting without execution.")
        return
        
    for (img_record, preset, backend, model, scale) in combinations:
        # Deterministic key
        key_str = f"{img_record['image_id']}_{preset}_{backend}_{model}_{scale}_{config_hash}"
        run_key = hashlib.md5(key_str.encode()).hexdigest()[:12]
        
        execute_run(img_record, preset, backend, model, scale, run_key, config, args, config_hash)
        
    if not args.dry_run:
        generate_csv_summary(config.get("experiment_id", "default_exp"))


if __name__ == "__main__":
    main()

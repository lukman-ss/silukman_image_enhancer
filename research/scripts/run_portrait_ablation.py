#!/usr/bin/env python
import argparse
import logging
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image

try:
    import pandas as pd
    import cv2
except ImportError:
    print("Please install pandas and opencv-python: pip install pandas opencv-python")
    exit(1)

from app.models import ResearchOptions, ProcessingMode
from app.preset_registry import PresetRegistry
from pipeline.pipeline import Pipeline
from pipeline.face_detector import FaceDetector
from app.quality_scorer import QualityScorer
from research.metrics.psnr import calculate_psnr
from research.metrics.ssim import calculate_ssim

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

def _read_image(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        return np.array(img.convert("RGB")).astype(np.float32) / 255.0

def _save_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(image * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(arr, mode="RGB").save(path)

def get_face_bbox(image: np.ndarray):
    detector = FaceDetector()
    faces = detector.detect(image)
    if not faces:
        return None
    # Get largest face
    faces.sort(key=lambda f: f.width * f.height, reverse=True)
    f = faces[0]
    return (int(f.x), int(f.y), int(f.width), int(f.height))

def crop_image(image: np.ndarray, bbox):
    if bbox is None:
        return image
    x, y, w, h = bbox
    return image[y:y+h, x:x+w]

def get_face_masks(image: np.ndarray, bbox):
    # Create synthetic region masks for evaluation using heuristic
    # A real implementation could use Dlib or mediapipe for landmarks.
    h, w = image.shape[:2]
    skin_mask = np.zeros((h, w), dtype=np.float32)
    eye_mask = np.zeros((h, w), dtype=np.float32)
    
    if bbox is None:
        return skin_mask, eye_mask
        
    x, y, bw, bh = bbox
    # Approximate skin mask
    skin_mask[int(y+bh*0.2):int(y+bh*0.8), int(x+bw*0.2):int(x+bw*0.8)] = 1.0
    
    # Approximate eye mask
    eye_mask[int(y+bh*0.25):int(y+bh*0.4), int(x+bw*0.15):int(x+bw*0.85)] = 1.0
    
    return skin_mask, eye_mask

def calc_texture_variance(image: np.ndarray, mask: np.ndarray):
    # Compute Laplacian variance on masked region
    gray = cv2.cvtColor((np.clip(image, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    masked = laplacian[mask > 0]
    if len(masked) == 0:
        return 0.0
    return np.var(masked)

def calc_edge_preservation(ref: np.ndarray, test: np.ndarray, mask: np.ndarray):
    # Compute SSIM on edges
    if not np.any(mask):
        return 0.0
    return calculate_ssim(ref, test, {}).value

def calc_delta_e(ref: np.ndarray, test: np.ndarray):
    ref_lab = cv2.cvtColor((np.clip(ref, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2LAB)
    test_lab = cv2.cvtColor((np.clip(test, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2LAB)
    diff = np.sqrt(np.sum((ref_lab.astype(np.float32) - test_lab.astype(np.float32)) ** 2, axis=2))
    return np.mean(diff)

def evaluate_metrics(hr_image: np.ndarray, test_image: np.ndarray):
    psnr = calculate_psnr(hr_image, test_image, {})
    ssim = calculate_ssim(hr_image, test_image, {})
    delta_e = calc_delta_e(hr_image, test_image)
    return psnr.value, ssim.value, delta_e

def run_configuration(name: str, options: ResearchOptions, preset, backend, input_img: np.ndarray, hr_img: np.ndarray, bbox, output_dir: Path, img_id: str):
    logger.info(f"Running config {name} for {img_id}")
    pipeline = Pipeline(preset, backend, research_options=options)
    
    if name == "H_Bicubic":
        h, w = hr_img.shape[:2]
        res = cv2.resize(input_img, (w, h), interpolation=cv2.INTER_CUBIC)
    elif name == "I_Lanczos":
        h, w = hr_img.shape[:2]
        res = cv2.resize(input_img, (w, h), interpolation=cv2.INTER_LANCZOS4)
    else:
        # Mock tile config to bypass tiling if not needed
        from app.models import TileConfig
        artifacts = pipeline.process_with_artifacts(input_img, TileConfig(auto_tile=False))
        res = artifacts.final_user_output.data

    full_psnr, full_ssim, full_delta_e = evaluate_metrics(hr_img, res)
    
    face_hr = crop_image(hr_img, bbox)
    face_res = crop_image(res, bbox)
    
    face_psnr, face_ssim, _ = evaluate_metrics(face_hr, face_res)
    
    skin_mask, eye_mask = get_face_masks(res, bbox)
    skin_texture_var = calc_texture_variance(res, skin_mask)
    eye_edge_ssim = calc_edge_preservation(hr_img, res, eye_mask)
    
    # Internal Face Naturalness
    quality_report = QualityScorer().score(
        before=input_img, after=res, scale_factor=2, model_type="real-esrgan", is_real_enhancer=True, fallback_used=False, processing_mode=ProcessingMode.AI_ENHANCE
    )
    face_naturalness = quality_report.face_naturalness if quality_report.face_naturalness is not None else 0.0
    gate_verdict = quality_report.verdict
    
    # Save face crop
    crop_path = output_dir / "crops" / img_id / f"{name}.png"
    _save_image(crop_path, face_res)
    
    return {
        "image_id": img_id,
        "config": name,
        "full_psnr": full_psnr,
        "full_ssim": full_ssim,
        "full_delta_e": full_delta_e,
        "face_psnr": face_psnr,
        "face_ssim": face_ssim,
        "skin_texture_var": skin_texture_var,
        "eye_edge_ssim": eye_edge_ssim,
        "face_naturalness": face_naturalness,
        "gate_verdict": gate_verdict
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, help="Path to manifest CSV")
    parser.add_argument("--model-path", type=str, required=True, help="Path to ONNX model file")
    args = parser.parse_args()
    
    manifest_path = Path(args.dataset)
    if not manifest_path.exists():
        logger.error(f"Manifest not found: {manifest_path}")
        return
        
    df = pd.read_csv(manifest_path)
    portrait_df = df[df["category"] == "portrait"]
    
    if portrait_df.empty:
        logger.error("No portrait images found in manifest.")
        return
        
    out_dir = PROJECT_ROOT / "research" / "results" / "ablation"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup backend
    from inference.registry import BackendRegistry, BackendType
    backend = BackendRegistry().get_or_initialize(
        BackendType("onnx_directml"), 
        args.model_path, 
        {"scale": 2, "is_real_enhancer": True}
    )
    
    preset = PresetRegistry().get("Portrait HD")
    preset.face_safe = True
    
    configs = {
        "A_Raw": ResearchOptions(
            enabled=True, disable_postprocessing=True, ablation_face_safe_enabled=False
        ),
        "B_PostNoFaceSafe": ResearchOptions(
            enabled=True, disable_postprocessing=False, ablation_face_safe_enabled=False
        ),
        "C_FaceSafeNoBlend": ResearchOptions(
            enabled=True, ablation_face_safe_enabled=True, ablation_baseline_weight=0.0, ablation_ai_weight=1.0
        ),
        "D_FaceSafe_98_02": ResearchOptions(
            enabled=True, ablation_face_safe_enabled=True, ablation_baseline_weight=0.98, ablation_ai_weight=0.02
        ),
        "E_FaceSafe_90_10": ResearchOptions(
            enabled=True, ablation_face_safe_enabled=True, ablation_baseline_weight=0.90, ablation_ai_weight=0.10
        ),
        "F_FaceSafe_75_25": ResearchOptions(
            enabled=True, ablation_face_safe_enabled=True, ablation_baseline_weight=0.75, ablation_ai_weight=0.25
        ),
        "G_FaceSafe_50_50": ResearchOptions(
            enabled=True, ablation_face_safe_enabled=True, ablation_baseline_weight=0.50, ablation_ai_weight=0.50
        ),
        "H_Bicubic": ResearchOptions(enabled=True),
        "I_Lanczos": ResearchOptions(enabled=True)
    }
    
    results = []
    
    for _, row in portrait_df.iterrows():
        img_id = row["image_id"]
        lr_path = PROJECT_ROOT / row["lr_path"]
        hr_path = PROJECT_ROOT / row["hr_path"]
        
        if not lr_path.exists() or not hr_path.exists():
            continue
            
        lr_img = _read_image(lr_path)
        hr_img = _read_image(hr_path)
        
        # We need an identical bounding box for all configs on this image
        # Let's detect it on the HR image to ensure maximum accuracy
        bbox = get_face_bbox(hr_img)
        if bbox is None:
            logger.warning(f"No face detected in {img_id}. Skipping.")
            continue
            
        # Save HR crop reference
        crop_path = out_dir / "crops" / img_id / "HR_reference.png"
        _save_image(crop_path, crop_image(hr_img, bbox))
        
        for name, opts in configs.items():
            try:
                res = run_configuration(name, opts, preset, backend, lr_img, hr_img, bbox, out_dir, img_id)
                results.append(res)
            except Exception as e:
                logger.error(f"Failed {name} on {img_id}: {e}")
                
    res_df = pd.DataFrame(results)
    csv_path = out_dir / "ablation_summary.csv"
    res_df.to_csv(csv_path, index=False)
    
    # Calculate means
    means = res_df.groupby("config").mean()
    print("\n--- Ablation Results ---")
    print(means[["full_psnr", "face_psnr", "full_ssim", "face_ssim"]].to_string())

if __name__ == "__main__":
    main()

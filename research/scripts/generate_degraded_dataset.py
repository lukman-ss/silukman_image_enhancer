#!/usr/bin/env python
import argparse
import json
import logging
import hashlib
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import cv2
import pandas as pd
from PIL import Image

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

def calculate_checksum(path: Path) -> str:
    sha256 = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            sha256.update(block)
    return sha256.hexdigest()

def read_image_readonly(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        return np.array(img.convert("RGBA")).astype(np.float32) / 255.0

def save_image(image: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "RGBA" if image.shape[2] == 4 else "RGB"
    arr = np.clip(image * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(arr, mode=mode).save(path)

def save_jpeg(image: np.ndarray, path: Path, quality: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Ensure RGB
    if image.shape[2] == 4:
        image = blend_alpha_to_white(image)
    arr = np.clip(image * 255.0, 0, 255).astype(np.uint8)
    img_bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])

def blend_alpha_to_white(image: np.ndarray) -> np.ndarray:
    if image.shape[2] == 3:
        return image
    rgb = image[:, :, :3]
    alpha = image[:, :, 3:]
    return rgb * alpha + 1.0 * (1.0 - alpha)

class DegradationPipeline:
    def __init__(self, seed: int):
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def apply(self, image: np.ndarray, method: str, params: Dict[str, Any], target_scale: int) -> np.ndarray:
        # Reset RNG per image to ensure determinism
        self.rng = np.random.default_rng(self.seed)
        h, w = image.shape[:2]
        target_h, target_w = h // target_scale, w // target_scale
        
        # Ensure dimensions match requested scale perfectly
        # We process on image, output target_h, target_w
        
        has_alpha = image.shape[2] == 4

        if method == "bicubic":
            return self._resize(image, target_w, target_h, cv2.INTER_CUBIC)
            
        elif method == "lanczos":
            return self._resize(image, target_w, target_h, cv2.INTER_LANCZOS4)
            
        elif method == "gaussian_blur_downscale":
            sigma = params.get("sigma", 1.5)
            ksize = int(sigma * 3) | 1
            blurred = self._apply_blur(image, ksize, sigma)
            return self._resize(blurred, target_w, target_h, cv2.INTER_CUBIC)
            
        elif method == "jpeg":
            quality = params.get("quality", 60)
            res = self._resize(image, target_w, target_h, cv2.INTER_CUBIC)
            return self._jpeg_compress(res, quality)
            
        elif method == "gaussian_noise":
            std = params.get("std", 0.05)
            res = self._resize(image, target_w, target_h, cv2.INTER_CUBIC)
            return self._add_gaussian_noise(res, std)
            
        elif method == "poisson_noise":
            scale = params.get("scale", 1.0)
            res = self._resize(image, target_w, target_h, cv2.INTER_CUBIC)
            return self._add_poisson_noise(res, scale)
            
        elif method == "blur_noise_jpeg":
            sigma = params.get("sigma", 1.0)
            std = params.get("std", 0.02)
            quality = params.get("quality", 70)
            ksize = int(sigma * 3) | 1
            
            img = self._apply_blur(image, ksize, sigma)
            img = self._resize(img, target_w, target_h, cv2.INTER_CUBIC)
            img = self._add_gaussian_noise(img, std)
            img = self._jpeg_compress(img, quality)
            return img
            
        elif method == "social_media":
            # Simulate repeated compression
            passes = params.get("passes", 3)
            base_quality = params.get("quality", 75)
            img = self._resize(image, target_w, target_h, cv2.INTER_CUBIC)
            
            for i in range(passes):
                # Decrease quality slightly each pass
                q = max(30, base_quality - i * 5)
                img = self._jpeg_compress(img, q)
            return img
            
        elif method == "color_subsampling":
            # Simulate 4:2:0 subsampling by downsampling chroma
            img = self._resize(image, target_w, target_h, cv2.INTER_CUBIC)
            img_bgr = cv2.cvtColor((np.clip(blend_alpha_to_white(img) if has_alpha else img, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            img_yuv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YUV)
            y, u, v = cv2.split(img_yuv)
            
            # Subsample chroma
            u_sub = cv2.resize(u, (target_w//2, target_h//2), interpolation=cv2.INTER_AREA)
            v_sub = cv2.resize(v, (target_w//2, target_h//2), interpolation=cv2.INTER_AREA)
            
            # Upsample back
            u_up = cv2.resize(u_sub, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
            v_up = cv2.resize(v_sub, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
            
            yuv_merged = cv2.merge([y, u_up, v_up])
            bgr_recon = cv2.cvtColor(yuv_merged, cv2.COLOR_YUV2BGR)
            rgb = cv2.cvtColor(bgr_recon, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            return rgb
            
        elif method == "low_light":
            # Global illumination scaling + noise amplification
            brightness = params.get("brightness", 0.3)
            noise_std = params.get("noise_std", 0.08)
            
            img = image * brightness
            img = self._resize(img, target_w, target_h, cv2.INTER_CUBIC)
            img = self._add_gaussian_noise(img, noise_std)
            # Clip and brighten slightly for visibility
            img = np.clip(img * (1.0 / (brightness + 0.1)), 0.0, 1.0)
            return img

        else:
            raise ValueError(f"Unknown degradation method: {method}")

    def _resize(self, image: np.ndarray, w: int, h: int, interpolation) -> np.ndarray:
        return cv2.resize(image, (w, h), interpolation=interpolation)

    def _apply_blur(self, image: np.ndarray, ksize: int, sigma: float) -> np.ndarray:
        if image.shape[2] == 4:
            rgb = cv2.GaussianBlur(image[:,:,:3], (ksize, ksize), sigma)
            a = cv2.GaussianBlur(image[:,:,3], (ksize, ksize), sigma)
            return np.concatenate([rgb, a[:,:,np.newaxis]], axis=2)
        return cv2.GaussianBlur(image, (ksize, ksize), sigma)
        
    def _jpeg_compress(self, image: np.ndarray, quality: int) -> np.ndarray:
        img = blend_alpha_to_white(image) if image.shape[2] == 4 else image
        arr = np.clip(img * 255.0, 0, 255).astype(np.uint8)
        img_bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        success, encoded = cv2.imencode('.jpg', img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not success:
            return img
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    def _add_gaussian_noise(self, image: np.ndarray, std: float) -> np.ndarray:
        noise = self.rng.normal(0, std, image[:,:,:3].shape).astype(np.float32)
        out = np.clip(image[:,:,:3] + noise, 0.0, 1.0)
        if image.shape[2] == 4:
            out = np.concatenate([out, image[:,:,3:]], axis=2)
        return out
        
    def _add_poisson_noise(self, image: np.ndarray, scale: float) -> np.ndarray:
        # Scale > 1 means more noise
        vals = 255.0 / scale
        rgb = image[:,:,:3]
        noisy = self.rng.poisson(rgb * vals) / float(vals)
        out = np.clip(noisy, 0.0, 1.0)
        if image.shape[2] == 4:
            out = np.concatenate([out, image[:,:,3:]], axis=2)
        return out

def generate_dataset(config_path: Path, dataset_name: str, force: bool, output_dir: Path = None):
    with open(config_path, "r") as f:
        config = json.load(f)
        
    if output_dir:
        dataset_dir = output_dir / dataset_name
    else:
        dataset_dir = PROJECT_ROOT / "research" / "datasets" / dataset_name
    hr_dir = dataset_dir / "hr"
    lr_dir = dataset_dir / "lr"
    manifest_path = dataset_dir / "manifest.csv"
    config_out_path = dataset_dir / "degradation_config.json"
    checksum_out_path = dataset_dir / "checksums.sha256"
    
    if dataset_dir.exists() and not force:
        logger.error(f"Dataset directory {dataset_dir} already exists. Use --force to overwrite.")
        return
        
    hr_dir.mkdir(parents=True, exist_ok=True)
    lr_dir.mkdir(parents=True, exist_ok=True)
    
    with open(config_out_path, "w") as f:
        json.dump(config, f, indent=2)
        
    manifest_rows = []
    checksums = []
    seen_ids = set()
    
    for item in config.get("items", []):
        image_id = item["image_id"]
        if image_id in seen_ids:
            logger.error(f"Duplicate image_id: {image_id}. Aborting.")
            return
        seen_ids.add(image_id)
        
        # hr_source could be absolute or relative
        hr_path_str = item["hr_source"]
        if Path(hr_path_str).is_absolute():
            hr_source = Path(hr_path_str)
        else:
            hr_source = PROJECT_ROOT / hr_path_str
            
        if not hr_source.exists():
            logger.error(f"HR source not found: {hr_source}")
            return
            
        hr_checksum = calculate_checksum(hr_source)
        
        # Copy HR if it's not already in hr_dir (we don't copy if it's external, or maybe we link/copy it?)
        # Requirement: HR tidak boleh diubah. We will just symlink or keep the reference. But let's copy to HR dir.
        hr_dest = hr_dir / f"{image_id}{hr_source.suffix}"
        import shutil
        if not hr_dest.exists() or force:
            shutil.copy2(hr_source, hr_dest)
        
        hr_img = read_image_readonly(hr_dest)
        h, w = hr_img.shape[:2]
        
        scale = item.get("scale", 2)
        degradation = item.get("degradation", "bicubic")
        params = item.get("degradation_parameters", {})
        seed = item.get("seed", 42)
        
        pipeline = DegradationPipeline(seed)
        lr_img = pipeline.apply(hr_img, degradation, params, scale)
        
        # Save LR (use JPG if jpeg degradation, otherwise PNG)
        is_jpeg = degradation in {"jpeg", "social_media", "blur_noise_jpeg"}
        ext = ".jpg" if is_jpeg else ".png"
        lr_dest = lr_dir / f"{image_id}{ext}"
        
        if is_jpeg:
            save_jpeg(lr_img, lr_dest, quality=params.get("quality", 95))
        else:
            save_image(lr_img, lr_dest)
            
        lr_checksum = calculate_checksum(lr_dest)
        checksums.append(f"{hr_checksum} *hr/{hr_dest.name}")
        checksums.append(f"{lr_checksum} *lr/{lr_dest.name}")
        
        manifest_rows.append({
            "image_id": image_id,
            "source_id": item.get("source_id", ""),
            "category": item.get("category", ""),
            "HR_path": f"hr/{hr_dest.name}",
            "LR_path": f"lr/{lr_dest.name}",
            "scale": scale,
            "degradation": degradation,
            "degradation_parameters": json.dumps(params),
            "seed": seed,
            "width": lr_img.shape[1],
            "height": lr_img.shape[0],
            "HR_checksum": hr_checksum,
            "LR_checksum": lr_checksum,
            "source_url": item.get("source_url", ""),
            "creator": item.get("creator", ""),
            "source_license": item.get("source_license", ""),
            "redistribution_permission": item.get("redistribution_permission", ""),
            "local_modifications": item.get("local_modifications", "")
        })
        
    df = pd.DataFrame(manifest_rows)
    df.to_csv(manifest_path, index=False)
    
    with open(checksum_out_path, "w") as f:
        f.write("\n".join(checksums) + "\n")
        
    logger.info(f"Dataset {dataset_name} generated successfully with {len(manifest_rows)} items.")

def main():
    parser = argparse.ArgumentParser(description="Generate controlled degradation dataset")
    parser.add_argument("--config", type=str, required=True, help="Path to input config JSON")
    parser.add_argument("--dataset-name", type=str, required=True, help="Name of output dataset")
    parser.add_argument("--force", action="store_true", help="Force overwrite existing dataset")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory (overrides default)")
    
    args = parser.parse_args()
    out_dir = Path(args.output_dir) if args.output_dir else None
    generate_dataset(Path(args.config), args.dataset_name, args.force, out_dir)

if __name__ == "__main__":
    main()

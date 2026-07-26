"""
Generate Comparison Grids for Image Enhancer.
"""

import argparse
import json
import logging
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

COLUMNS = [
    ("LR Input", "input_image.png"),
    ("Bicubic", "baseline_bicubic.png"),
    ("Lanczos", "baseline_lanczos.png"),
    ("Raw Model Output", "raw_model_output.png"),
    ("Postprocessed Output", "postprocessed_output.png"),
    ("Face-Safe Output", "face_safe_output.png"),
    ("Final User Output", "final_user_output.png"),
    ("HR Reference", "hr_reference.png")
]

def load_font(img_height):
    size = max(12, int(img_height * 0.015))
    try:
        return ImageFont.truetype("arial.ttf", size=size)
    except IOError:
        return ImageFont.load_default()

def draw_watermark(img, text_lines, is_nearest=False):
    if img.mode not in ("RGB", "RGBA"):
        img = img.convert("RGBA")
    else:
        img = img.convert("RGBA")
        
    font = load_font(img.height)
    draw = ImageDraw.Draw(img)
    
    if is_nearest:
        text_lines = text_lines + ["Note: Resized with NEAREST"]
        
    margin = 5
    max_w = 0
    total_h = 0
    for line in text_lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        max_w = max(max_w, w)
        total_h += h + 4
        
    rect_x1 = margin
    rect_y1 = margin
    rect_x2 = margin + max_w + 10
    rect_y2 = margin + total_h + 10

    overlay = Image.new("RGBA", img.size, (255, 255, 255, 0))
    overlay_draw = ImageDraw.Draw(overlay)
    overlay_draw.rectangle([rect_x1, rect_y1, rect_x2, rect_y2], fill=(0, 0, 0, 180))
    
    y = margin + 5
    for line in text_lines:
        overlay_draw.text((margin + 5, y), line, font=font, fill=(255, 255, 255, 255))
        bbox = overlay_draw.textbbox((0, 0), line, font=font)
        y += (bbox[3] - bbox[1]) + 4
        
    return Image.alpha_composite(img, overlay).convert("RGB")

def validate_crop(coords, img_size):
    x, y, w, h = coords
    img_w, img_h = img_size
    if x < 0 or y < 0 or x + w > img_w or y + h > img_h:
        logger.warning(f"Crop {coords} exceeds image {img_size}. Adjusting.")
        x = max(0, min(x, img_w - 1))
        y = max(0, min(y, img_h - 1))
        w = min(w, img_w - x)
        h = min(h, img_h - y)
    return [x, y, w, h]

def get_crop_coords(image_id, config, img_size):
    if not config:
        return None
    crops = config.get("crops", {})
    coords = crops.get(image_id) or crops.get("default")
    if not coords:
        return None
    return validate_crop(coords, img_size)

def generate_comparison_grid():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports-dir", required=True, help="Directory with .report.json files")
    parser.add_argument("--config", help="JSON config for crops and hr references")
    parser.add_argument("--out-dir", default="research/results/grids", help="Output directory")
    args = parser.parse_args()

    reports_dir = Path(args.reports_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    config = {}
    if args.config and Path(args.config).exists():
        with open(args.config, "r", encoding="utf-8") as f:
            config = json.load(f)

    reports = list(reports_dir.glob("*.report.json"))
    if not reports:
        logger.error(f"No .report.json found in {reports_dir}")
        return

    # Group by image_id (source stem)
    images_data = {}
    for rpath in reports:
        with open(rpath, "r", encoding="utf-8") as f:
            meta = json.load(f)
            
        source_path = Path(meta.get("source", ""))
        image_id = source_path.stem
        method = meta.get("resolved_preset", meta.get("preset", "Unknown"))
        fallback_status = meta.get("fallback_used", False)
        
        if image_id not in images_data:
            images_data[image_id] = {}
            
        # Locate artifacts dir
        output_path = Path(meta.get("output", ""))
        artifacts_dir = output_path.parent / f"{output_path.stem}_artifacts"
        
        if not artifacts_dir.exists():
            # Check research strict structure
            if meta.get("is_research"):
                artifacts_dir = output_path.parent.parent
            else:
                logger.warning(f"No artifacts found for {output_path}")
                continue
                
        images_data[image_id][method] = {
            "meta": meta,
            "artifacts_dir": artifacts_dir,
            "is_research": meta.get("is_research", False)
        }

    for image_id, methods_data in images_data.items():
        logger.info(f"Processing grids for {image_id}")
        hr_path = config.get("hr_references", {}).get(image_id)
        hr_img = Image.open(hr_path).convert("RGB") if hr_path and Path(hr_path).exists() else None
        
        for method, data in methods_data.items():
            meta = data["meta"]
            artifacts_dir = data["artifacts_dir"]
            is_research = data["is_research"]
            
            loaded_imgs = {}
            target_size = None
            
            for stage_label, filename in COLUMNS:
                if stage_label == "HR Reference":
                    if hr_img:
                        loaded_imgs[stage_label] = hr_img
                    continue
                    
                # Locate file
                if is_research:
                    mapping = {
                        "LR Input": "input",
                        "Bicubic": "baselines",
                        "Lanczos": "baselines",
                        "Raw Model Output": "raw_model",
                        "Postprocessed Output": "postprocessed",
                        "Face-Safe Output": "face_safe",
                        "Final User Output": "final"
                    }
                    folder = mapping.get(stage_label)
                    file_path = artifacts_dir / folder / f"{image_id}_{filename.split('_', 1)[-1]}" if folder else None
                    if folder == "baselines":
                        file_path = artifacts_dir / folder / f"{image_id}_{filename.replace('baseline_', '')}"
                else:
                    file_path = artifacts_dir / filename
                    
                if file_path and file_path.exists():
                    img = Image.open(file_path).convert("RGB")
                    loaded_imgs[stage_label] = img
                    if stage_label == "Final User Output":
                        target_size = img.size
                        
            if not target_size:
                target_size = next(iter(loaded_imgs.values())).size if loaded_imgs else (512, 512)
                
            # Process and standardize sizes
            row_images = []
            for stage_label, _ in COLUMNS:
                if stage_label not in loaded_imgs:
                    continue
                    
                img = loaded_imgs[stage_label]
                is_nearest = False
                
                # Resize if needed
                if img.size != target_size:
                    if stage_label == "LR Input":
                        img = img.resize(target_size, Image.Resampling.NEAREST)
                        is_nearest = True
                    else:
                        img = img.resize(target_size, Image.Resampling.LANCZOS)
                        
                # Watermark
                fallback_used = meta.get("fallback_used", False)
                stage_display = stage_label
                if "Model Output" in stage_label and fallback_used:
                    stage_display = stage_label + " (FALLBACK - NOT RAW AI)"
                    
                text_lines = [
                    f"Image: {image_id}",
                    f"Method: {method}",
                    f"Stage: {stage_display}",
                    f"Model: {meta.get('resolved_model')}",
                    f"Backend: {meta.get('backend')}",
                    f"Fallback: {fallback_used}"
                ]
                img = draw_watermark(img, text_lines, is_nearest)
                loaded_imgs[stage_label] = img
                row_images.append(img)
                
            if not row_images:
                continue
                
            # Full Comparison PNG (Horizontal Stack)
            total_width = sum(i.width for i in row_images)
            max_height = max(i.height for i in row_images)
            grid = Image.new("RGB", (total_width, max_height))
            x_offset = 0
            for img in row_images:
                grid.paste(img, (x_offset, 0))
                x_offset += img.width
            
            grid_path = out_dir / f"{image_id}_{method}_full_grid.png"
            grid.save(grid_path, format="PNG")
            
            # Crop Comparison PNG
            coords = get_crop_coords(image_id, config, target_size)
            if coords:
                x, y, w, h = coords
                crop_images = [img.crop((x, y, x+w, y+h)) for img in row_images]
                c_total_width = sum(i.width for i in crop_images)
                c_max_height = max(i.height for i in crop_images)
                c_grid = Image.new("RGB", (c_total_width, c_max_height))
                cx_offset = 0
                for c_img in crop_images:
                    c_grid.paste(c_img, (cx_offset, 0))
                    cx_offset += c_img.width
                
                c_grid_path = out_dir / f"{image_id}_{method}_crop_grid.png"
                c_grid.save(c_grid_path, format="PNG")

    # Generate Contact Sheet per Image (all methods for an image)
    for image_id, methods_data in images_data.items():
        logger.info(f"Generating contact sheet per image: {image_id}")
        image_grids = list(out_dir.glob(f"{image_id}_*_full_grid.png"))
        if not image_grids:
            continue
            
        imgs = [Image.open(p) for p in sorted(image_grids)]
        max_w = max(i.width for i in imgs)
        total_h = sum(i.height for i in imgs)
        contact_sheet = Image.new("RGB", (max_w, total_h))
        
        y_offset = 0
        for img in imgs:
            contact_sheet.paste(img, (0, y_offset))
            y_offset += img.height
            
        contact_sheet.save(out_dir / f"{image_id}_contact_sheet.png", format="PNG")

    # Generate Contact Sheet per Method (all images for a method)
    all_methods = set()
    for m_data in images_data.values():
        all_methods.update(m_data.keys())
        
    for method in all_methods:
        logger.info(f"Generating contact sheet per method: {method}")
        method_grids = list(out_dir.glob(f"*_{method}_full_grid.png"))
        if not method_grids:
            continue
            
        imgs = [Image.open(p) for p in sorted(method_grids)]
        max_w = max(i.width for i in imgs)
        total_h = sum(i.height for i in imgs)
        contact_sheet = Image.new("RGB", (max_w, total_h))
        
        y_offset = 0
        for img in imgs:
            contact_sheet.paste(img, (0, y_offset))
            y_offset += img.height
            
        # Clean filename to avoid path issues
        clean_method = "".join(c for c in method if c.isalnum() or c in (' ', '_', '-')).strip()
        contact_sheet.save(out_dir / f"method_{clean_method}_contact_sheet.png", format="PNG")

    logger.info("Grids generated successfully.")

if __name__ == "__main__":
    generate_comparison_grid()

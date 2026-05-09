#!/usr/bin/env python3
"""CLI tool untuk membandingkan gambar sebelum dan sesudah enhancement.

Usage:
    python tools/compare_images.py input.jpg output.jpg --scale 4
    python tools/compare_images.py input.jpg output.jpg --scale 4 --report
    python tools/compare_images.py input.jpg output.jpg --scale 4 --crops face,eye,hair,clothing,object,background,edge

Output contoh:
    Scale Pass:        YES
    Sharpness Before:  2.34  |  After: 6.78
    Noise Before:      0.45  |  After: 0.21
    Enhancement Score: 0.62
    Verdict:           GOOD
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Add parent directory to path untuk import app module
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from PIL import Image

from app.quality_scorer import QualityScorer


def load_image(path: str) -> np.ndarray:
    """Load image dari path dan konversi ke numpy array RGB."""
    img = Image.open(path)
    if img.mode == "RGBA":
        # Convert RGBA to RGB dengan background putih
        background = Image.new("RGB", img.size, (255, 255, 255))
        background.paste(img, mask=img.split()[3])
        img = background
    elif img.mode != "RGB":
        img = img.convert("RGB")
    return np.array(img)


def export_crop_comparison(
    before: np.ndarray,
    after: np.ndarray,
    crop_type: str,
    output_dir: Path,
    scale: int,
) -> None:
    """Ekspor crop comparison: original, bicubic baseline, AI enhanced."""
    bh, bw = before.shape[:2]
    ah, aw = after.shape[:2]
    before_box = crop_box(crop_type, bw, bh)
    if before_box is None:
        return

    b_x1, b_y1, b_x2, b_y2 = before_box
    a_x1, a_y1, a_x2, a_y2 = [int(v * scale) for v in before_box]
    a_x1, a_y1 = max(0, a_x1), max(0, a_y1)
    a_x2, a_y2 = min(aw, a_x2), min(ah, a_y2)

    before_crop = before[b_y1:b_y2, b_x1:b_x2]
    after_crop = after[a_y1:a_y2, a_x1:a_x2]
    bicubic_full = np.array(
        Image.fromarray(before).resize(
            (bw * scale, bh * scale),
            Image.Resampling.BICUBIC,
        )
    )
    bicubic_crop = bicubic_full[a_y1:a_y2, a_x1:a_x2]

    display_size = (before_crop.shape[1], before_crop.shape[0])
    bicubic_crop_resized = np.array(
        Image.fromarray(bicubic_crop).resize(display_size, Image.Resampling.LANCZOS)
    )
    after_crop_resized = np.array(
        Image.fromarray(after_crop).resize(
            display_size,
            Image.Resampling.LANCZOS
        )
    )
    
    comparison = np.hstack([before_crop, bicubic_crop_resized, after_crop_resized])
    
    # Simpan
    output_path = output_dir / f"crop_comparison_{crop_type}.png"
    Image.fromarray(comparison).save(output_path)
    print(f"Crop comparison saved: {output_path}")


def crop_box(crop_type: str, width: int, height: int) -> tuple[int, int, int, int] | None:
    def box(cx: float, cy: float, fw: float, fh: float) -> tuple[int, int, int, int]:
        bw = max(8, int(width * fw))
        bh = max(8, int(height * fh))
        x1 = max(0, min(width - bw, int(width * cx - bw / 2)))
        y1 = max(0, min(height - bh, int(height * cy - bh / 2)))
        return x1, y1, x1 + bw, y1 + bh

    boxes = {
        "center": box(0.50, 0.50, 0.25, 0.25),
        "detail": box(0.72, 0.20, 0.20, 0.20),
        "face": box(0.50, 0.28, 0.30, 0.30),
        "eye": box(0.50, 0.22, 0.18, 0.12),
        "hair": box(0.50, 0.17, 0.30, 0.16),
        "clothing": box(0.50, 0.58, 0.34, 0.26),
        "object": box(0.68, 0.70, 0.30, 0.24),
        "background": box(0.22, 0.28, 0.28, 0.24),
        "edge": box(0.78, 0.50, 0.22, 0.18),
        "text": box(0.34, 0.78, 0.28, 0.16),
    }
    return boxes.get(crop_type)


def main() -> int:
    """Main entry point untuk CLI compare tool."""
    parser = argparse.ArgumentParser(
        description="Compare images before and after enhancement",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python tools/compare_images.py input.jpg output.jpg --scale 4
  python tools/compare_images.py input.jpg output.jpg --scale 4 --report
  python tools/compare_images.py input.jpg output.jpg --scale 4 --crops face,center,detail
        """
    )
    
    parser.add_argument(
        "before",
        type=str,
        help="Path to input image (before enhancement)"
    )
    
    parser.add_argument(
        "after",
        type=str,
        help="Path to output image (after enhancement)"
    )
    
    parser.add_argument(
        "--scale",
        type=int,
        required=True,
        help="Expected scale factor (1, 2, 4, 8)"
    )
    
    parser.add_argument(
        "--report",
        action="store_true",
        help="Save detailed JSON report to file"
    )
    
    parser.add_argument(
        "--crops",
        type=str,
        help="Comma-separated list of crop regions to export (face,eye,hair,clothing,object,background,edge,text,center,detail)"
    )
    
    args = parser.parse_args()
    
    # Validasi input files
    before_path = Path(args.before)
    after_path = Path(args.after)
    
    if not before_path.exists():
        print(f"Error: Input file not found: {before_path}", file=sys.stderr)
        return 1
    
    if not after_path.exists():
        print(f"Error: Output file not found: {after_path}", file=sys.stderr)
        return 1
    
    # Load images
    try:
        before = load_image(str(before_path))
        after = load_image(str(after_path))
    except Exception as e:
        print(f"Error loading images: {e}", file=sys.stderr)
        return 1
    
    # Run quality scoring
    scorer = QualityScorer()
    report = scorer.score(before, after, args.scale)
    
    # Hitung sharpness dan noise untuk before dan after
    # (QualityScorer sudah menghitung delta, kita perlu nilai absolut)
    from app.quality_scorer import _sobel_energy, _mad_noise, _to_gray_float
    
    gray_before = _to_gray_float(before)
    gray_after = _to_gray_float(after)
    
    sharpness_before = _sobel_energy(gray_before)
    sharpness_after = _sobel_energy(gray_after)
    
    noise_before = _mad_noise(gray_before)
    noise_after = _mad_noise(gray_after)
    
    # Check dimensi untuk Scale Pass
    bh, bw = before.shape[:2]
    ah, aw = after.shape[:2]
    expected_h = bh * args.scale
    expected_w = bw * args.scale
    scale_pass = (ah == expected_h) and (aw == expected_w)
    
    # Print output
    print()
    print(f"Scale Pass:        {'YES' if scale_pass else 'NO'}")
    print(f"Sharpness Before:  {sharpness_before:.2f}  |  After: {sharpness_after:.2f}")
    print(f"Noise Before:      {noise_before:.2f}  |  After: {noise_after:.2f}")
    print(f"Enhancement Score: {report.enhancement_score:.2f}")
    print(f"Verdict:           {report.verdict}")
    print()
    
    if report.notes:
        print("Notes:")
        for note in report.notes:
            print(f"  - {note}")
        print()
    
    # Save detailed report jika diminta
    if args.report:
        report_data = {
            "before": str(before_path),
            "after": str(after_path),
            "scale_factor": args.scale,
            "dimensions": {
                "before": {"width": bw, "height": bh},
                "after": {"width": aw, "height": ah},
                "expected": {"width": expected_w, "height": expected_h},
            },
            "scale_pass": scale_pass,
            "metrics": {
                "sharpness_before": round(sharpness_before, 4),
                "sharpness_after": round(sharpness_after, 4),
                "noise_before": round(noise_before, 4),
                "noise_after": round(noise_after, 4),
            },
            "quality_report": {
                "detail_score": report.detail_score,
                "sharpness_score": report.sharpness_score,
                "noise_score": report.noise_score,
                "artifact_score": report.artifact_score,
                "naturalness_score": report.naturalness_score,
                "color_score": report.color_score,
                "enhancement_score": report.enhancement_score,
                "verdict": report.verdict,
                "notes": report.notes,
            }
        }
        
        report_path = after_path.parent / f"{after_path.stem}_comparison_report.json"
        with open(report_path, "w") as f:
            json.dump(report_data, f, indent=2)
        
        print(f"Detailed report saved: {report_path}")
        print()
    
    # Export crop comparisons jika diminta
    if args.crops:
        crop_types = [c.strip() for c in args.crops.split(",")]
        output_dir = after_path.parent / "crop_comparisons"
        output_dir.mkdir(exist_ok=True)
        
        for crop_type in crop_types:
            if crop_box(crop_type, before.shape[1], before.shape[0]) is not None:
                export_crop_comparison(before, after, crop_type, output_dir, args.scale)
            else:
                print(f"Warning: Unknown crop type '{crop_type}', skipping", file=sys.stderr)
        
        print()
    
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""generate_baseline.py - Generate baseline bicubic resizes for the sample dataset."""
from __future__ import annotations

from pathlib import Path
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
INPUT_DIR = PROJECT_ROOT / "samples" / "input"
BASELINE_DIR = PROJECT_ROOT / "samples" / "output_baseline"


def generate_baselines() -> None:
    BASELINE_DIR.mkdir(parents=True, exist_ok=True)
    input_files = list(INPUT_DIR.glob("*_input.jpg"))
    
    if not input_files:
        # Fallback to general scan if naming pattern differs
        input_files = [f for f in INPUT_DIR.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        
    print(f"[*] Found {len(input_files)} input images in: {INPUT_DIR}")
    
    for input_file in input_files:
        try:
            # Extract sample_id from filename
            filename = input_file.stem
            if filename.endswith("_input"):
                sample_id = filename[:-6]
            else:
                sample_id = filename
                
            output_path = BASELINE_DIR / f"{sample_id}_baseline_bicubic_x2.png"
            
            with Image.open(input_file) as img:
                w, h = img.size
                # Bicubic x2 resize
                baseline_img = img.resize((w * 2, h * 2), Image.Resampling.BICUBIC)
                baseline_img.save(output_path, "PNG")
                
            print(f"[+] Generated baseline: {output_path.name}")
        except Exception as e:
            print(f"[-] Failed to process {input_file.name}: {e}")


if __name__ == "__main__":
    generate_baselines()

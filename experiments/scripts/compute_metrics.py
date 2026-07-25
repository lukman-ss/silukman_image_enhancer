"""compute_metrics.py - Computes exact PSNR and SSIM metrics for all benchmark samples.

Reads benchmark summary files, calculates baseline and AI metrics against original
references, detects pixel-identical outputs, converts absolute paths to relative,
and writes updated reports.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
INPUT_DIR = PROJECT_ROOT / "samples" / "input"
REF_DIR = PROJECT_ROOT / "samples" / "reference_original"
OUTPUT_AI_DIR = PROJECT_ROOT / "samples" / "output_ai"
OUTPUT_BASELINE_DIR = PROJECT_ROOT / "samples" / "output_baseline"
REPORT_DIR = PROJECT_ROOT / "experiments" / "reports"

BENCHMARK_CSV = PROJECT_ROOT / "experiments" / "benchmark_summary.csv"
IMAGE_BENCHMARK_CSV = PROJECT_ROOT / "experiments" / "image_benchmark_summary.csv"


def to_relative_path_str(path: Path | str | None) -> str:
    if not path:
        return "NOT_AVAILABLE"
    p = Path(path)
    if not p.is_absolute():
        return str(p).replace("\\", "/")
    try:
        rel = p.relative_to(PROJECT_ROOT)
        return rel.as_posix()
    except ValueError:
        p_str = str(path)
        root_str = str(PROJECT_ROOT)
        if root_str in p_str:
            return p_str.replace(root_str, "").replace("\\", "/").strip("/")
        return p_str.replace("\\", "/")


def calculate_psnr(img1_path: Path, img2_path: Path) -> float:
    try:
        with Image.open(img1_path) as img1, Image.open(img2_path) as img2:
            if img1.size != img2.size:
                img2 = img2.resize(img1.size, Image.Resampling.BICUBIC)
            arr1 = np.array(img1.convert("RGB")).astype(np.float64)
            arr2 = np.array(img2.convert("RGB")).astype(np.float64)
            mse = np.mean((arr1 - arr2) ** 2)
            if mse == 0:
                return 99.0
            psnr = 20 * np.log10(255.0) - 10 * np.log10(mse)
            return round(float(psnr), 4)
    except Exception as e:
        print(f"[-] PSNR calculation failed between {img1_path.name} and {img2_path.name}: {e}")
        return 0.0


def calculate_ssim(img1_path: Path, img2_path: Path) -> str | float:
    try:
        from skimage.metrics import structural_similarity as ssim
        with Image.open(img1_path) as img1, Image.open(img2_path) as img2:
            if img1.size != img2.size:
                img2 = img2.resize(img1.size, Image.Resampling.BICUBIC)
            arr1 = np.array(img1.convert("L"))
            arr2 = np.array(img2.convert("L"))
            score, _ = ssim(arr1, arr2, full=True)
            return round(float(score), 4)
    except ImportError:
        return "NOT_AVAILABLE"
    except Exception as e:
        print(f"[-] SSIM calculation failed between {img1_path.name} and {img2_path.name}: {e}")
        return "NOT_AVAILABLE"


def process_metrics():
    print("[*] Re-computing exact metrics for all samples...")
    
    # Read the current benchmark file
    if not BENCHMARK_CSV.exists():
        print(f"[-] Error: benchmark_summary.csv not found at {BENCHMARK_CSV}")
        return

    updated_rows = []
    with open(BENCHMARK_CSV, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = list(reader)

    # Ensure new columns exist in headers if they aren't there
    new_cols = ["psnr_baseline", "psnr_ai", "ssim_baseline", "ssim_ai"]
    for col in new_cols:
        if col not in fieldnames:
            # Insert before fallback_status or at the end
            if "fallback_status" in fieldnames:
                idx = fieldnames.index("fallback_status")
                fieldnames.insert(idx, col)
            else:
                fieldnames.append(col)

    for idx, row in enumerate(rows, 2):
        sample_id = row["id"]
        print(f"[*] Processing {sample_id}...")
        
        # Clean paths to relative
        row["input_file"] = to_relative_path_str(row["input_file"])
        row["reference_file"] = to_relative_path_str(row["reference_file"])
        row["ai_output"] = to_relative_path_str(row["ai_output"])
        row["baseline_output"] = to_relative_path_str(row["baseline_output"])
        row["comparison_grid"] = to_relative_path_str(row["comparison_grid"])
        row["crop_comparison"] = to_relative_path_str(row["crop_comparison"])

        # File paths on disk
        ref_file = PROJECT_ROOT / row["reference_file"]
        ai_file = PROJECT_ROOT / row["ai_output"] if row["ai_output"] != "NOT_GENERATED" else None
        base_file = PROJECT_ROOT / row["baseline_output"]

        # 1. Detect if AI output is pixel-identical to baseline output
        is_identical = False
        if ai_file and ai_file.exists() and base_file.exists():
            try:
                with Image.open(ai_file) as img_ai, Image.open(base_file) as img_base:
                    if img_ai.size == img_base.size and img_ai.mode == img_base.mode:
                        is_identical = np.array_equal(np.array(img_ai), np.array(img_base))
            except Exception as e:
                print(f"[-] Comparison error on {sample_id}: {e}")
                is_identical = False

        if is_identical:
            row["fallback_status"] = "FALLBACK_USED_OR_BASELINE_COPY"
            row["verdict"] = "BASELINE_BETTER_OR_EQUAL"
            row["notes"] = "AI output is pixel-identical to baseline; treat as fallback/baseline-equivalent."
        
        # For silukman_test_005_text_document, force AI_FAILED status if AI is not generated
        if "silukman_test_005_text_document" in sample_id:
            if not ai_file or not ai_file.exists() or row["ai_output"] == "NOT_GENERATED":
                row["verdict"] = "AI_FAILED"
                row["fallback_status"] = "AI_FAILED"
                row["notes"] = "Pipeline execution skipped/failed. Error: Text Sharp is only for text, documents, screenshots, or logos. Detected image type: general_photo."

        # Calculate metrics
        psnr_base = 0.0
        psnr_ai = 0.0
        ssim_base = "NOT_AVAILABLE"
        ssim_ai = "NOT_AVAILABLE"

        if ref_file.exists():
            if base_file.exists():
                psnr_base = calculate_psnr(base_file, ref_file)
                ssim_base = calculate_ssim(base_file, ref_file)
            if ai_file and ai_file.exists() and row["verdict"] != "AI_FAILED":
                psnr_ai = calculate_psnr(ai_file, ref_file)
                ssim_ai = calculate_ssim(ai_file, ref_file)

        row["psnr_baseline"] = psnr_base
        row["psnr_ai"] = psnr_ai
        row["ssim_baseline"] = ssim_base
        row["ssim_ai"] = ssim_ai

        updated_rows.append(row)

        # Update individual JSON report in experiments/reports/ if exists
        report_file = REPORT_DIR / f"{sample_id}_report.json"
        if report_file.exists():
            try:
                with open(report_file, encoding="utf-8") as rf:
                    report_data = json.load(rf)
                
                # Convert all paths to relative in JSON
                for k in ["input_path", "reference_path", "baseline_path", "ai_output_path", "comparison_grid_path", "crop_comparison_path"]:
                    report_data[k] = to_relative_path_str(report_data.get(k))

                report_data["fallback_status"] = row["fallback_status"]
                report_data["verdict"] = row["verdict"]
                report_data["notes"] = row["notes"]
                report_data["psnr_baseline"] = psnr_base
                report_data["psnr_ai"] = psnr_ai
                report_data["ssim_baseline"] = ssim_base
                report_data["ssim_ai"] = ssim_ai

                # Update metrics sub-dict
                if "metrics" in report_data:
                    # Clear any absolute paths in metric notes if present
                    pass

                with open(report_file, "w", encoding="utf-8") as wf:
                    json.dump(report_data, wf, indent=2)
            except Exception as e:
                print(f"[-] Failed to update report JSON for {sample_id}: {e}")

        # Update AI report in samples/output_ai/ if exists
        ai_report_file = OUTPUT_AI_DIR / f"{sample_id}_ai_enhanced.png.report.json"
        if ai_report_file.exists():
            try:
                with open(ai_report_file, encoding="utf-8") as rf:
                    ai_report_data = json.load(rf)

                # Recursively clean paths
                def clean_obj(obj):
                    root_str = str(PROJECT_ROOT)
                    root_str_b = root_str.replace("/", "\\")
                    root_str_s = root_str.replace("\\", "/")
                    if isinstance(obj, str):
                        if root_str_b in obj:
                            return obj.replace(root_str_b, "").replace("\\", "/").strip("/")
                        if root_str_s in obj:
                            return obj.replace(root_str_s, "").replace("\\", "/").strip("/")
                        for p in ["D:\\BELAJAR\\image_enhancer\\silukman_image_enhancer\\", "d:\\BELAJAR\\image_enhancer\\silukman_image_enhancer\\",
                                  "D:/BELAJAR/image_enhancer/silukman_image_enhancer/", "d:/BELAJAR/image_enhancer/silukman_image_enhancer/"]:
                            if p in obj:
                                return obj.replace(p, "").replace("\\", "/").strip("/")
                        return obj.replace("\\", "/")
                    elif isinstance(obj, dict):
                        return {k: clean_obj(v) for k, v in obj.items()}
                    elif isinstance(obj, list):
                        return [clean_obj(x) for x in obj]
                    return obj

                cleaned_ai_report = clean_obj(ai_report_data)
                
                # Update status & final_verdict if pixel-identical
                if is_identical:
                    cleaned_ai_report["fallback_used"] = True
                    cleaned_ai_report["fallback_status"] = "FALLBACK_USED_OR_BASELINE_COPY"
                    cleaned_ai_report["status"] = "safe_resize_output"
                    if "final_verdict" in cleaned_ai_report:
                        cleaned_ai_report["final_verdict"]["verdict"] = "BASELINE_BETTER_OR_EQUAL"
                        cleaned_ai_report["final_verdict"]["status"] = "safe_resize_output"
                        cleaned_ai_report["final_verdict"]["label"] = "Safe resize output used (baseline identical)"
                        cleaned_ai_report["final_verdict"]["reason"] = "AI output is pixel-identical to baseline; treat as fallback/baseline-equivalent."
                    if "quality_score" in cleaned_ai_report:
                        cleaned_ai_report["quality_score"]["verdict"] = "BASELINE_BETTER_OR_EQUAL"
                        cleaned_ai_report["quality_score"]["notes"] = [
                            "AI output is pixel-identical to baseline; treat as fallback/baseline-equivalent."
                        ]

                with open(ai_report_file, "w", encoding="utf-8") as wf:
                    json.dump(cleaned_ai_report, wf, indent=2)
            except Exception as e:
                print(f"[-] Failed to update AI report JSON for {sample_id}: {e}")

    # Ensure all row dicts only contain keys that are in fieldnames
    cleaned_rows_for_csv = []
    for r in updated_rows:
        cleaned_row = {k: v for k, v in r.items() if k in fieldnames}
        cleaned_rows_for_csv.append(cleaned_row)

    # Write out updated CSVs
    with open(BENCHMARK_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(cleaned_rows_for_csv)

    with open(IMAGE_BENCHMARK_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(cleaned_rows_for_csv)

    print("[+] PSNR/SSIM calculation and path correction completed successfully.")


if __name__ == "__main__":
    process_metrics()

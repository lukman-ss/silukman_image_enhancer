"""validate_artifact.py - Artifact Validation Script.

Validates the integrity, path formats, metric correctness, and clean state of the
Silukman Image Enhancer experiment artifact.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

# Path definitions
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
INPUT_DIR = PROJECT_ROOT / "samples" / "input"
REF_DIR = PROJECT_ROOT / "samples" / "reference_original"
OUTPUT_AI_DIR = PROJECT_ROOT / "samples" / "output_ai"
OUTPUT_BASELINE_DIR = PROJECT_ROOT / "samples" / "output_baseline"
REPORT_DIR = PROJECT_ROOT / "experiments" / "reports"
BENCHMARK_CSV = PROJECT_ROOT / "experiments" / "benchmark_summary.csv"
IMAGE_BENCHMARK_CSV = PROJECT_ROOT / "experiments" / "image_benchmark_summary.csv"
DATASET_MANIFEST_CSV = PROJECT_ROOT / "experiments" / "dataset_manifest.csv"


def validate_paths_and_files() -> bool:
    print("[*] Starting validation checks...")
    success = True

    # 1. Check dirty folders and zip files
    dirty_dirs = [PROJECT_ROOT / "samples1", PROJECT_ROOT / "samples1/result"]
    for d in dirty_dirs:
        if d.exists():
            print(f"[!] Dirty folder found: {d.relative_to(PROJECT_ROOT)}")
            try:
                # Try to clean up automatically if possible
                import shutil
                shutil.rmtree(d)
                print(f"[+] Automatically cleaned up dirty folder: {d.relative_to(PROJECT_ROOT)}")
            except Exception as e:
                print(f"[-] Could not delete dirty folder {d}: {e}")
                success = False

    for zip_file in PROJECT_ROOT.glob("*.zip"):
        if zip_file.name != "silukman_image_enhancer_clean.zip":  # keep only if it is the clean final
            print(f"[!] Dirty zip file found: {zip_file.name}")
            try:
                zip_file.unlink()
                print(f"[+] Automatically removed dirty zip: {zip_file.name}")
            except Exception as e:
                print(f"[-] Could not remove zip file {zip_file.name}: {e}")
                success = False

    # 2. Check dataset manifest licenses
    if DATASET_MANIFEST_CSV.exists():
        with open(DATASET_MANIFEST_CSV, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for idx, row in enumerate(reader, 2):
                license_info = row.get("license_info", "")
                if "Creative Commons Zero" in license_info or "CC0" in license_info:
                    print(f"[-] Error: CC0 license claimed on line {idx} in dataset_manifest.csv without proof.")
                    success = False
    else:
        print("[-] Error: dataset_manifest.csv does not exist.")
        success = False

    # 3. Validate CSV paths and metrics in benchmark summary
    for csv_path in [BENCHMARK_CSV, IMAGE_BENCHMARK_CSV]:
        if not csv_path.exists():
            print(f"[-] Error: {csv_path.name} does not exist.")
            success = False
            continue

        print(f"[*] Validating {csv_path.name}...")
        with open(csv_path, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for idx, row in enumerate(reader, 2):
                # Check path absolute vs relative
                for col in ["input_file", "reference_file", "ai_output", "baseline_output", "comparison_grid", "crop_comparison"]:
                    val = row.get(col, "")
                    if not val or val == "NOT_AVAILABLE" or val == "NOT_GENERATED":
                        continue
                    if ":" in val or val.startswith("\\\\") or val.startswith("/"):
                        print(f"[-] Error: Absolute path '{val}' found in column '{col}' on row {idx} in {csv_path.name}.")
                        success = False
                    
                    # Check if reference file physically exists
                    file_path = PROJECT_ROOT / val
                    if not file_path.exists():
                        print(f"[-] Error: Referenced file '{val}' (column '{col}', row {idx}) does not exist on disk.")
                        success = False

                # Check fallback_status for identical files
                ai_out = row.get("ai_output", "")
                base_out = row.get("baseline_output", "")
                fallback_status = row.get("fallback_status", "")
                verdict = row.get("verdict", "")

                if ai_out and base_out and ai_out != "NOT_GENERATED" and base_out != "NOT_GENERATED":
                    ai_file = PROJECT_ROOT / ai_out
                    base_file = PROJECT_ROOT / base_out
                    if ai_file.exists() and base_file.exists():
                        # Read and check if pixel-identical
                        try:
                            from PIL import Image
                            import numpy as np
                            with Image.open(ai_file) as img1, Image.open(base_file) as img2:
                                if img1.size == img2.size and img1.mode == img2.mode:
                                    if np.array_equal(np.array(img1), np.array(img2)):
                                        if fallback_status != "FALLBACK_USED_OR_BASELINE_COPY" or verdict != "BASELINE_BETTER_OR_EQUAL":
                                            print(f"[-] Error: Row {idx} ({row.get('id')}) has pixel-identical AI vs baseline, but fallback_status={fallback_status} and verdict={verdict}.")
                                            success = False
                        except Exception as e:
                            print(f"[-] Failed comparison test on row {idx}: {e}")
                            success = False

                # Ensure every successful AI row has AI output
                if verdict in {"AI_BETTER_THAN_BASELINE", "BASELINE_BETTER_OR_EQUAL"} and fallback_status != "FALLBACK_USED_OR_BASELINE_COPY":
                    if not ai_out or ai_out == "NOT_GENERATED" or not (PROJECT_ROOT / ai_out).exists():
                        print(f"[-] Error: Successful verdict on row {idx} but AI output file is missing or not generated.")
                        success = False

                # Ensure every input has baseline output
                input_file_path = row.get("input_file", "")
                if input_file_path:
                    if not base_out or base_out == "NOT_GENERATED" or not (PROJECT_ROOT / base_out).exists():
                        print(f"[-] Error: Baseline output missing for input row {idx}.")
                        success = False

                # Ensure PSNR/SSIM columns exist and are populated
                for col in ["psnr_baseline", "psnr_ai", "ssim_baseline", "ssim_ai"]:
                    if col not in row:
                        print(f"[-] Error: Column '{col}' is missing from {csv_path.name}.")
                        success = False
                    elif not row.get(col):
                        print(f"[-] Error: Column '{col}' is empty on row {idx} in {csv_path.name}.")
                        success = False

    # 4. Check JSON reports in experiments/reports/
    if REPORT_DIR.exists():
        for report_file in REPORT_DIR.glob("*.json"):
            if report_file.name == "sample_report.json":
                continue
            with open(report_file, encoding="utf-8") as f:
                try:
                    data = json.load(f)
                    for key in ["input_path", "reference_path", "baseline_path", "ai_output_path"]:
                        val = data.get(key, "")
                        if val and val != "NOT_AVAILABLE" and val != "NOT_GENERATED":
                            if ":" in val or val.startswith("\\\\"):
                                print(f"[-] Error: Absolute path '{val}' in report {report_file.name} (key '{key}').")
                                success = False
                except Exception as e:
                    print(f"[-] Error parsing JSON report {report_file.name}: {e}")
                    success = False

    # 5. Check AI report.json in samples/output_ai/
    if OUTPUT_AI_DIR.exists():
        for report_file in OUTPUT_AI_DIR.glob("*.report.json"):
            with open(report_file, encoding="utf-8") as f:
                try:
                    data = json.load(f)
                    for key in ["source", "output"]:
                        val = data.get(key, "")
                        if val and val != "NOT_AVAILABLE" and val != "NOT_GENERATED":
                            if ":" in val or val.startswith("\\\\"):
                                print(f"[-] Error: Absolute path '{val}' in AI report {report_file.name} (key '{key}').")
                                success = False
                except Exception as e:
                    print(f"[-] Error parsing AI report {report_file.name}: {e}")
                    success = False

    if success:
        print("[+] Artifact validation completed successfully. All checks PASSED.")
    else:
        print("[-] Artifact validation FAILED. Please resolve errors listed above.")

    return success


if __name__ == "__main__":
    sys.exit(0 if validate_paths_and_files() else 1)

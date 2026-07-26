#!/usr/bin/env python
import argparse
import json
import logging
import hashlib
from pathlib import Path
from typing import Dict, List

try:
    import pandas as pd
    import numpy as np
except ImportError:
    print("Please install pandas and numpy to run this script: pip install pandas numpy")
    exit(1)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Quality Gate as a Classifier")
    parser.add_argument("--experiment-id", required=True, type=str, help="Experiment ID to evaluate")
    parser.add_argument("--reports-dir", type=str, help="Custom reports dir (default: research/outputs/<exp_id>/reports)")
    parser.add_argument("--results-dir", type=str, help="Custom results dir (default: research/results)")
    parser.add_argument("--gt-policy", type=str, default="majority", choices=["psnr", "ssim", "lpips", "majority", "category", "pareto"], help="Ground truth policy")
    return parser.parse_args()

def get_split(image_id: str) -> str:
    # 80/20 split based on MD5 hash of image_id
    hash_val = int(hashlib.md5(image_id.encode("utf-8")).hexdigest()[:8], 16)
    return "calibration" if (hash_val % 100) < 80 else "evaluation"

def get_metric(metrics: Dict, stage: str, name: str) -> float:
    try:
        val = metrics.get(stage, {}).get("independent_research_metrics", {}).get(name, {}).get("value")
        return float(val) if val is not None else float("nan")
    except Exception:
        return float("nan")

def compute_ground_truth(row: pd.Series, policy: str) -> bool:
    ai_psnr = row["ai_psnr"]
    ai_ssim = row["ai_ssim"]
    ai_lpips = row["ai_lpips"]
    bic_psnr = row["bic_psnr"]
    bic_ssim = row["bic_ssim"]
    bic_lpips = row["bic_lpips"]
    
    psnr_win = (ai_psnr > bic_psnr) if pd.notna(ai_psnr) and pd.notna(bic_psnr) else False
    ssim_win = (ai_ssim > bic_ssim) if pd.notna(ai_ssim) and pd.notna(bic_ssim) else False
    lpips_win = (ai_lpips < bic_lpips) if pd.notna(ai_lpips) and pd.notna(bic_lpips) else False

    if policy == "psnr":
        return psnr_win
    elif policy == "ssim":
        return ssim_win
    elif policy == "lpips":
        return lpips_win
    elif policy == "majority":
        wins = sum([psnr_win, ssim_win, lpips_win])
        return wins >= 2
    elif policy == "category":
        cat = str(row["category"]).lower()
        if cat in ["text", "document", "screenshot", "logo"]:
            return ssim_win
        elif cat in ["portrait", "selfie", "group_photo"]:
            return psnr_win
        else:
            return sum([psnr_win, ssim_win, lpips_win]) >= 2
    elif policy == "pareto":
        # At least one strictly better, none materially worse
        # Material regression: PSNR < -0.5, SSIM < -0.01, LPIPS > +0.02
        if pd.isna(ai_psnr) or pd.isna(bic_psnr): return False
        
        psnr_reg = (bic_psnr - ai_psnr) > 0.5
        ssim_reg = (bic_ssim - ai_ssim) > 0.01 if pd.notna(ai_ssim) else False
        lpips_reg = (ai_lpips - bic_lpips) > 0.02 if pd.notna(ai_lpips) else False
        
        if psnr_reg or ssim_reg or lpips_reg:
            return False
        return psnr_win or ssim_win or lpips_win
    
    return False

def main():
    args = parse_args()
    exp_id = args.experiment_id
    reports_dir = Path(args.reports_dir) if args.reports_dir else PROJECT_ROOT / "research" / "outputs" / exp_id / "reports"
    results_dir = Path(args.results_dir) if args.results_dir else PROJECT_ROOT / "research" / "results"
    
    if not reports_dir.exists():
        logger.error(f"Reports directory not found: {reports_dir}")
        return
        
    results_dir.mkdir(parents=True, exist_ok=True)
    
    records = []
    for f in reports_dir.rglob("*_report.json"):
        try:
            with open(f, "r") as file:
                data = json.load(file)
                
            img_id = data["input"]["image_id"]
            
            # The internal gate verdict usually from research_quality_result or production_gate_verdict
            # Actually production_gate_verdict is what we evaluate here (whether it passed the gate)
            gate_verdict = data["decisions"].get("production_gate_verdict", "FAIL")
            is_gate_accept = str(gate_verdict).upper() == "ACCEPT"
            
            rec = {
                "run_id": data["identity"]["run_id"],
                "image_id": img_id,
                "split": get_split(img_id),
                "category": data["input"].get("declared_category", "unknown"),
                "degradation": data["input"].get("degradation_type", "unknown"),
                "scale": data["input"]["requested_scale"],
                "model": data["execution"]["actual_model"],
                "backend": data["execution"]["requested_backend"],
                "has_faces": data.get("analysis", {}).get("has_faces", False),
                "gate_verdict": gate_verdict,
                "gate_accept": is_gate_accept,
                "fallback_used": data["decisions"].get("fallback_used", False),
                
                "ai_psnr": get_metric(data["metrics"], "postprocessed_output", "psnr") or get_metric(data["metrics"], "raw_model_output", "psnr"),
                "ai_ssim": get_metric(data["metrics"], "postprocessed_output", "ssim") or get_metric(data["metrics"], "raw_model_output", "ssim"),
                "ai_lpips": get_metric(data["metrics"], "postprocessed_output", "lpips") or get_metric(data["metrics"], "raw_model_output", "lpips"),
                
                "bic_psnr": get_metric(data["metrics"], "baseline_bicubic", "psnr"),
                "bic_ssim": get_metric(data["metrics"], "baseline_bicubic", "ssim"),
                "bic_lpips": get_metric(data["metrics"], "baseline_bicubic", "lpips"),
            }
            records.append(rec)
        except Exception as e:
            logger.warning(f"Failed to read {f}: {e}")
            
    if not records:
        logger.error("No valid reports found.")
        return
        
    df = pd.DataFrame(records)
    
    # Fill fallback from 'raw_model_output' if 'postprocessed_output' doesn't exist
    for m in ["psnr", "ssim", "lpips"]:
        if df[f"ai_{m}"].isna().all():
            logger.warning(f"No AI {m} metric available.")
            
    # Calculate Ground Truth
    df["gt_accept"] = df.apply(lambda row: compute_ground_truth(row, args.gt_policy), axis=1)
    
    # Classify Quadrants
    df["classification"] = "TR"  # default
    df.loc[df["gate_accept"] & df["gt_accept"], "classification"] = "TA"
    df.loc[df["gate_accept"] & ~df["gt_accept"], "classification"] = "FA"
    df.loc[~df["gate_accept"] & df["gt_accept"], "classification"] = "FR"
    df.loc[~df["gate_accept"] & ~df["gt_accept"], "classification"] = "TR"
    
    df.to_csv(results_dir / "quality_gate_confusion.csv", index=False)
    
    def calc_metrics(sub_df):
        ta = (sub_df["classification"] == "TA").sum()
        fa = (sub_df["classification"] == "FA").sum()
        tr = (sub_df["classification"] == "TR").sum()
        fr = (sub_df["classification"] == "FR").sum()
        total = len(sub_df)
        
        precision = ta / (ta + fa) if (ta + fa) > 0 else 0
        recall = ta / (ta + fr) if (ta + fr) > 0 else 0
        specificity = tr / (tr + fa) if (tr + fa) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        far = fa / (fa + tr) if (fa + tr) > 0 else 0
        frr = fr / (fr + ta) if (fr + ta) > 0 else 0
        
        balanced_acc = (recall + specificity) / 2
        coverage = (ta + fa) / total if total > 0 else 0
        fallback_rate = sub_df["fallback_used"].mean()
        
        return {
            "samples": int(total),
            "TA": int(ta),
            "FA": int(fa),
            "TR": int(tr),
            "FR": int(fr),
            "precision": float(precision),
            "recall": float(recall),
            "specificity": float(specificity),
            "f1": float(f1),
            "far": float(far),
            "frr": float(frr),
            "balanced_accuracy": float(balanced_acc),
            "gate_coverage": float(coverage),
            "fallback_rate": float(fallback_rate)
        }

    summary = {
        "policy": args.gt_policy,
        "global": calc_metrics(df),
        "calibration_split": calc_metrics(df[df["split"] == "calibration"]),
        "evaluation_split": calc_metrics(df[df["split"] == "evaluation"]),
    }
    
    for dim in ["category", "model", "backend", "degradation", "scale", "has_faces"]:
        summary[f"by_{dim}"] = {}
        for val, group in df.groupby(dim):
            summary[f"by_{dim}"][str(val)] = calc_metrics(group)
            
    with open(results_dir / "quality_gate_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
        
    logger.info(f"Saved summary to {results_dir / 'quality_gate_summary.json'}")

    def write_cases(filename, subset, title):
        md_path = results_dir / filename
        with open(md_path, "w") as f:
            f.write(f"# {title}\n\n")
            f.write(f"Found {len(subset)} cases.\n\n")
            for _, row in subset.iterrows():
                f.write(f"### Image: {row['image_id']} (Run: {row['run_id']})\n")
                f.write(f"- **Category:** {row['category']} | **Scale:** {row['scale']}\n")
                f.write(f"- **Model:** {row['model']} | **Split:** {row['split']}\n")
                f.write(f"- **Gate Verdict:** {row['gate_verdict']}\n")
                f.write("- **Metrics:**\n")
                f.write(f"  - PSNR: AI={row['ai_psnr']:.2f}, Bicubic={row['bic_psnr']:.2f}\n")
                f.write(f"  - SSIM: AI={row['ai_ssim']:.4f}, Bicubic={row['bic_ssim']:.4f}\n")
                if pd.notna(row['ai_lpips']):
                    f.write(f"  - LPIPS: AI={row['ai_lpips']:.4f}, Bicubic={row['bic_lpips']:.4f}\n")
                f.write("\n")
        logger.info(f"Saved cases to {md_path}")

    # Top False Acceptances (Worst failures)
    fa_cases = df[df["classification"] == "FA"].sort_values(by="ai_psnr", ascending=True).head(50)
    write_cases("false_acceptance_cases.md", fa_cases, "False Acceptance Cases (Critical Quality Failures)")
    
    # Top False Rejections (Lost Opportunities)
    # Sort by AI PSNR descending to see where we rejected very good enhancements
    fr_cases = df[df["classification"] == "FR"].sort_values(by="ai_psnr", ascending=False).head(50)
    write_cases("false_rejection_cases.md", fr_cases, "False Rejection Cases (Lost AI Opportunities)")

if __name__ == "__main__":
    main()

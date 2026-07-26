#!/usr/bin/env python
import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Any
import collections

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
    parser = argparse.ArgumentParser(description="Evaluate Auto Best routing vs Oracle")
    parser.add_argument("--experiment-id", required=True, type=str, help="Experiment ID to evaluate")
    parser.add_argument("--reports-dir", type=str, help="Custom reports dir (default: research/outputs/<exp_id>/reports)")
    parser.add_argument("--results-dir", type=str, help="Custom results dir (default: research/results)")
    return parser.parse_args()

def safe_get_metric(report: Dict, metric_name: str, higher_is_better: bool = True) -> float:
    try:
        metrics = report.get("metrics", {}).get("final_user_output", {}).get("independent_research_metrics", {})
        val = metrics.get(metric_name, {}).get("value")
        if val is None:
            return float("-inf") if higher_is_better else float("inf")
        return float(val)
    except Exception:
        return float("-inf") if higher_is_better else float("inf")

def calc_weighted_score(report: Dict) -> float:
    psnr = safe_get_metric(report, "psnr", True)
    ssim = safe_get_metric(report, "ssim", True)
    
    if psnr == float("-inf") or ssim == float("-inf"):
        return float("-inf")
    
    # Simple weighted policy: normalize psnr (assume ~30dB is good) and ssim (0..1)
    # 0.5 * (PSNR / 40.0) + 0.5 * SSIM
    return 0.5 * (psnr / 40.0) + 0.5 * ssim

def main():
    args = parse_args()
    
    exp_id = args.experiment_id
    reports_dir = Path(args.reports_dir) if args.reports_dir else PROJECT_ROOT / "research" / "outputs" / exp_id / "reports"
    results_dir = Path(args.results_dir) if args.results_dir else PROJECT_ROOT / "research" / "results"
    
    if not reports_dir.exists():
        logger.error(f"Reports directory not found: {reports_dir}")
        return
        
    results_dir.mkdir(parents=True, exist_ok=True)
    
    reports = []
    for f in reports_dir.rglob("*_report.json"):
        try:
            with open(f, "r") as file:
                reports.append(json.load(file))
        except Exception as e:
            logger.warning(f"Failed to read {f}: {e}")
            
    if not reports:
        logger.error("No reports found.")
        return
        
    # Extract flatten records
    records = []
    for r in reports:
        image_id = r["input"]["image_id"]
        scale = r["input"]["requested_scale"]
        preset = r["routing"]["requested_preset"]
        category = r["input"].get("declared_category", "unknown")
        degradation = r["input"].get("degradation_type", "unknown")
        is_auto = preset.startswith("Auto Best")
        actual_model = r["execution"]["actual_model"]
        routing_reason = r["routing"]["routing_reason"]
        
        fallback = r["decisions"].get("fallback_used", False)
        failed = "error" in r["metrics"].get("final_user_output", {}) and r["metrics"]["final_user_output"]["error"] is not None
        
        rec = {
            "image_id": image_id,
            "scale": scale,
            "preset": preset,
            "category": category,
            "degradation": degradation,
            "is_auto": is_auto,
            "actual_model": actual_model,
            "routing_reason": routing_reason,
            "fallback": fallback,
            "failed": failed,
            "psnr": safe_get_metric(r, "psnr"),
            "ssim": safe_get_metric(r, "ssim"),
            "lpips": safe_get_metric(r, "lpips", higher_is_better=False),
            "weighted": calc_weighted_score(r)
        }
        records.append(rec)
        
    df = pd.DataFrame(records)
    
    # Group by image_id and scale
    grouped = df.groupby(["image_id", "scale", "category", "degradation"])
    
    results = []
    
    for (img_id, scale, cat, deg), group in grouped:
        auto_runs = group[group["is_auto"]]
        fixed_runs = group[~group["is_auto"]]
        
        if auto_runs.empty or fixed_runs.empty:
            continue
            
        # For simplicity, evaluate the main "Auto Best" (not No Gate, unless it's the only one)
        main_auto = auto_runs[auto_runs["preset"] == "Auto Best"]
        if main_auto.empty:
            main_auto = auto_runs.iloc[0:1]
            
        auto_rec = main_auto.iloc[0]
        
        row_res = {
            "image_id": img_id,
            "scale": scale,
            "category": cat,
            "degradation": deg,
            "auto_preset": auto_rec["preset"],
            "auto_model": auto_rec["actual_model"],
            "auto_failed": auto_rec["failed"],
            "auto_fallback": auto_rec["fallback"],
        }
        
        for metric, higher_better in [("psnr", True), ("ssim", True), ("lpips", False), ("weighted", True)]:
            valid_fixed = fixed_runs[fixed_runs[metric] != (float("-inf") if higher_better else float("inf"))]
            if valid_fixed.empty:
                row_res[f"oracle_{metric}_model"] = "None"
                row_res[f"oracle_{metric}_val"] = float("nan")
                row_res[f"auto_{metric}_val"] = float("nan")
                row_res[f"regret_{metric}"] = float("nan")
                row_res[f"norm_regret_{metric}"] = float("nan")
                row_res[f"top1_hit_{metric}"] = False
                row_res[f"top2_hit_{metric}"] = False
                continue
                
            sorted_fixed = valid_fixed.sort_values(by=metric, ascending=not higher_better)
            oracle = sorted_fixed.iloc[0]
            
            auto_val = auto_rec[metric]
            oracle_val = oracle[metric]
            
            if auto_val == float("-inf") or auto_val == float("inf"):
                regret = float("nan")
                norm_regret = float("nan")
            else:
                regret = abs(oracle_val - auto_val)
                norm_regret = regret / abs(oracle_val) if oracle_val != 0 else float("nan")
                
            row_res[f"oracle_{metric}_model"] = oracle["actual_model"]
            row_res[f"oracle_{metric}_val"] = oracle_val
            row_res[f"auto_{metric}_val"] = auto_val
            row_res[f"regret_{metric}"] = regret
            row_res[f"norm_regret_{metric}"] = norm_regret
            
            top1 = oracle["actual_model"] == auto_rec["actual_model"]
            
            top2_models = sorted_fixed["actual_model"].head(2).tolist()
            top2 = auto_rec["actual_model"] in top2_models
            
            row_res[f"top1_hit_{metric}"] = top1
            row_res[f"top2_hit_{metric}"] = top2
            
        results.append(row_res)
        
    if not results:
        logger.error("No comparable runs found (need at least 1 Auto and 1 Fixed per image).")
        return
        
    res_df = pd.DataFrame(results)
    per_img_csv = results_dir / "routing_per_image.csv"
    res_df.to_csv(per_img_csv, index=False)
    logger.info(f"Saved {per_img_csv}")
    
    # Generate Summary
    summary = {
        "Total Images Evaluated": len(res_df),
        "Auto Best Failure Rate": res_df["auto_failed"].mean(),
        "Auto Best Fallback Rate": res_df["auto_fallback"].mean(),
    }
    
    for m in ["psnr", "ssim", "lpips", "weighted"]:
        if f"top1_hit_{m}" in res_df:
            summary[f"{m.upper()} Top-1 Hit Rate"] = res_df[f"top1_hit_{m}"].mean()
            summary[f"{m.upper()} Top-2 Hit Rate"] = res_df[f"top2_hit_{m}"].mean()
            summary[f"{m.upper()} Avg Regret"] = res_df[f"regret_{m}"].mean()
            summary[f"{m.upper()} Avg Norm Regret"] = res_df[f"norm_regret_{m}"].mean()

    sum_df = pd.DataFrame([summary]).T
    sum_df.columns = ["Value"]
    
    sum_csv = results_dir / "routing_summary.csv"
    sum_df.to_csv(sum_csv)
    logger.info(f"Saved {sum_csv}")
    
    # Breakdown by Category
    cat_sum = res_df.groupby("category")[[c for c in res_df.columns if "top1" in c or "regret" in c]].mean()
    cat_sum.to_csv(results_dir / "routing_by_category.csv")
    
    # Breakdown by Degradation
    deg_sum = res_df.groupby("degradation")[[c for c in res_df.columns if "top1" in c or "regret" in c]].mean()
    deg_sum.to_csv(results_dir / "routing_by_degradation.csv")
    
    # Breakdown by Scale
    scale_sum = res_df.groupby("scale")[[c for c in res_df.columns if "top1" in c or "regret" in c]].mean()
    scale_sum.to_csv(results_dir / "routing_by_scale.csv")
    
    # Generate Failures Markdown
    fail_md = results_dir / "routing_failures.md"
    with open(fail_md, "w") as f:
        f.write("# Auto Best Routing Failures\n\n")
        f.write("Top 10 highest PSNR regret cases:\n\n")
        worst_psnr = res_df.sort_values(by="regret_psnr", ascending=False).head(10)
        
        for _, row in worst_psnr.iterrows():
            if pd.isna(row['regret_psnr']): continue
            f.write(f"### {row['image_id']} (Scale {row['scale']})\n")
            f.write(f"- **Category:** {row['category']} | **Degradation:** {row['degradation']}\n")
            f.write(f"- **Oracle:** {row['oracle_psnr_model']} ({row['oracle_psnr_val']:.2f} dB)\n")
            f.write(f"- **Auto Best Selected:** {row['auto_model']} ({row['auto_psnr_val']:.2f} dB)\n")
            f.write(f"- **Regret:** {row['regret_psnr']:.2f} dB\n\n")

    logger.info(f"Saved {fail_md}")

if __name__ == "__main__":
    main()

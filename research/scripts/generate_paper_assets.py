"""
Generate Tables and Figures from Research JSON Reports for Paper.
"""

import argparse
import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def parse_reports(reports_dir: Path) -> pd.DataFrame:
    data = []
    for p in reports_dir.glob("*.report.json"):
        with open(p, "r", encoding="utf-8") as f:
            try:
                meta = json.load(f)
            except json.JSONDecodeError:
                logger.error(f"Failed to parse {p}")
                continue
                
        # Extract base fields
        fallback = meta.get("fallback_used", False)
        method_raw = meta.get("resolved_preset", meta.get("preset", "unknown"))
        method = f"{method_raw} (Fallback)" if fallback else method_raw
        
        q_score = meta.get("quality_score", {})
        verdict = meta.get("final_verdict", {}).get("verdict", meta.get("verdict", "unknown"))
        
        # Flatten stats
        row = {
            "image_id": p.stem.replace("_report", "").replace(".png", ""),
            "method": method,
            "category": meta.get("detected_image_type", "unknown"),
            "scale": meta.get("scale_factor", 1),
            "fallback_used": fallback,
            "status": meta.get("status", "unknown"),
            "verdict": verdict,
            "psnr": meta.get("psnr_ai", np.nan),
            "ssim": meta.get("ssim_ai", np.nan),
            "lpips": meta.get("lpips_ai", np.nan),
            "detail_score": q_score.get("detail_score", np.nan),
            "runtime": meta.get("performance", {}).get("total_runtime", np.nan),
            "ram": meta.get("performance", {}).get("peak_ram", np.nan),
            "vram": meta.get("performance", {}).get("peak_vram", np.nan),
            "backend": meta.get("backend", "unknown"),
            "routing_reason": meta.get("model_routing_reason", "unknown"),
            "portrait_safe": meta.get("portrait_safe_mode", False),
            "degradation": "mixed" # Extract from filename or dataset config if possible
        }
        data.append(row)
        
    return pd.DataFrame(data)

def save_table(df: pd.DataFrame, out_path: Path):
    if df.empty:
        df.to_csv(out_path.with_suffix('.csv'), index=False)
        return
    df.to_csv(out_path.with_suffix('.csv'), index=False)
    # Also save markdown version
    with open(out_path.with_suffix('.md'), 'w') as f:
        f.write(df.to_markdown(index=False))

def generate_tables(df: pd.DataFrame, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Dataset Composition
    if 'category' in df.columns:
        ds_comp = df.groupby('category').size().reset_index(name='count')
        save_table(ds_comp, out_dir / "dataset_composition")
        
    # 2. Method Comparison
    if 'method' in df.columns:
        # Don't drop failed runs, but numeric means will ignore NaN automatically
        metrics = ['psnr', 'ssim', 'lpips', 'detail_score', 'runtime']
        avail_metrics = [m for m in metrics if m in df.columns and not df[m].isna().all()]
        
        agg_funcs = {m: ['mean', 'std'] for m in avail_metrics}
        agg_funcs['image_id'] = 'count'
        
        if avail_metrics:
            method_comp = df.groupby('method').agg(agg_funcs)
            method_comp.columns = ['_'.join(col).strip() for col in method_comp.columns.values]
            method_comp = method_comp.rename(columns={'image_id_count': 'sample_count'}).reset_index()
            save_table(method_comp, out_dir / "method_comparison")
            
    # 3. Category Comparison
    if 'category' in df.columns and avail_metrics:
        cat_comp = df.groupby(['category', 'method'])[avail_metrics].mean().reset_index()
        save_table(cat_comp, out_dir / "category_comparison")
        
    # 4. Degradation Comparison
    if 'degradation' in df.columns and avail_metrics:
        deg_comp = df.groupby(['degradation', 'method'])[avail_metrics].mean().reset_index()
        save_table(deg_comp, out_dir / "degradation_comparison")
        
    # 5. x2/x4 Comparison
    if 'scale' in df.columns and avail_metrics:
        scale_comp = df.groupby(['scale', 'method'])[avail_metrics].mean().reset_index()
        save_table(scale_comp, out_dir / "scale_comparison")
        
    # 6. Routing Evaluation
    if 'routing_reason' in df.columns:
        route_comp = df.groupby('routing_reason').size().reset_index(name='count')
        save_table(route_comp, out_dir / "routing_evaluation")
        
    # 7. Quality Gate Classifier
    if 'verdict' in df.columns:
        gate_comp = df.groupby('verdict').size().reset_index(name='count')
        save_table(gate_comp, out_dir / "quality_gate_classifier")
        
    # 8. Portrait Ablation
    if 'portrait_safe' in df.columns:
        port_comp = df.groupby(['portrait_safe', 'method']).size().reset_index(name='count')
        save_table(port_comp, out_dir / "portrait_ablation")
        
    # 9. Backend Performance
    if 'backend' in df.columns:
        hw_metrics = [m for m in ['runtime', 'ram', 'vram'] if m in df.columns]
        if hw_metrics:
            back_comp = df.groupby('backend').agg({m: ['mean', 'median'] for m in hw_metrics}).reset_index()
            back_comp.columns = ['_'.join(col).strip() if col[1] else col[0] for col in back_comp.columns.values]
            save_table(back_comp, out_dir / "backend_performance")
            
    # 10. Failure Summary
    if 'status' in df.columns:
        fail_mask = df['status'].str.contains('failed', case=False, na=False)
        fail_comp = df[fail_mask].groupby(['method', 'status']).size().reset_index(name='count')
        save_table(fail_comp, out_dir / "failure_summary")

def generate_figures(df: pd.DataFrame, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    
    metrics = ['psnr', 'ssim', 'lpips', 'runtime', 'ram', 'vram']
    
    # Distributions
    for m in metrics:
        if m in df.columns and not df[m].isna().all():
            plt.figure(figsize=(10, 6))
            sns.boxplot(data=df, x='method', y=m)
            plt.xticks(rotation=45, ha='right')
            plt.title(f"{m.upper()} Distribution by Method")
            plt.tight_layout()
            plt.savefig(out_dir / f"{m}_distribution.png", dpi=300)
            plt.close()
            
    # Quality-Runtime Trade-off
    if 'psnr' in df.columns and 'runtime' in df.columns and not df['psnr'].isna().all() and not df['runtime'].isna().all():
        plt.figure(figsize=(8, 6))
        sns.scatterplot(data=df, x='runtime', y='psnr', hue='method', alpha=0.7)
        plt.title("Quality (PSNR) vs Runtime")
        plt.tight_layout()
        plt.savefig(out_dir / "quality_runtime_tradeoff.png", dpi=300)
        plt.close()
        
    # Fallback Rate
    if 'fallback_used' in df.columns:
        plt.figure(figsize=(10, 6))
        fallback_df = df.groupby('method')['fallback_used'].mean().reset_index()
        sns.barplot(data=fallback_df, x='method', y='fallback_used')
        plt.xticks(rotation=45, ha='right')
        plt.title("Fallback Rate by Method")
        plt.ylabel("Fallback Rate")
        plt.tight_layout()
        plt.savefig(out_dir / "fallback_rate.png", dpi=300)
        plt.close()
        
    # Quality Gate Confusion (Mocked mostly by verdict mapping)
    if 'verdict' in df.columns and 'category' in df.columns:
        plt.figure(figsize=(10, 8))
        xtab = pd.crosstab(df['category'], df['verdict'])
        sns.heatmap(xtab, annot=True, fmt='d', cmap='Blues')
        plt.title("Verdict by Category")
        plt.tight_layout()
        plt.savefig(out_dir / "quality_gate_confusion.png", dpi=300)
        plt.close()
        
    # Routing Hit Rate / Regret
    if 'routing_reason' in df.columns:
        plt.figure(figsize=(8, 8))
        df['routing_reason'].value_counts().plot.pie(autopct='%1.1f%%')
        plt.title("Routing Decision Distribution")
        plt.ylabel("")
        plt.tight_layout()
        plt.savefig(out_dir / "routing_distribution.png", dpi=300)
        plt.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports-dir", default="experiments/reports", help="Directory with .report.json")
    parser.add_argument("--out-dir", default="paper/generated", help="Output root directory")
    args = parser.parse_args()

    reports_dir = Path(args.reports_dir)
    out_dir = Path(args.out_dir)
    
    if not reports_dir.exists():
        logger.error(f"Reports directory {reports_dir} does not exist.")
        return
        
    df = parse_reports(reports_dir)
    if df.empty:
        logger.error("No valid data found in reports.")
        return
        
    # Save raw summary
    df.to_json(out_dir / "results_summary.json", orient='records', indent=2)
    
    # Generate assets
    generate_tables(df, out_dir / "tables")
    generate_figures(df, out_dir / "figures")
    
    logger.info(f"Assets generated successfully in {out_dir}")

if __name__ == "__main__":
    main()

"""
Statistical Analysis of Benchmark Results.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as stats

def compute_fdr_bh(pvals):
    """Benjamini-Hochberg FDR correction."""
    pvals = np.asarray(pvals)
    valid_idx = ~np.isnan(pvals)
    valid_p = pvals[valid_idx]
    
    if len(valid_p) == 0:
        return pvals

    sorted_idx = np.argsort(valid_p)
    sorted_p = valid_p[sorted_idx]
    m = len(sorted_p)
    
    qvals = np.zeros(m)
    qvals[-1] = sorted_p[-1]
    for i in range(m - 2, -1, -1):
        qvals[i] = min(qvals[i + 1], sorted_p[i] * m / (i + 1))
    
    qvals_orig_order = np.zeros(m)
    qvals_orig_order[sorted_idx] = qvals
    
    res = np.full_like(pvals, np.nan)
    res[valid_idx] = qvals_orig_order
    return res

def compute_cohens_d(x, y):
    """Cohen's d for paired samples."""
    d = x - y
    std = np.std(d, ddof=1)
    if std == 0:
        return 0.0
    return np.mean(d) / std

def compute_rank_biserial(x, y):
    """Rank-biserial correlation for Wilcoxon signed-rank test."""
    d = x - y
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(d))
    w_plus = np.sum(ranks[d > 0])
    w_minus = np.sum(ranks[d < 0])
    w_total = w_plus + w_minus
    if w_total == 0:
        return 0.0
    return (w_plus - w_minus) / w_total

def compute_confidence_interval(diff, alpha=0.05):
    """Confidence interval for the mean difference."""
    n = len(diff)
    if n < 2:
        return np.nan, np.nan
    m, se = np.mean(diff), stats.sem(diff)
    if se == 0:
        return m, m
    h = se * stats.t.ppf((1 + (1 - alpha)) / 2., n-1)
    return m - h, m + h

def to_md_table(df):
    if df.empty:
        return "No valid comparisons found."
    cols = df.columns.tolist()
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = []
    for _, row in df.iterrows():
        r = []
        for v in row:
            if isinstance(v, float):
                r.append(f"{v:.4f}")
            else:
                r.append(str(v))
        rows.append("| " + " | ".join(r) + " |")
    return "\n".join([header, sep] + rows)

def analyze_data(df, metrics, group_by_col=None):
    results = []
    
    if 'method' not in df.columns:
        return results
        
    methods = df['method'].unique()
    if len(methods) < 2:
        return results

    if 'image_id' not in df.columns:
        df = df.copy()
        df['image_id'] = np.arange(len(df))
        
    agg_df = df.groupby(['image_id', 'method']).mean(numeric_only=True).reset_index()
    pairs = [(methods[i], methods[j]) for i in range(len(methods)) for j in range(i+1, len(methods))]
    
    for metric in metrics:
        if metric not in agg_df.columns:
            continue
            
        for m1, m2 in pairs:
            d1 = agg_df[agg_df['method'] == m1].set_index('image_id')[metric].dropna()
            d2 = agg_df[agg_df['method'] == m2].set_index('image_id')[metric].dropna()
            
            common_idx = d1.index.intersection(d2.index)
            if len(common_idx) < 3:
                continue
                
            x = d1.loc[common_idx].values
            y = d2.loc[common_idx].values
            
            diff = x - y
            delta_mean = np.mean(diff)
            delta_median = np.median(diff)
            ci_lower, ci_upper = compute_confidence_interval(diff)
            
            # Test normality
            stat_shapiro, p_shapiro = stats.shapiro(diff)
            
            if p_shapiro > 0.05:
                test_name = "Paired t-test"
                stat, p_val = stats.ttest_rel(x, y)
                effect_size = compute_cohens_d(x, y)
                effect_size_name = "Cohen's d"
            else:
                test_name = "Wilcoxon signed-rank"
                if np.all(diff == 0):
                    stat, p_val = 0, 1.0
                    effect_size = 0.0
                else:
                    stat, p_val = stats.wilcoxon(x, y)
                    effect_size = compute_rank_biserial(x, y)
                effect_size_name = "Rank-Biserial"
                
            res = {
                'Split': group_by_col if group_by_col else 'Overall',
                'Metric': metric,
                'Method_A': m1,
                'Method_B': m2,
                'N': len(common_idx),
                'Delta_Mean': delta_mean,
                'Delta_Median': delta_median,
                'CI_Lower': ci_lower,
                'CI_Upper': ci_upper,
                'Test_Used': test_name,
                'Statistic': stat,
                'P_Value': p_val,
                'Effect_Size_Name': effect_size_name,
                'Effect_Size': effect_size
            }
            results.append(res)
            
    return results

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default='research/results/performance_raw.csv')
    parser.add_argument('--out-dir', default='research/results')
    args = parser.parse_args()
    
    input_file = Path(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    csv_out = out_dir / 'statistical_comparisons.csv'
    md_out = out_dir / 'statistical_report.md'
    
    if not input_file.exists():
        pd.DataFrame().to_csv(csv_out, index=False)
        with open(md_out, 'w', encoding='utf-8') as f:
            f.write("# Statistical Report\n\nNo input data found.\n")
        print(f"Warning: Input file {input_file} not found. Generated empty reports.")
        return
        
    df = pd.read_csv(input_file)
    
    if 'status' in df.columns:
        failed_df = df[df['status'] == 'failed']
        df = df[df['status'] != 'failed']
    else:
        failed_df = pd.DataFrame()
        
    if 'model_requested' in df.columns and 'model_actual' in df.columns:
        violation_mask = df['model_requested'] != df['model_actual']
        df = df[~violation_mask]
        
    if 'fallback_used' in df.columns:
        # Avoid SettingWithCopyWarning
        df = df.copy()
        df.loc[df['fallback_used'] == True, 'method'] = df['method'] + " (Fallback)"
        
    skip_cols = {'image_id', 'method', 'status', 'fallback_used', 'model_requested', 'model_actual', 
                 'category', 'degradation', 'scale', 'backend', 'run_type'}
    metrics = [c for c in df.select_dtypes(include=[np.number]).columns if c not in skip_cols]
    
    all_results = []
    
    # Overall
    all_results.extend(analyze_data(df, metrics, group_by_col='Overall'))
    
    # Subgroups
    for split_col in ['category', 'degradation', 'scale', 'backend']:
        if split_col in df.columns:
            for val in df[split_col].unique():
                sub_df = df[df[split_col] == val]
                all_results.extend(analyze_data(sub_df, metrics, group_by_col=f'{split_col}: {val}'))
                
    if not all_results:
        pd.DataFrame().to_csv(csv_out, index=False)
        with open(md_out, 'w', encoding='utf-8') as f:
            f.write("# Statistical Report\n\nNot enough paired data for statistical comparison.\n")
        print("Generated reports with no valid paired comparisons.")
        return
        
    res_df = pd.DataFrame(all_results)
    res_df['P_Value_FDR'] = compute_fdr_bh(res_df['P_Value'])
    
    res_df.to_csv(csv_out, index=False)
    
    with open(md_out, 'w', encoding='utf-8') as f:
        f.write("# Statistical Report\n\n")
        if not failed_df.empty:
            f.write(f"## Failed Runs\n\nThere were {len(failed_df)} failed runs excluded from analysis.\n\n")
            
        f.write("## Method Comparisons\n\n")
        f.write("> **Note**: Fallback outputs are treated as separate methods (not raw AI). Strict-model violations were excluded.\n\n")
        
        for split, group in res_df.groupby('Split'):
            f.write(f"### Split: {split}\n\n")
            table = group[['Metric', 'Method_A', 'Method_B', 'Delta_Mean', 'CI_Lower', 'CI_Upper', 'Effect_Size', 'P_Value_FDR', 'Test_Used']]
            f.write(to_md_table(table))
            f.write("\n\n")

    print(f"Statistical analysis completed. Saved to {csv_out} and {md_out}")

if __name__ == "__main__":
    main()

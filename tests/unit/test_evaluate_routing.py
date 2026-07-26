import pytest
import json
import pandas as pd
from pathlib import Path
import subprocess

def create_mock_report(out_dir: Path, run_id: str, image_id: str, scale: int, preset: str, model: str, psnr: float, ssim: float, lpips: float, fallback: bool = False, failed: bool = False):
    report = {
        "input": {
            "image_id": image_id,
            "requested_scale": scale,
            "declared_category": "photo",
            "degradation_type": "noise"
        },
        "routing": {
            "requested_preset": preset,
            "routing_reason": ""
        },
        "execution": {
            "actual_model": model
        },
        "decisions": {
            "fallback_used": fallback
        },
        "metrics": {
            "final_user_output": {
                "error": "failed" if failed else None,
                "independent_research_metrics": {
                    "psnr": {"value": psnr},
                    "ssim": {"value": ssim},
                    "lpips": {"value": lpips}
                }
            }
        }
    }
    
    file_path = out_dir / f"{run_id}_report.json"
    with open(file_path, "w") as f:
        json.dump(report, f)

def test_evaluate_routing(tmp_path):
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir()
    
    results_dir = tmp_path / "results"
    
    # Image 1: Auto Best picks SwinIR. Oracle is SwinIR (PSNR 35.0 vs EDSR 30.0). Top-1 Hit!
    create_mock_report(reports_dir, "run1_fixed1", "img1", 2, "SwinIR Fixed", "swinir", 35.0, 0.95, 0.1)
    create_mock_report(reports_dir, "run1_fixed2", "img1", 2, "EDSR Fixed", "edsr", 30.0, 0.90, 0.2)
    create_mock_report(reports_dir, "run1_auto", "img1", 2, "Auto Best", "swinir", 35.0, 0.95, 0.1)

    # Image 2: Auto Best picks EDSR (PSNR 31.0). Oracle is SwinIR (PSNR 32.0). Top-2 Hit, Regret 1.0!
    create_mock_report(reports_dir, "run2_fixed1", "img2", 2, "SwinIR Fixed", "swinir", 32.0, 0.92, 0.15)
    create_mock_report(reports_dir, "run2_fixed2", "img2", 2, "EDSR Fixed", "edsr", 31.0, 0.91, 0.16)
    create_mock_report(reports_dir, "run2_fixed3", "img2", 2, "Real-ESRGAN Fixed", "realesrgan", 25.0, 0.80, 0.3)
    create_mock_report(reports_dir, "run2_auto", "img2", 2, "Auto Best", "edsr", 31.0, 0.91, 0.16)

    # Run script
    script_path = Path(__file__).resolve().parent.parent.parent / "research" / "analysis" / "evaluate_routing.py"
    cmd = [
        "python", str(script_path),
        "--experiment-id", "test_exp",
        "--reports-dir", str(reports_dir),
        "--results-dir", str(results_dir)
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0, f"Script failed: {result.stderr}"

    # Verify per-image CSV
    per_img_csv = results_dir / "routing_per_image.csv"
    assert per_img_csv.exists()
    
    df = pd.read_csv(per_img_csv)
    assert len(df) == 2
    
    img1 = df[df["image_id"] == "img1"].iloc[0]
    assert img1["top1_hit_psnr"] == True
    assert img1["regret_psnr"] == 0.0
    assert img1["oracle_psnr_model"] == "swinir"
    
    img2 = df[df["image_id"] == "img2"].iloc[0]
    assert img2["top1_hit_psnr"] == False
    assert img2["top2_hit_psnr"] == True
    assert img2["regret_psnr"] == 1.0
    assert img2["oracle_psnr_model"] == "swinir"
    assert img2["auto_model"] == "edsr"

    # Verify summary CSV
    summary_csv = results_dir / "routing_summary.csv"
    assert summary_csv.exists()
    sum_df = pd.read_csv(summary_csv, index_col=0)
    
    # img1: hit=1, regret=0. img2: hit=0, regret=1
    assert sum_df.loc["PSNR Top-1 Hit Rate", "Value"] == 0.5
    assert sum_df.loc["PSNR Avg Regret", "Value"] == 0.5

    # Verify failures Markdown
    fail_md = results_dir / "routing_failures.md"
    assert fail_md.exists()
    md_content = fail_md.read_text()
    assert "img2" in md_content
    assert "**Regret:** 1.00 dB" in md_content

import pytest
import json
import pandas as pd
from pathlib import Path
import subprocess

def create_mock_report(out_dir: Path, run_id: str, image_id: str, scale: int, gate_verdict: str, fallback: bool, ai_psnr: float, ai_ssim: float, ai_lpips: float, bic_psnr: float, bic_ssim: float, bic_lpips: float):
    report = {
        "identity": {
            "run_id": run_id,
        },
        "input": {
            "image_id": image_id,
            "requested_scale": scale,
            "declared_category": "photo",
            "degradation_type": "noise"
        },
        "routing": {
            "requested_preset": "Auto Best",
            "routing_reason": ""
        },
        "execution": {
            "actual_model": "edsr",
            "requested_backend": "onnx"
        },
        "decisions": {
            "fallback_used": fallback,
            "production_gate_verdict": gate_verdict
        },
        "metrics": {
            "final_user_output": {
                "error": None
            },
            "postprocessed_output": {
                "independent_research_metrics": {
                    "psnr": {"value": ai_psnr},
                    "ssim": {"value": ai_ssim},
                    "lpips": {"value": ai_lpips}
                }
            },
            "baseline_bicubic": {
                "independent_research_metrics": {
                    "psnr": {"value": bic_psnr},
                    "ssim": {"value": bic_ssim},
                    "lpips": {"value": bic_lpips}
                }
            }
        }
    }
    
    file_path = out_dir / f"{run_id}_report.json"
    with open(file_path, "w") as f:
        json.dump(report, f)

def test_evaluate_quality_gate(tmp_path):
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir()
    
    results_dir = tmp_path / "results"
    
    # 1. True Acceptance (TA)
    # Gate accepts. AI > Bicubic
    create_mock_report(reports_dir, "run1", "img1", 2, "ACCEPT", False, 32.0, 0.90, 0.1, 30.0, 0.85, 0.2)
    
    # 2. False Acceptance (FA)
    # Gate accepts. AI < Bicubic
    create_mock_report(reports_dir, "run2", "img2", 2, "ACCEPT", False, 28.0, 0.80, 0.3, 30.0, 0.85, 0.2)

    # 3. True Rejection (TR)
    # Gate rejects. AI < Bicubic
    create_mock_report(reports_dir, "run3", "img3", 2, "REJECT", True, 28.0, 0.80, 0.3, 30.0, 0.85, 0.2)

    # 4. False Rejection (FR)
    # Gate rejects. AI > Bicubic
    create_mock_report(reports_dir, "run4", "img4", 2, "REJECT", True, 35.0, 0.95, 0.05, 30.0, 0.85, 0.2)

    # Run script with PSNR policy
    script_path = Path(__file__).resolve().parent.parent.parent / "research" / "analysis" / "evaluate_quality_gate.py"
    cmd = [
        "python", str(script_path),
        "--experiment-id", "test_exp",
        "--reports-dir", str(reports_dir),
        "--results-dir", str(results_dir),
        "--gt-policy", "psnr"
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0, f"Script failed: {result.stderr}"

    # Verify per-image CSV
    per_img_csv = results_dir / "quality_gate_confusion.csv"
    assert per_img_csv.exists()
    
    df = pd.read_csv(per_img_csv)
    assert len(df) == 4
    
    r1 = df[df["image_id"] == "img1"].iloc[0]
    assert r1["classification"] == "TA"
    
    r2 = df[df["image_id"] == "img2"].iloc[0]
    assert r2["classification"] == "FA"

    r3 = df[df["image_id"] == "img3"].iloc[0]
    assert r3["classification"] == "TR"
    
    r4 = df[df["image_id"] == "img4"].iloc[0]
    assert r4["classification"] == "FR"

    # Verify summary JSON
    summary_json = results_dir / "quality_gate_summary.json"
    assert summary_json.exists()
    with open(summary_json) as f:
        sum_data = json.load(f)
    
    global_metrics = sum_data["global"]
    assert global_metrics["TA"] == 1
    assert global_metrics["FA"] == 1
    assert global_metrics["TR"] == 1
    assert global_metrics["FR"] == 1
    assert global_metrics["precision"] == 0.5
    assert global_metrics["recall"] == 0.5
    assert global_metrics["specificity"] == 0.5
    assert global_metrics["far"] == 0.5
    assert global_metrics["frr"] == 0.5
    assert global_metrics["balanced_accuracy"] == 0.5
    assert global_metrics["gate_coverage"] == 0.5

    # Verify failures Markdown
    fa_md = results_dir / "false_acceptance_cases.md"
    assert fa_md.exists()
    md_content = fa_md.read_text()
    assert "img2" in md_content
    assert "img1" not in md_content

    fr_md = results_dir / "false_rejection_cases.md"
    assert fr_md.exists()
    md_content = fr_md.read_text()
    assert "img4" in md_content
    assert "img3" not in md_content

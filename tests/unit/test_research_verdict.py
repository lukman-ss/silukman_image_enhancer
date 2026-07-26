import pytest
from research.evaluation.verdict import (
    evaluate_research_quality, 
    VerdictPolicy, 
    ResearchVerdictLabel
)
from research.models.research_run import StageMetrics

def test_night_street_regression_prevents_false_positive():
    """
    Test that an image which has much higher sharpness (internal metric) but 
    terrible PSNR compared to baseline does NOT get an AI_STRICTLY_BETTER verdict.
    """
    # Simulate Baseline metrics
    baseline_metrics = StageMetrics()
    baseline_metrics.independent_research_metrics = {
        "psnr": {"status": "ok", "value": 28.0},
        "ssim": {"status": "ok", "value": 0.85},
    }
    baseline_metrics.internal_gate_metrics = {
        "sobel_energy": {"status": "ok", "value": 500.0}
    }
    
    # Simulate AI output metrics for night_street (oversharpened, noisy)
    ai_metrics = StageMetrics()
    ai_metrics.independent_research_metrics = {
        "psnr": {"status": "ok", "value": 25.0}, # Huge regression (3.0 dB lower)
        "ssim": {"status": "ok", "value": 0.70}, # Huge regression
    }
    ai_metrics.internal_gate_metrics = {
        "sobel_energy": {"status": "ok", "value": 2500.0} # "Looks sharper"
    }
    
    policy = VerdictPolicy(
        primary_metric="psnr",
        secondary_metrics=["ssim"],
        minimum_improvement={"psnr": 0.5, "ssim": 0.02},
        allowed_regression={"psnr": 0.2, "ssim": 0.005},
        evaluation_strategy="pareto"
    )
    
    verdict = evaluate_research_quality(baseline_metrics, ai_metrics, policy)
    
    # Because PSNR regression (25.0 - 28.0 = -3.0) is worse than allowed_regression (0.2)
    # AND SSIM regressed, the result MUST NOT be AI_STRICTLY_BETTER.
    # In a pareto evaluation where baseline is strictly better on all independent metrics, 
    # it should output BASELINE_STRICTLY_BETTER.
    assert verdict == ResearchVerdictLabel.BASELINE_STRICTLY_BETTER.value
    assert verdict != ResearchVerdictLabel.AI_STRICTLY_BETTER.value

def test_ai_strictly_better_pareto():
    baseline_metrics = StageMetrics()
    baseline_metrics.independent_research_metrics = {
        "psnr": {"status": "ok", "value": 28.0},
        "ssim": {"status": "ok", "value": 0.85},
    }
    
    ai_metrics = StageMetrics()
    ai_metrics.independent_research_metrics = {
        "psnr": {"status": "ok", "value": 29.0}, # +1.0 dB
        "ssim": {"status": "ok", "value": 0.85}, # Identical
    }
    
    policy = VerdictPolicy(
        primary_metric="psnr",
        secondary_metrics=["ssim"],
        evaluation_strategy="pareto"
    )
    
    verdict = evaluate_research_quality(baseline_metrics, ai_metrics, policy)
    
    assert verdict == ResearchVerdictLabel.AI_STRICTLY_BETTER.value

def test_ai_mixed_result_pareto():
    baseline_metrics = StageMetrics()
    baseline_metrics.independent_research_metrics = {
        "psnr": {"status": "ok", "value": 28.0},
        "ssim": {"status": "ok", "value": 0.85},
    }
    
    ai_metrics = StageMetrics()
    ai_metrics.independent_research_metrics = {
        "psnr": {"status": "ok", "value": 30.0}, # +2.0 dB (Improves)
        "ssim": {"status": "ok", "value": 0.83}, # -0.02 (Regresses beyond allowed 0.005)
    }
    
    policy = VerdictPolicy(
        primary_metric="psnr",
        secondary_metrics=["ssim"],
        evaluation_strategy="pareto"
    )
    
    verdict = evaluate_research_quality(baseline_metrics, ai_metrics, policy)
    
    assert verdict == ResearchVerdictLabel.AI_MIXED_RESULT.value

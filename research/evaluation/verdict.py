import enum
from typing import Dict, Any, List
from dataclasses import dataclass, field

from research.models.research_run import StageMetrics

class ResearchVerdictLabel(str, enum.Enum):
    AI_STRICTLY_BETTER = "AI_STRICTLY_BETTER"
    AI_MIXED_RESULT = "AI_MIXED_RESULT"
    BASELINE_STRICTLY_BETTER = "BASELINE_STRICTLY_BETTER"
    STATISTICALLY_EQUIVALENT = "STATISTICALLY_EQUIVALENT"
    NOT_COMPARABLE = "NOT_COMPARABLE"
    METRIC_ERROR = "METRIC_ERROR"

@dataclass
class VerdictPolicy:
    primary_metric: str = "psnr"
    secondary_metrics: List[str] = field(default_factory=lambda: ["ssim"])
    minimum_improvement: Dict[str, float] = field(default_factory=lambda: {"psnr": 0.5, "ssim": 0.02})
    allowed_regression: Dict[str, float] = field(default_factory=lambda: {"psnr": 0.2, "ssim": 0.005, "lpips": 0.01})
    evaluation_strategy: str = "pareto" # "pareto" or "majority_vote"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "primary_metric": self.primary_metric,
            "secondary_metrics": self.secondary_metrics,
            "minimum_improvement": self.minimum_improvement,
            "allowed_regression": self.allowed_regression,
            "evaluation_strategy": self.evaluation_strategy
        }

def evaluate_research_quality(
    baseline_metrics: StageMetrics, 
    ai_metrics: StageMetrics, 
    policy: VerdictPolicy
) -> str:
    """
    Evaluates the AI output against the baseline using independent research metrics.
    Internal gate metrics (like sharpness or Sobel energy) are strictly ignored in this decision,
    preventing false AI_STRICTLY_BETTER verdicts based solely on sharpening filters.
    """
    if baseline_metrics.error or ai_metrics.error:
        return ResearchVerdictLabel.METRIC_ERROR.value
        
    b_indep = baseline_metrics.independent_research_metrics
    a_indep = ai_metrics.independent_research_metrics
    
    # Check if primary metric exists and is OK in both
    pm = policy.primary_metric
    if pm not in b_indep or pm not in a_indep:
        return ResearchVerdictLabel.NOT_COMPARABLE.value
        
    if b_indep[pm].get("status") != "ok" or a_indep[pm].get("status") != "ok":
        # If dimension mismatch, it returns error status
        return ResearchVerdictLabel.NOT_COMPARABLE.value
        
    # Get values
    # We assume metrics like psnr, ssim higher is better. 
    # Metrics like mse, mae, lpips lower is better. We need to handle polarity.
    def is_higher_better(metric_name: str) -> bool:
        return metric_name in ("psnr", "ssim", "brisque", "face_region_psnr", "edge_preservation")
        
    metrics_to_check = [pm] + policy.secondary_metrics
    
    improvements = {}
    regressions = {}
    
    for m in metrics_to_check:
        if m in b_indep and m in a_indep and b_indep[m].get("status") == "ok" and a_indep[m].get("status") == "ok":
            val_b = b_indep[m].get("value")
            val_a = a_indep[m].get("value")
            
            if val_b is None or val_a is None:
                continue
                
            delta = val_a - val_b
            if not is_higher_better(m):
                delta = -delta # Invert so positive delta means improvement
                
            min_imp = policy.minimum_improvement.get(m, 0.0)
            max_reg = policy.allowed_regression.get(m, 0.0)
            
            improvements[m] = delta >= min_imp
            regressions[m] = delta < -max_reg
            
            # Record numerical delta for pareto
            improvements[m + "_val"] = delta
            
    if not improvements:
        return ResearchVerdictLabel.NOT_COMPARABLE.value
        
    if policy.evaluation_strategy == "pareto":
        # Pareto improvement: NO severe regressions, AND at least one metric improved by minimum_improvement
        has_severe_regression = any(regressions.values())
        has_material_improvement = any(improvements[m] for m in metrics_to_check if m in improvements)
        
        if has_severe_regression:
            # If the baseline is strictly better across the board?
            # Check if all metrics regressed and baseline had material improvement
            if all(improvements.get(m + "_val", 0) <= 0 for m in metrics_to_check if m + "_val" in improvements):
                return ResearchVerdictLabel.BASELINE_STRICTLY_BETTER.value
            return ResearchVerdictLabel.AI_MIXED_RESULT.value
            
        if has_material_improvement:
            return ResearchVerdictLabel.AI_STRICTLY_BETTER.value
            
        return ResearchVerdictLabel.STATISTICALLY_EQUIVALENT.value
        
    elif policy.evaluation_strategy == "majority_vote":
        # Simple majority of checked metrics improved
        imp_count = sum(1 for m in metrics_to_check if m in improvements and improvements[m])
        reg_count = sum(1 for m in regressions.values() if m)
        
        # If any severe regression in primary metric, it's mixed
        if regressions.get(pm, False):
            return ResearchVerdictLabel.AI_MIXED_RESULT.value
            
        if imp_count > len(metrics_to_check) / 2:
            return ResearchVerdictLabel.AI_STRICTLY_BETTER.value
        elif reg_count > len(metrics_to_check) / 2:
            return ResearchVerdictLabel.BASELINE_STRICTLY_BETTER.value
        else:
            return ResearchVerdictLabel.STATISTICALLY_EQUIVALENT.value
            
    return ResearchVerdictLabel.NOT_COMPARABLE.value

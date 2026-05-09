from __future__ import annotations


def get_final_verdict(report: dict) -> str:
    performance_adapter = report.get("performance_adapter", {})
    comparison = report["comparison_to_bicubic"]
    crop = comparison["crop_comparison"]

    if performance_adapter.get("used"):
        return "AI_FAILED_DUE_TO_INTERNAL_DOWNSCALE"

    if crop["crop_pass_ratio"] >= 0.65 and comparison["detail_gain_score"] > 0:
        return "AI_ENHANCED_STRONG"

    if crop["crop_pass_ratio"] >= 0.5 and comparison["perceptual_quality_score"] >= 6:
        return "AI_ENHANCED_MODERATE"

    if comparison["face_naturalness_score"] >= 7.5 and comparison["detail_gain_score"] < 0:
        return "AI_CLEANER_BUT_NOT_SHARPER"

    return "AI_NOT_BETTER_THAN_RESIZE"

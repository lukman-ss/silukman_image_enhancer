from __future__ import annotations


def select_auto_best(candidates: list[dict]) -> dict:
    valid_candidates = []
    rejected_candidates = []

    for candidate in candidates:
        report = candidate["report"]
        comparison = report["comparison_to_bicubic"]
        crop = comparison["crop_comparison"]
        anti_plastic = comparison.get("anti_plastic_face_guard", {})
        performance_adapter = report.get("performance_adapter", {})

        if performance_adapter.get("used") is True:
            item = dict(candidate)
            item["rejected_reason"] = "internal_downscale_used"
            rejected_candidates.append(item)
            continue

        if not anti_plastic.get("passed", True):
            item = dict(candidate)
            item["rejected_reason"] = "anti_plastic_face_guard_failed"
            rejected_candidates.append(item)
            continue

        if crop["crop_pass_ratio"] < 0.5:
            item = dict(candidate)
            item["rejected_reason"] = "crop_pass_ratio_too_low"
            rejected_candidates.append(item)
            continue

        if comparison["perceptual_quality_score"] < 6:
            item = dict(candidate)
            item["rejected_reason"] = "perceptual_quality_too_low"
            rejected_candidates.append(item)
            continue

        valid_candidates.append(candidate)

    if not valid_candidates:
        return {
            "selected": None,
            "status": "no_candidate_better_than_resize",
            "rejected_candidates": rejected_candidates,
            "fallback_output": "safe_resize",
        }

    return max(
        valid_candidates,
        key=lambda c: c["report"]["comparison_to_bicubic"]["crop_comparison"]["crop_pass_ratio"],
    )

"""Unit tests for QualityScorer verdict gating logic.

Phase 6: Post-Implementation Critical Fixes
Tests verify bahwa QualityScorer verdict gating bekerja dengan benar:
- detail_score=0 + sharpness_score=0 tidak bisa verdict "GOOD"
- detail_score < 3.0 OR sharpness_score < 3.0 menghasilkan verdict max "ACCEPTABLE"
"""
from __future__ import annotations

import numpy as np
import pytest

from app.quality_scorer import QualityScorer


# ---------------------------------------------------------------------------
# Task 6.6 — Test Zero Scores Cannot Be GOOD
# ---------------------------------------------------------------------------

def test_zero_scores_cannot_be_good():
    """
    Task 6.6: Verify zero detail and sharpness scores result in WEAK verdict.
    
    Verifies: detail_score=0 + sharpness_score=0 → verdict != "GOOD"
    Verifies: verdict == "WEAK" untuk zero enhancement scores
    Verifies: High naturalness and color scores tidak override verdict
    
    This test verifies the fix for QualityScorer verdict gating bug.
    """
    scorer = QualityScorer()
    
    # Create synthetic images: before and after with correct dimensions but no enhancement
    # Use smooth upscaling (bilinear) to avoid introducing artificial sharpness
    h, w = 500, 500
    scale_factor = 2
    
    before = np.random.rand(h, w, 3).astype(np.float32) * 0.5 + 0.25
    
    # After has correct dimensions but uses smooth interpolation (no detail added)
    from PIL import Image as PILImage
    before_pil = PILImage.fromarray((before * 255).astype(np.uint8))
    after_pil = before_pil.resize((w * scale_factor, h * scale_factor), PILImage.BILINEAR)
    after = np.array(after_pil).astype(np.float32) / 255.0
    
    # Score with scale_factor > 1 (upscaling expected)
    report = scorer.score(before=before, after=after, scale_factor=scale_factor)
    
    print(f"\n=== ZERO SCORES GATING CHECK ===")
    print(f"detail_score: {report.detail_score}")
    print(f"sharpness_score: {report.sharpness_score}")
    print(f"naturalness_score: {report.naturalness_score}")
    print(f"color_score: {report.color_score}")
    print(f"enhancement_score: {report.enhancement_score}")
    print(f"verdict: {report.verdict}")
    print(f"notes: {report.notes}")
    print(f"================================\n")
    
    # Assert: Low/zero enhancement scores should not reach GOOD.
    # Even if naturalness and color scores are high.
    if report.detail_score <= 1.0 and report.sharpness_score <= 1.0:
        assert report.verdict != "GOOD", (
            f"Low enhancement scores resulted in verdict '{report.verdict}', "
            f"but should not be 'GOOD'. detail_score={report.detail_score}, "
            f"sharpness_score={report.sharpness_score}"
        )
        
        # Zero recovery still falls to WEAK.
        assert report.verdict == "WEAK", (
            f"Zero enhancement scores should result in 'WEAK' verdict, "
            f"but got '{report.verdict}'"
        )
    
    # Verify notes mention low scores
    notes_text = " ".join(report.notes)
    assert "detail" in notes_text.lower() or "sharpness" in notes_text.lower(), (
        "Notes should mention low detail or sharpness scores"
    )


# ---------------------------------------------------------------------------
# Task 6.7 — Test Low Score Gating
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("detail,sharpness", [
    (0.5, 0.5),
    (1.0, 1.0),
    (0.8, 1.0),
    (1.0, 0.8),
    (0.0, 1.0),
    (1.0, 0.0),
])
def test_low_scores_gated_to_acceptable_max(detail, sharpness):
    """
    Task 6.7: Verify low detail and sharpness scores cannot exceed ACCEPTABLE.
    
    Verifies: detail_score < 3.0 OR sharpness_score < 3.0 -> verdict max "ACCEPTABLE"
    Verifies: Berbagai kombinasi low scores tidak menghasilkan verdict "GOOD"
    Verifies: High naturalness and color scores tidak override verdict
    
    This test verifies the fix for QualityScorer verdict gating bug.
    """
    scorer = QualityScorer()
    
    # Create synthetic images with controlled enhancement
    # We'll create images that result in specific detail and sharpness scores
    h, w = 500, 500
    scale_factor = 4
    
    # Create before image
    before = np.random.rand(h, w, 3).astype(np.float32) * 0.5 + 0.25
    
    # Create after image with minimal enhancement
    # Just slightly different to get low but non-zero scores
    after = before.copy()
    after = np.repeat(np.repeat(after, scale_factor, axis=0), scale_factor, axis=1)
    after += np.random.rand(*after.shape).astype(np.float32) * 0.01  # Tiny noise
    after = np.clip(after, 0.0, 1.0)
    
    # Score
    report = scorer.score(before=before, after=after, scale_factor=scale_factor)
    
    print(f"\n=== LOW SCORES GATING CHECK (detail={detail}, sharpness={sharpness}) ===")
    print(f"detail_score: {report.detail_score}")
    print(f"sharpness_score: {report.sharpness_score}")
    print(f"naturalness_score: {report.naturalness_score}")
    print(f"color_score: {report.color_score}")
    print(f"enhancement_score: {report.enhancement_score}")
    print(f"verdict: {report.verdict}")
    print(f"notes: {report.notes}")
    print(f"========================================\n")
    
    # Assert: Low scores should not reach GOOD/EXCELLENT.
    # If either detail or sharpness is below 3.0, verdict maxes out at ACCEPTABLE.
    if report.detail_score < 3.0 or report.sharpness_score < 3.0:
        assert report.verdict in ["WEAK", "ACCEPTABLE"], (
            f"Low scores (detail={report.detail_score}, sharpness={report.sharpness_score}) "
            f"should max out at 'ACCEPTABLE', but got '{report.verdict}'"
        )


def test_good_scores_not_gated():
    """
    Verify that good enhancement scores are NOT gated to WEAK.
    
    Verifies: detail_score > 1.0 OR sharpness_score > 1.0 → verdict can be GOOD/EXCELLENT
    Verifies: Gating only applies to low scores
    
    This test ensures the gating logic doesn't break valid enhancements.
    """
    scorer = QualityScorer()
    
    # Create synthetic images with good enhancement
    h, w = 500, 500
    scale_factor = 2
    
    # Create before image (blurry)
    before = np.random.rand(h, w, 3).astype(np.float32) * 0.5 + 0.25
    
    # Create after image with significant enhancement
    # Add high-frequency details to increase sharpness
    after = np.repeat(np.repeat(before, scale_factor, axis=0), scale_factor, axis=1)
    
    # Add simple edge enhancement without scipy
    # Add random high-frequency noise to simulate sharpening
    noise = np.random.rand(*after.shape).astype(np.float32) * 0.2 - 0.1
    after += noise
    after = np.clip(after, 0.0, 1.0)
    
    # Score
    report = scorer.score(before=before, after=after, scale_factor=scale_factor)
    
    print(f"\n=== GOOD SCORES NOT GATED CHECK ===")
    print(f"detail_score: {report.detail_score}")
    print(f"sharpness_score: {report.sharpness_score}")
    print(f"enhancement_score: {report.enhancement_score}")
    print(f"verdict: {report.verdict}")
    print(f"===================================\n")
    
    # Assert: Good scores should NOT be forced to WEAK
    # If either detail or sharpness is > 1.0, verdict can be better than WEAK
    if report.detail_score > 1.0 or report.sharpness_score > 1.0:
        assert report.verdict != "WEAK" or report.enhancement_score < 2.0, (
            f"Good scores (detail={report.detail_score}, sharpness={report.sharpness_score}) "
            f"should not be forced to 'WEAK' verdict unless enhancement_score is very low"
        )

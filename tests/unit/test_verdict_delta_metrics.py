"""
Unit tests for _assign_gated_verdict with delta metrics prioritization.

Tests verify that the refactored verdict logic prioritizes measured quality
improvement (delta metrics) over model claims (is_real_enhancer flag).
"""

import pytest
from app.quality_scorer import _assign_gated_verdict


class TestVerdictDeltaMetricsPrioritization:
    """Test that delta metrics are the primary criterion for verdict assignment."""

    def test_weak_verdict_when_all_deltas_below_5_percent(self):
        """When all delta metrics < 5%, verdict should be WEAK regardless of high absolute scores."""
        verdict = _assign_gated_verdict(
            enhancement_score=8.0,  # High enhancement score
            detail_score=7.0,  # High detail score
            sharpness_score=7.0,  # High sharpness score
            scale_factor=2,
            is_real_enhancer=True,
            fallback_used=False,
            sharpness_delta=3.0,  # < 5%
            edge_detail_delta=4.0,  # < 5%
            texture_delta=2.0,  # < 5%
        )
        assert verdict == "WEAK", "All deltas < 5% should result in WEAK verdict"

    def test_moderate_verdict_when_avg_delta_5_to_10_percent(self):
        """When average delta is 5-10%, verdict should be MODERATE."""
        verdict = _assign_gated_verdict(
            enhancement_score=5.0,
            detail_score=5.0,
            sharpness_score=5.0,
            scale_factor=2,
            is_real_enhancer=True,
            fallback_used=False,
            sharpness_delta=6.0,
            edge_detail_delta=8.0,
            texture_delta=7.0,  # avg = 7.0%
        )
        assert verdict == "MODERATE", "Average delta 5-10% should result in MODERATE verdict"

    def test_good_verdict_when_avg_delta_10_to_20_percent(self):
        """When average delta is 10-20%, verdict should be GOOD."""
        verdict = _assign_gated_verdict(
            enhancement_score=6.0,
            detail_score=6.0,
            sharpness_score=6.0,
            scale_factor=2,
            is_real_enhancer=True,
            fallback_used=False,
            sharpness_delta=12.0,
            edge_detail_delta=15.0,
            texture_delta=18.0,  # avg = 15.0%
        )
        assert verdict == "GOOD", "Average delta 10-20% should result in GOOD verdict"

    def test_strong_verdict_when_avg_delta_above_20_percent(self):
        """When average delta >= 20%, verdict should be STRONG."""
        verdict = _assign_gated_verdict(
            enhancement_score=8.0,
            detail_score=7.0,
            sharpness_score=7.0,
            scale_factor=2,
            is_real_enhancer=True,
            fallback_used=False,
            sharpness_delta=25.0,
            edge_detail_delta=30.0,
            texture_delta=22.0,  # avg = 25.67%
        )
        assert verdict == "STRONG", "Average delta >= 20% should result in STRONG verdict"

    def test_absolute_scores_cap_verdict_from_delta_metrics(self):
        """Absolute scores should cap the verdict even with high delta metrics."""
        verdict = _assign_gated_verdict(
            enhancement_score=8.0,
            detail_score=3.5,  # Low absolute score
            sharpness_score=3.5,  # Low absolute score
            scale_factor=2,
            is_real_enhancer=True,
            fallback_used=False,
            sharpness_delta=25.0,  # High delta
            edge_detail_delta=30.0,  # High delta
            texture_delta=22.0,  # High delta, avg = 25.67%
        )
        assert verdict == "MODERATE", "Low absolute scores should cap verdict at MODERATE"

    def test_artifact_score_caps_verdict_to_weak(self):
        """Low artifact score should cap verdict at WEAK."""
        verdict = _assign_gated_verdict(
            enhancement_score=8.0,
            detail_score=7.0,
            sharpness_score=7.0,
            scale_factor=2,
            artifact_score=3.0,  # Low artifact score
            is_real_enhancer=True,
            fallback_used=False,
            sharpness_delta=25.0,
            edge_detail_delta=30.0,
            texture_delta=22.0,
        )
        assert verdict == "WEAK", "Low artifact score should cap verdict at WEAK"

    def test_naturalness_score_caps_verdict_to_moderate(self):
        """Low naturalness score should cap verdict at MODERATE."""
        verdict = _assign_gated_verdict(
            enhancement_score=8.0,
            detail_score=7.0,
            sharpness_score=7.0,
            scale_factor=2,
            naturalness_score=5.0,  # Low naturalness score
            is_real_enhancer=True,
            fallback_used=False,
            sharpness_delta=25.0,
            edge_detail_delta=30.0,
            texture_delta=22.0,
        )
        assert verdict == "MODERATE", "Low naturalness score should cap verdict at MODERATE"

    def test_legacy_logic_when_delta_metrics_unavailable(self):
        """When delta metrics are None, should use legacy verdict logic."""
        verdict = _assign_gated_verdict(
            enhancement_score=5.5,
            detail_score=5.0,
            sharpness_score=5.0,
            scale_factor=2,
            is_real_enhancer=True,
            fallback_used=False,
            sharpness_delta=None,  # No delta metrics
            edge_detail_delta=None,
            texture_delta=None,
        )
        # Should use legacy logic based on enhancement_score
        assert verdict in ["MODERATE", "GOOD"], "Should use legacy verdict logic when deltas unavailable"

    def test_model_metadata_only_used_when_no_delta_metrics(self):
        """Model metadata (is_real_enhancer) should only affect verdict when delta metrics unavailable."""
        # With delta metrics, is_real_enhancer should not matter
        verdict_with_deltas = _assign_gated_verdict(
            enhancement_score=8.0,
            detail_score=7.0,
            sharpness_score=7.0,
            scale_factor=2,
            is_real_enhancer=True,  # Model claims it's real
            fallback_used=False,
            sharpness_delta=3.0,  # But deltas show poor improvement
            edge_detail_delta=4.0,
            texture_delta=2.0,
        )
        assert verdict_with_deltas == "WEAK", "Delta metrics should override model claims"

        # Without delta metrics, is_real_enhancer should matter
        verdict_no_deltas = _assign_gated_verdict(
            enhancement_score=8.0,
            detail_score=7.0,
            sharpness_score=7.0,
            scale_factor=2,
            is_real_enhancer=False,  # Not a real enhancer
            fallback_used=False,
            sharpness_delta=None,
            edge_detail_delta=None,
            texture_delta=None,
        )
        assert verdict_no_deltas == "UPSCALE_ONLY", "Model metadata should be used when deltas unavailable"

    def test_notes_include_delta_metrics_explanation(self):
        """Notes should explain verdict based on delta metrics."""
        notes = []
        verdict = _assign_gated_verdict(
            enhancement_score=8.0,
            detail_score=7.0,
            sharpness_score=7.0,
            scale_factor=2,
            notes=notes,
            is_real_enhancer=True,
            fallback_used=False,
            sharpness_delta=25.0,
            edge_detail_delta=30.0,
            texture_delta=22.0,
        )
        assert verdict == "STRONG"
        assert any("Strong improvement detected" in note for note in notes), \
            "Notes should explain strong improvement from delta metrics"

    def test_notes_explain_weak_verdict_from_low_deltas(self):
        """Notes should explain WEAK verdict when deltas are low."""
        notes = []
        verdict = _assign_gated_verdict(
            enhancement_score=8.0,
            detail_score=7.0,
            sharpness_score=7.0,
            scale_factor=2,
            notes=notes,
            is_real_enhancer=True,
            fallback_used=False,
            sharpness_delta=2.0,
            edge_detail_delta=3.0,
            texture_delta=1.0,
        )
        assert verdict == "WEAK"
        assert any("All delta metrics below 5%" in note for note in notes), \
            "Notes should explain WEAK verdict from low delta metrics"

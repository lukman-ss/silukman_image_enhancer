"""Unit tests for current quality verdict gating."""
from __future__ import annotations

import numpy as np
import pytest

from app.quality_scorer import QualityScorer, _assign_gated_verdict


class TestVerdictThresholdGating:
    def test_low_detail_or_sharpness_caps_to_moderate(self):
        scorer = QualityScorer()
        before = np.ones((100, 100, 3), dtype=np.float32) * 128
        after = np.ones((200, 200, 3), dtype=np.float32) * 128
        before[::2, ::2] = 200
        after[::2, ::2] = 200

        report = scorer.score(before, after, scale_factor=2)

        if report.detail_score < 4.0 or report.sharpness_score < 4.0:
            assert report.verdict in ["WEAK", "MODERATE"]

    def test_below_3_caps_to_moderate(self):
        scorer = QualityScorer()
        before = np.ones((100, 100, 3), dtype=np.float32) * 128
        after = np.ones((200, 200, 3), dtype=np.float32) * 128

        report = scorer.score(before, after, scale_factor=2)

        if report.detail_score < 3.0 or report.sharpness_score < 3.0:
            assert report.verdict in ["WEAK", "MODERATE"]

    def test_exact_reported_scores_are_moderate_not_good(self):
        verdict = _assign_gated_verdict(
            enhancement_score=5.5186,
            detail_score=2.7536,
            sharpness_score=2.7536,
            scale_factor=2,
            notes=[],
        )

        assert verdict == "MODERATE"

    def test_zero_detail_and_sharpness_is_weak(self):
        scorer = QualityScorer()
        before = np.ones((100, 100, 3), dtype=np.float32) * 128
        after = np.ones((200, 200, 3), dtype=np.float32) * 128

        report = scorer.score(before, after, scale_factor=2)

        assert report.detail_score == 0.0
        assert report.sharpness_score == 0.0
        assert report.verdict == "WEAK"
        assert report.enhancement_score == 0.0

    def test_good_requires_both_above_4(self):
        scorer = QualityScorer()
        before = np.random.rand(100, 100, 3).astype(np.float32) * 255
        after = np.zeros((200, 200, 3), dtype=np.float32)
        after[::10, :] = 255
        after[:, ::10] = 255

        report = scorer.score(before, after, scale_factor=2)

        if report.verdict in ["GOOD", "STRONG"]:
            assert report.detail_score >= 4.0
            assert report.sharpness_score >= 4.0

    def test_high_other_metrics_cannot_override_low_detail_sharpness(self):
        scorer = QualityScorer()
        before = np.ones((100, 100, 3), dtype=np.float32) * 128
        after = np.ones((200, 200, 3), dtype=np.float32) * 128

        report = scorer.score(before, after, scale_factor=2)

        assert report.verdict != "GOOD"
        assert report.verdict != "STRONG"

    @pytest.mark.parametrize("detail,sharpness,expected", [
        (0.0, 0.0, "WEAK"),
        (1.0, 1.0, "MODERATE"),
        (2.0, 2.0, "MODERATE"),
        (2.5, 2.5, "MODERATE"),
        (2.9, 2.9, "MODERATE"),
        (3.0, 2.9, "MODERATE"),
        (2.9, 3.0, "MODERATE"),
        (3.5, 3.5, "MODERATE"),
        (3.9, 3.9, "MODERATE"),
    ])
    def test_threshold_boundaries(self, detail, sharpness, expected):
        verdict = _assign_gated_verdict(
            enhancement_score=5.5186,
            detail_score=detail,
            sharpness_score=sharpness,
            scale_factor=2,
            notes=[],
        )

        assert verdict == expected

    @pytest.mark.parametrize("detail,sharpness,expected", [
        (4.0, 4.0, "GOOD"),
        (6.4, 7.0, "GOOD"),
        (7.0, 6.4, "GOOD"),
        (6.5, 6.5, "STRONG"),
    ])
    def test_strong_requires_both_scores_at_least_6_5(self, detail, sharpness, expected):
        verdict = _assign_gated_verdict(
            enhancement_score=7.5,
            detail_score=detail,
            sharpness_score=sharpness,
            scale_factor=2,
            notes=[],
        )

        assert verdict == expected


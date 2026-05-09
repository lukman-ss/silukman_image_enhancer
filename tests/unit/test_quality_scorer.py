"""Unit tests for app/quality_scorer.py.

Covers:
- output dimensi sama + scale_factor > 1 → FAILED_FAKE_ENHANCEMENT
- output dimensi benar → dimension_pass True (no FAILED_FAKE_ENHANCEMENT)
- over-sharpen penalty menurunkan naturalness_score
- verdict thresholds sesuai spec
- QualityReport memiliki semua required fields
- score() mengembalikan QualityReport instance
"""
from __future__ import annotations

import numpy as np
import pytest

from app.quality_scorer import QualityReport, QualityScorer, _assign_verdict


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

def _solid(h: int, w: int, value: int = 128, channels: int = 3) -> np.ndarray:
    """Create a solid-colour image."""
    return np.full((h, w, channels), value, dtype=np.uint8)


def _random(h: int, w: int, seed: int = 42, channels: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (h, w, channels), dtype=np.uint8)


def _sharp(h: int, w: int) -> np.ndarray:
    """Checkerboard pattern — high-frequency, very sharp."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    for r in range(h):
        for c in range(w):
            img[r, c] = 255 if (r + c) % 2 == 0 else 0
    return img


@pytest.fixture
def scorer() -> QualityScorer:
    return QualityScorer()


# ---------------------------------------------------------------------------
# 1. FAILED_FAKE_ENHANCEMENT when output dims == input dims but scale_factor > 1
# ---------------------------------------------------------------------------

class TestFakeEnhancementDetection:
    def test_same_dims_scale2_returns_failed(self, scorer):
        before = _random(64, 64)
        after = _random(64, 64, seed=99)  # same size, different content
        report = scorer.score(before, after, scale_factor=2)
        assert report.verdict == "FAILED_FAKE_ENHANCEMENT"

    def test_same_dims_scale4_returns_failed(self, scorer):
        before = _random(32, 32)
        after = _random(32, 32, seed=7)
        report = scorer.score(before, after, scale_factor=4)
        assert report.verdict == "FAILED_FAKE_ENHANCEMENT"

    def test_wrong_dims_scale2_returns_failed(self, scorer):
        """Output is larger but not by the correct factor."""
        before = _random(64, 64)
        after = _random(100, 100)  # not 128×128
        report = scorer.score(before, after, scale_factor=2)
        assert report.verdict == "FAILED_FAKE_ENHANCEMENT"

    def test_failed_fake_has_zero_scores(self, scorer):
        before = _random(64, 64)
        after = _random(64, 64)
        report = scorer.score(before, after, scale_factor=2)
        assert report.enhancement_score == 0.0
        assert report.sharpness_score == 0.0

    def test_failed_fake_has_note(self, scorer):
        before = _random(64, 64)
        after = _random(64, 64)
        report = scorer.score(before, after, scale_factor=2)
        assert len(report.notes) > 0

    def test_scale1_same_dims_not_failed(self, scorer):
        """scale_factor=1 with same dims should NOT be FAILED_FAKE_ENHANCEMENT."""
        before = _random(64, 64)
        after = _random(64, 64, seed=5)
        report = scorer.score(before, after, scale_factor=1)
        assert report.verdict != "FAILED_FAKE_ENHANCEMENT"


# ---------------------------------------------------------------------------
# 2. Correct dimensions → no fake-enhancement verdict
# ---------------------------------------------------------------------------

class TestCorrectDimensions:
    def test_correct_dims_scale2_not_failed(self, scorer):
        before = _random(32, 32)
        after = _random(64, 64, seed=10)  # 32*2 = 64
        report = scorer.score(before, after, scale_factor=2)
        assert report.verdict != "FAILED_FAKE_ENHANCEMENT"

    def test_correct_dims_scale4_not_failed(self, scorer):
        before = _random(16, 16)
        after = _random(64, 64, seed=11)  # 16*4 = 64
        report = scorer.score(before, after, scale_factor=4)
        assert report.verdict != "FAILED_FAKE_ENHANCEMENT"

    def test_correct_dims_enhancement_score_positive(self, scorer):
        before = _random(32, 32)
        after = _random(64, 64, seed=20)
        report = scorer.score(before, after, scale_factor=2)
        assert report.enhancement_score >= 0.0


# ---------------------------------------------------------------------------
# 3. Over-sharpen penalty lowers naturalness_score
# ---------------------------------------------------------------------------

class TestOverSharpenPenalty:
    def test_oversharpen_lowers_naturalness(self, scorer):
        """After image is extremely sharp (checkerboard) vs blurry before."""
        before = _solid(32, 32, value=128)  # flat, no edges
        after_sharp = _sharp(64, 64)        # extreme high-frequency
        report = scorer.score(before, after_sharp, scale_factor=2)
        # naturalness_score should be penalised (< 10)
        assert report.naturalness_score < 10.0

    def test_natural_image_high_naturalness(self, scorer):
        """Smooth upscale should preserve naturalness."""
        rng = np.random.default_rng(0)
        before = rng.integers(100, 160, (32, 32, 3), dtype=np.uint8)
        # Simulate a gentle upscale: tile the image
        after = np.repeat(np.repeat(before, 2, axis=0), 2, axis=1)
        report = scorer.score(before, after, scale_factor=2)
        # Should not be penalised heavily
        assert report.naturalness_score >= 5.0


# ---------------------------------------------------------------------------
# 4. Verdict thresholds
# ---------------------------------------------------------------------------

class TestVerdictThresholds:
    @pytest.mark.parametrize("score,expected", [
        (0.0, "WEAK"),
        (1.9, "WEAK"),
        (2.0, "MODERATE"),
        (3.9, "MODERATE"),
        (4.0, "GOOD"),
        (6.9, "GOOD"),
        (7.0, "STRONG"),
        (10.0, "STRONG"),
    ])
    def test_assign_verdict(self, score, expected):
        assert _assign_verdict(score) == expected

    def test_weak_verdict_low_score(self, scorer):
        """enhancement_score < 2.0 → WEAK verdict."""
        assert _assign_verdict(0.0) == "WEAK"
        assert _assign_verdict(1.99) == "WEAK"

    def test_excellent_verdict_requires_high_score(self, scorer):
        """Manually verify that score ≥ 7.0 maps to EXCELLENT."""
        assert _assign_verdict(7.0) == "STRONG"
        assert _assign_verdict(9.5) == "STRONG"


# ---------------------------------------------------------------------------
# 5. QualityReport has all required fields
# ---------------------------------------------------------------------------

class TestQualityReportFields:
    REQUIRED_FIELDS = [
        "detail_score",
        "sharpness_score",
        "noise_score",
        "artifact_score",
        "naturalness_score",
        "color_score",
        "enhancement_score",
        "verdict",
        "notes",
    ]

    def test_all_fields_present(self, scorer):
        before = _random(32, 32)
        after = _random(64, 64)
        report = scorer.score(before, after, scale_factor=2)
        for field in self.REQUIRED_FIELDS:
            assert hasattr(report, field), f"Missing field: {field}"

    def test_scores_in_range(self, scorer):
        before = _random(32, 32)
        after = _random(64, 64)
        report = scorer.score(before, after, scale_factor=2)
        for field in [
            "detail_score", "sharpness_score", "noise_score",
            "artifact_score", "naturalness_score", "color_score",
            "enhancement_score",
        ]:
            val = getattr(report, field)
            assert 0.0 <= val <= 10.0, f"{field}={val} out of [0, 10]"

    def test_verdict_is_valid_string(self, scorer):
        valid_verdicts = {
            "FAILED_FAKE_ENHANCEMENT", "UPSCALE_ONLY", "WEAK", "MODERATE", "GOOD", "STRONG"
        }
        before = _random(32, 32)
        after = _random(64, 64)
        report = scorer.score(before, after, scale_factor=2)
        assert report.verdict in valid_verdicts

    def test_notes_is_list(self, scorer):
        before = _random(32, 32)
        after = _random(64, 64)
        report = scorer.score(before, after, scale_factor=2)
        assert isinstance(report.notes, list)


# ---------------------------------------------------------------------------
# 6. score() returns QualityReport instance
# ---------------------------------------------------------------------------

class TestReturnType:
    def test_returns_quality_report_instance(self, scorer):
        before = _random(32, 32)
        after = _random(64, 64)
        result = scorer.score(before, after, scale_factor=2)
        assert isinstance(result, QualityReport)

    def test_fake_enhancement_returns_quality_report(self, scorer):
        before = _random(64, 64)
        after = _random(64, 64)
        result = scorer.score(before, after, scale_factor=2)
        assert isinstance(result, QualityReport)

    def test_scale1_returns_quality_report(self, scorer):
        before = _random(64, 64)
        after = _random(64, 64)
        result = scorer.score(before, after, scale_factor=1)
        assert isinstance(result, QualityReport)

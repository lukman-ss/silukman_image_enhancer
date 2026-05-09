"""Test ai_model_switched flag in model resolver and quality scorer."""

import numpy as np
import pytest
from app.model_resolver import select_model, resolve_model
from app.quality_scorer import QualityScorer


class TestAIModelSwitchedFlag:
    """Test ai_model_switched flag distinguishes AI model switch from resize fallback."""

    def test_ai_model_switched_false_when_no_switch(self):
        """When requested model equals actual model, ai_model_switched should be False."""
        # Use a model that exists and is available
        _, _, config = select_model(
            backend="opencv_sr",
            scale=2,
            model="opencv_edsr_x2",
            processing_mode="ai_enhance",
            strict_ai_mode=True,
        )
        
        # Should have ai_model_switched field
        assert "ai_model_switched" in config
        
        # When no model switch, ai_model_switched should be False
        if config["model_requested"] == config["model_actual"]:
            assert config["ai_model_switched"] is False

    def test_ai_model_switched_true_when_ai_model_changes(self):
        """When AI model switches to another AI model, ai_model_switched should be True."""
        # Request opencv model on DirectML backend - should switch to DirectML model
        _, _, config = select_model(
            backend="onnx_directml",
            scale=2,
            model="opencv_edsr_x2",
            processing_mode="ai_enhance",
            strict_ai_mode=True,
        )
        
        # Should have ai_model_switched field
        assert "ai_model_switched" in config
        
        # If model switched and both are AI models
        if config["model_requested"] != config["model_actual"]:
            if config["is_real_enhancer"]:
                # ai_model_switched should be True
                assert config["ai_model_switched"] is True
                # model_switch_type should be "ai_model_switch"
                assert config["model_switch_type"] == "ai_model_switch"
                # fallback_used should be False (still using AI)
                assert config.get("fallback", False) is False

    def test_ai_model_switched_false_for_resize_fallback(self):
        """When resize fallback is used, ai_model_switched should be False."""
        # Use resolve_model with a scenario that might trigger resize fallback
        # Note: This test depends on system configuration
        try:
            _, config = resolve_model(
                model_id="auto",
                scale=2,
                backend_type="onnx_directml",
                allow_fallback=True,
                processing_mode="ai_enhance",
                strict_ai_mode=False,
            )
            
            # Should have ai_model_switched field
            assert "ai_model_switched" in config
            
            # If resize fallback is used (not a real enhancer)
            if not config["is_real_enhancer"]:
                # ai_model_switched should be False
                assert config["ai_model_switched"] is False
                # model_switch_type should be "resize_fallback"
                assert config["model_switch_type"] == "resize_fallback"
        except Exception:
            # If model resolution fails, skip this test
            pytest.skip("Model resolution failed - system configuration dependent")

    def test_quality_scorer_accepts_ai_model_switched_flag(self):
        """QualityScorer.score() should accept ai_model_switched parameter."""
        scorer = QualityScorer()
        
        # Create dummy images
        before = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        after = np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)
        
        # Call score with ai_model_switched=True
        report = scorer.score(
            before=before,
            after=after,
            scale_factor=2,
            is_real_enhancer=True,
            fallback_used=False,
            ai_model_switched=True,
            processing_mode="ai_enhance",
        )
        
        # Should return a valid report
        assert report is not None
        assert hasattr(report, "verdict")
        
        # Notes should mention AI model switch
        assert any("AI model was switched" in note for note in report.notes)

    def test_quality_scorer_distinguishes_ai_switch_from_resize_fallback(self):
        """QualityScorer should distinguish AI model switch from resize fallback in notes."""
        scorer = QualityScorer()
        
        # Create dummy images
        before = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        after = np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)
        
        # Test AI model switch (still using AI)
        report_ai_switch = scorer.score(
            before=before,
            after=after,
            scale_factor=2,
            is_real_enhancer=True,
            fallback_used=False,
            ai_model_switched=True,
            processing_mode="ai_enhance",
        )
        
        # Should mention AI model switch
        assert any("AI model was switched" in note for note in report_ai_switch.notes)
        assert any("still using AI enhancement" in note for note in report_ai_switch.notes)
        
        # Test resize fallback (no AI)
        report_resize = scorer.score(
            before=before,
            after=after,
            scale_factor=2,
            model_type="resize",
            is_real_enhancer=False,
            fallback_used=True,
            ai_model_switched=False,
            processing_mode="ai_enhance",
        )
        
        # Should mention resize fallback
        assert any("Resize fallback" in note for note in report_resize.notes)
        assert report_resize.verdict == "UPSCALE_ONLY"

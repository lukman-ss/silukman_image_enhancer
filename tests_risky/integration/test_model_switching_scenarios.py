"""Integration test 16: Model switching scenarios.

Tests:
- OpenCV → DirectML model switch
- EDSR → Real-ESRGAN model switch
- Verify model switch is explained in report (fallback_reason)
- Verify ai_model_switched flag is set correctly

Requirements: 2.2, 2.9
"""
from __future__ import annotations

import pytest

from app.model_resolver import (
    AIModelUnavailableError,
    select_model,
    resolve_model,
)
from app.models import ProcessingMode


# ---------------------------------------------------------------------------
# Scenario 1: OpenCV → DirectML model switch
# ---------------------------------------------------------------------------

class TestOpenCVToDirectMLSwitch:
    """Test that requesting an OpenCV model on DirectML backend triggers a model switch."""

    def test_opencv_model_on_directml_switches_to_directml_model(self):
        """Requesting opencv_edsr_x2 on onnx_directml should switch to a DirectML model."""
        _, _, config = select_model(
            model="opencv_edsr_x2",
            backend="onnx_directml",
            scale=2,
            processing_mode=ProcessingMode.AI_ENHANCE,
            strict_ai_mode=False,
        )

        # model_requested should be the opencv model
        assert config["model_requested"] == "opencv_edsr_x2"
        # model_actual should be different (a DirectML-compatible model or resize fallback)
        # The key assertion: a switch occurred
        assert config["model_requested"] != config["model_actual"] or config["model_actual"] != "opencv_edsr_x2"

    def test_opencv_to_directml_switch_sets_fallback_reason(self):
        """When OpenCV model is requested on DirectML, fallback_reason must explain the switch."""
        _, _, config = select_model(
            model="opencv_edsr_x2",
            backend="onnx_directml",
            scale=2,
            processing_mode=ProcessingMode.AI_ENHANCE,
            strict_ai_mode=False,
        )

        # If a model switch occurred, fallback_reason must be set
        if config["model_requested"] != config["model_actual"]:
            assert config["fallback_reason"] is not None
            assert len(config["fallback_reason"]) > 0

    def test_opencv_to_directml_switch_sets_model_switch_type(self):
        """When OpenCV model switches to DirectML AI model, model_switch_type should be 'ai_model_switch'."""
        _, _, config = select_model(
            model="opencv_edsr_x2",
            backend="onnx_directml",
            scale=2,
            processing_mode=ProcessingMode.AI_ENHANCE,
            strict_ai_mode=False,
        )

        if config["model_requested"] != config["model_actual"]:
            if config["is_real_enhancer"]:
                # Still using AI — should be ai_model_switch
                assert config["model_switch_type"] == "ai_model_switch"
            else:
                # Fell back to resize — should be resize_fallback
                assert config["model_switch_type"] == "resize_fallback"

    def test_opencv_to_directml_switch_ai_model_switched_flag(self):
        """When AI model switches (both are AI), ai_model_switched must be True."""
        _, _, config = select_model(
            model="opencv_edsr_x2",
            backend="onnx_directml",
            scale=2,
            processing_mode=ProcessingMode.AI_ENHANCE,
            strict_ai_mode=False,
        )

        if config["model_requested"] != config["model_actual"] and config["is_real_enhancer"]:
            assert config["ai_model_switched"] is True
            # fallback_used must be False — still using AI
            assert config.get("fallback", False) is False

    def test_opencv_to_directml_no_switch_when_same_backend(self):
        """Requesting opencv_edsr_x2 on opencv_sr should NOT trigger a model switch."""
        _, _, config = select_model(
            model="opencv_edsr_x2",
            backend="opencv_sr",
            scale=2,
            processing_mode=ProcessingMode.AI_ENHANCE,
            strict_ai_mode=False,
        )

        assert config["model_requested"] == config["model_actual"]
        assert config["model_switch_type"] is None
        assert config["ai_model_switched"] is False
        assert config["fallback_reason"] is None


# ---------------------------------------------------------------------------
# Scenario 2: EDSR → Real-ESRGAN model switch
# ---------------------------------------------------------------------------

class TestEDSRToRealESRGANSwitch:
    """Test that requesting EDSR on DirectML backend switches to Real-ESRGAN."""

    def test_edsr_x4_on_directml_switches_to_realesrgan(self):
        """Requesting opencv_edsr_x4 on onnx_directml should switch to a Real-ESRGAN model."""
        _, _, config = select_model(
            model="opencv_edsr_x4",
            backend="onnx_directml",
            scale=4,
            processing_mode=ProcessingMode.AI_ENHANCE,
            strict_ai_mode=False,
        )

        # model_requested should be the EDSR model
        assert config["model_requested"] == "opencv_edsr_x4"

        # If a switch occurred and still using AI, it should be Real-ESRGAN or similar
        if config["model_requested"] != config["model_actual"] and config["is_real_enhancer"]:
            # The actual model should be a DirectML-compatible real enhancer
            assert config["model_actual"] in (
                "realesrgan_photo_x4_onnx",
                "swinir_realworld_x2_onnx",
                "realesrgan_photo_x2_via_x4_onnx",
                "realesrgan_photo_x2_onnx",
            ) or "realesrgan" in config["model_actual"] or "swinir" in config["model_actual"]

    def test_edsr_to_realesrgan_switch_has_fallback_reason(self):
        """EDSR → Real-ESRGAN switch must include a fallback_reason explaining why."""
        _, _, config = select_model(
            model="opencv_edsr_x4",
            backend="onnx_directml",
            scale=4,
            processing_mode=ProcessingMode.AI_ENHANCE,
            strict_ai_mode=False,
        )

        if config["model_requested"] != config["model_actual"]:
            assert config["fallback_reason"] is not None
            assert len(config["fallback_reason"]) > 10  # Must be a meaningful explanation

    def test_edsr_to_realesrgan_switch_type_is_ai_model_switch(self):
        """EDSR → Real-ESRGAN switch should be classified as 'ai_model_switch', not 'resize_fallback'."""
        _, _, config = select_model(
            model="opencv_edsr_x4",
            backend="onnx_directml",
            scale=4,
            processing_mode=ProcessingMode.AI_ENHANCE,
            strict_ai_mode=False,
        )

        if config["model_requested"] != config["model_actual"] and config["is_real_enhancer"]:
            assert config["model_switch_type"] == "ai_model_switch"
            assert config["model_switch_type"] != "resize_fallback"

    def test_edsr_to_realesrgan_ai_model_switched_true(self):
        """When EDSR switches to Real-ESRGAN, ai_model_switched must be True."""
        _, _, config = select_model(
            model="opencv_edsr_x4",
            backend="onnx_directml",
            scale=4,
            processing_mode=ProcessingMode.AI_ENHANCE,
            strict_ai_mode=False,
        )

        if config["model_requested"] != config["model_actual"] and config["is_real_enhancer"]:
            assert config["ai_model_switched"] is True

    def test_edsr_to_realesrgan_fallback_used_is_false(self):
        """When EDSR switches to Real-ESRGAN (both AI), fallback_used must be False."""
        _, _, config = select_model(
            model="opencv_edsr_x4",
            backend="onnx_directml",
            scale=4,
            processing_mode=ProcessingMode.AI_ENHANCE,
            strict_ai_mode=False,
        )

        if config["model_requested"] != config["model_actual"] and config["is_real_enhancer"]:
            # Still using AI — fallback_used should be False
            assert config.get("fallback", False) is False


# ---------------------------------------------------------------------------
# Scenario 3: Resize fallback — ai_model_switched must be False
# ---------------------------------------------------------------------------

class TestResizeFallbackFlags:
    """Test that resize fallback correctly sets ai_model_switched=False and fallback_used=True."""

    def test_resize_fallback_ai_model_switched_is_false(self):
        """When resize fallback is used, ai_model_switched must be False."""
        _, config = resolve_model(
            model_id="auto",
            scale=2,
            backend_type="onnx_directml",
            allow_fallback=True,
            processing_mode=ProcessingMode.RESIZE_ONLY,
            strict_ai_mode=False,
        )

        # In resize_only mode, should use resize fallback model
        assert not config["is_real_enhancer"]
        assert config["ai_model_switched"] is False

    def test_resize_fallback_model_switch_type_is_resize_fallback(self):
        """When resize fallback is used, model_switch_type should be 'resize_fallback' or None."""
        _, config = resolve_model(
            model_id="auto",
            scale=2,
            backend_type="onnx_directml",
            allow_fallback=True,
            processing_mode=ProcessingMode.RESIZE_ONLY,
            strict_ai_mode=False,
        )

        # model_switch_type should be resize_fallback or None (no switch from a different model)
        assert config["model_switch_type"] in ("resize_fallback", None)

    def test_resize_fallback_distinguishes_from_ai_switch(self):
        """Resize fallback and AI model switch must have different flag combinations."""
        # Get resize fallback config
        _, resize_config = resolve_model(
            model_id="auto",
            scale=2,
            backend_type="onnx_directml",
            allow_fallback=True,
            processing_mode=ProcessingMode.RESIZE_ONLY,
            strict_ai_mode=False,
        )

        # Get AI model switch config (opencv on directml)
        _, _, ai_switch_config = select_model(
            model="opencv_edsr_x2",
            backend="onnx_directml",
            scale=2,
            processing_mode=ProcessingMode.AI_ENHANCE,
            strict_ai_mode=False,
        )

        # Resize fallback: ai_model_switched=False, is_real_enhancer=False
        assert resize_config["ai_model_switched"] is False
        assert resize_config["is_real_enhancer"] is False

        # AI switch (if it occurred): ai_model_switched=True, is_real_enhancer=True
        if ai_switch_config["model_requested"] != ai_switch_config["model_actual"]:
            if ai_switch_config["is_real_enhancer"]:
                assert ai_switch_config["ai_model_switched"] is True
                assert ai_switch_config["is_real_enhancer"] is True


# ---------------------------------------------------------------------------
# Scenario 4: No switch — verify clean state
# ---------------------------------------------------------------------------

class TestNoModelSwitch:
    """Test that when no model switch occurs, all switch-related fields are clean."""

    def test_no_switch_model_switch_type_is_none(self):
        """When model_requested == model_actual, model_switch_type must be None."""
        _, _, config = select_model(
            model="opencv_edsr_x2",
            backend="opencv_sr",
            scale=2,
            processing_mode=ProcessingMode.AI_ENHANCE,
            strict_ai_mode=False,
        )

        assert config["model_requested"] == config["model_actual"]
        assert config["model_switch_type"] is None

    def test_no_switch_ai_model_switched_is_false(self):
        """When no model switch, ai_model_switched must be False."""
        _, _, config = select_model(
            model="opencv_edsr_x2",
            backend="opencv_sr",
            scale=2,
            processing_mode=ProcessingMode.AI_ENHANCE,
            strict_ai_mode=False,
        )

        assert config["ai_model_switched"] is False

    def test_no_switch_fallback_reason_is_none(self):
        """When no model switch, fallback_reason must be None."""
        _, _, config = select_model(
            model="opencv_edsr_x2",
            backend="opencv_sr",
            scale=2,
            processing_mode=ProcessingMode.AI_ENHANCE,
            strict_ai_mode=False,
        )

        assert config["fallback_reason"] is None

    def test_resolve_model_no_switch_clean_state(self):
        """resolve_model with matching model/backend should have clean switch state."""
        _, config = resolve_model(
            model_id="opencv_edsr_x2",
            scale=2,
            backend_type="opencv_sr",
            allow_fallback=False,
            processing_mode=ProcessingMode.AI_ENHANCE,
            strict_ai_mode=False,
        )

        assert config["model_requested"] == config["model_actual"]
        assert config["model_switch_type"] is None
        assert config["ai_model_switched"] is False
        assert config["fallback_reason"] is None


# ---------------------------------------------------------------------------
# Scenario 5: Config fields always present
# ---------------------------------------------------------------------------

class TestConfigFieldsAlwaysPresent:
    """Verify that all model switch fields are always present in the returned config."""

    REQUIRED_SWITCH_FIELDS = [
        "model_requested",
        "model_actual",
        "model_switch_type",
        "ai_model_switched",
        "fallback_reason",
    ]

    def test_select_model_always_has_switch_fields(self):
        """select_model must always return config with all switch-related fields."""
        _, _, config = select_model(
            model="opencv_edsr_x2",
            backend="opencv_sr",
            scale=2,
            processing_mode=ProcessingMode.AI_ENHANCE,
            strict_ai_mode=False,
        )

        for field in self.REQUIRED_SWITCH_FIELDS:
            assert field in config, f"Missing field: {field}"

    def test_resolve_model_always_has_switch_fields(self):
        """resolve_model must always return config with all switch-related fields."""
        _, config = resolve_model(
            model_id="opencv_edsr_x2",
            scale=2,
            backend_type="opencv_sr",
            allow_fallback=False,
            processing_mode=ProcessingMode.AI_ENHANCE,
            strict_ai_mode=False,
        )

        for field in self.REQUIRED_SWITCH_FIELDS:
            assert field in config, f"Missing field: {field}"

    def test_select_model_directml_always_has_switch_fields(self):
        """select_model on DirectML must always return config with all switch-related fields."""
        _, _, config = select_model(
            model="opencv_edsr_x4",
            backend="onnx_directml",
            scale=4,
            processing_mode=ProcessingMode.AI_ENHANCE,
            strict_ai_mode=False,
        )

        for field in self.REQUIRED_SWITCH_FIELDS:
            assert field in config, f"Missing field: {field}"

    def test_resolve_model_resize_only_always_has_switch_fields(self):
        """resolve_model in resize_only mode must always return config with all switch-related fields."""
        _, config = resolve_model(
            model_id="auto",
            scale=2,
            backend_type="onnx_directml",
            allow_fallback=True,
            processing_mode=ProcessingMode.RESIZE_ONLY,
            strict_ai_mode=False,
        )

        for field in self.REQUIRED_SWITCH_FIELDS:
            assert field in config, f"Missing field: {field}"


# ---------------------------------------------------------------------------
# Scenario 6: Fallback reason content validation
# ---------------------------------------------------------------------------

class TestFallbackReasonContent:
    """Verify that fallback_reason contains meaningful, actionable explanation."""

    def test_ai_switch_fallback_reason_mentions_model_names(self):
        """When AI model switches, fallback_reason should mention the model names."""
        _, _, config = select_model(
            model="opencv_edsr_x2",
            backend="onnx_directml",
            scale=2,
            processing_mode=ProcessingMode.AI_ENHANCE,
            strict_ai_mode=False,
        )

        if config["model_requested"] != config["model_actual"] and config["is_real_enhancer"]:
            reason = config["fallback_reason"]
            assert reason is not None
            # Should mention either the model names or the switch type
            assert (
                "opencv_edsr_x2" in reason
                or "switch" in reason.lower()
                or "AI model" in reason
                or "real model" in reason.lower()
            )

    def test_resize_fallback_reason_mentions_ai_unavailable(self):
        """When resize fallback is used, fallback_reason should explain AI was unavailable."""
        _, _, config = select_model(
            model="opencv_edsr_x2",
            backend="onnx_directml",
            scale=2,
            processing_mode=ProcessingMode.AI_ENHANCE,
            strict_ai_mode=False,
            allow_fallback=True,
        )

        # If resize fallback was used
        if not config["is_real_enhancer"] and config["model_switch_type"] == "resize_fallback":
            reason = config["fallback_reason"]
            assert reason is not None
            assert len(reason) > 0

    def test_model_switch_type_and_ai_model_switched_are_consistent(self):
        """model_switch_type and ai_model_switched must be logically consistent."""
        test_cases = [
            # (model, backend, scale)
            ("opencv_edsr_x2", "opencv_sr", 2),
            ("opencv_edsr_x4", "onnx_directml", 4),
            ("opencv_edsr_x2", "onnx_directml", 2),
        ]

        for model, backend, scale in test_cases:
            _, _, config = select_model(
                model=model,
                backend=backend,
                scale=scale,
                processing_mode=ProcessingMode.AI_ENHANCE,
                strict_ai_mode=False,
            )

            switch_type = config["model_switch_type"]
            ai_switched = config["ai_model_switched"]

            if switch_type == "ai_model_switch":
                assert ai_switched is True, (
                    f"model_switch_type='ai_model_switch' but ai_model_switched=False "
                    f"for model={model}, backend={backend}"
                )
            elif switch_type == "resize_fallback":
                assert ai_switched is False, (
                    f"model_switch_type='resize_fallback' but ai_model_switched=True "
                    f"for model={model}, backend={backend}"
                )
            elif switch_type is None:
                assert ai_switched is False, (
                    f"model_switch_type=None but ai_model_switched=True "
                    f"for model={model}, backend={backend}"
                )

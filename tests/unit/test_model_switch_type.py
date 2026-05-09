"""Test model_switch_type field in model resolver."""
import pytest
from app.model_resolver import AIModelUnavailableError, select_model, resolve_model
from app.models import ProcessingMode
from app.preset_registry import PresetRegistry


class TestModelSwitchType:
    """Test model_switch_type field distinguishes AI model switch from resize fallback."""

    def test_no_model_switch_when_requested_equals_actual(self):
        """When requested model equals actual model, model_switch_type should be None."""
        # Use a model that exists and is available
        _, _, config = select_model(
            model="opencv_edsr_x2",
            backend="opencv_sr",
            scale=2,
            processing_mode=ProcessingMode.AI_ENHANCE,
            strict_ai_mode=False,
        )
        
        assert config["model_requested"] == config["model_actual"]
        assert config["model_switch_type"] is None
        assert config["fallback_reason"] is None

    def test_ai_model_switch_when_both_are_real_enhancers(self):
        """When model switches but both are AI models, model_switch_type should be 'ai_model_switch'."""
        # Request opencv model on DirectML backend - should switch to DirectML model
        _, _, config = select_model(
            model="opencv_edsr_x4",
            backend="onnx_directml",
            scale=4,
            processing_mode=ProcessingMode.AI_ENHANCE,
            strict_ai_mode=False,
        )
        
        # If a real model is found, it should be marked as ai_model_switch
        if config["model_requested"] != config["model_actual"]:
            if config["is_real_enhancer"]:
                assert config["model_switch_type"] == "ai_model_switch"
                assert config["fallback_reason"] is not None
                assert "AI model" in config["fallback_reason"] or "real model" in config["fallback_reason"]

    def test_resize_fallback_when_no_ai_available(self):
        """Test that model_switch_type is set correctly for resize fallback."""
        # Use resolve_model directly with resize_only mode and DirectML
        # This should select directml_resize_fallback model
        _, config = resolve_model(
            model_id="auto",
            scale=2,
            backend_type="onnx_directml",
            allow_fallback=True,
            processing_mode=ProcessingMode.RESIZE_ONLY,
            strict_ai_mode=False,
        )
        
        # In resize_only mode, should use resize fallback model
        assert config["model_actual"] == "directml_resize_fallback_x2"
        assert not config["is_real_enhancer"]
        # fallback flag should be False in resize_only mode (it's intentional, not a fallback)
        assert config.get("fallback") == False

    def test_resolve_model_includes_model_switch_type(self):
        """resolve_model should also include model_switch_type field."""
        _, config = resolve_model(
            model_id="opencv_edsr_x2",
            scale=2,
            backend_type="opencv_sr",
            allow_fallback=False,
            processing_mode=ProcessingMode.AI_ENHANCE,
            strict_ai_mode=False,
        )
        
        # model_switch_type should be present in config
        assert "model_switch_type" in config
        assert "model_requested" in config
        assert "model_actual" in config

    def test_fallback_reason_provided_when_model_switches(self):
        """When model switches, fallback_reason should explain why."""
        # Try to use opencv model on DirectML - should switch or fallback
        _, _, config = select_model(
            model="opencv_edsr_x2",
            backend="onnx_directml",
            scale=2,
            processing_mode=ProcessingMode.AI_ENHANCE,
            strict_ai_mode=False,
        )
        
        # If model switched, there should be a reason
        if config["model_requested"] != config["model_actual"]:
            assert config["fallback_reason"] is not None
            assert len(config["fallback_reason"]) > 0
            # Reason should mention the switch
            assert "switch" in config["fallback_reason"].lower() or "fallback" in config["fallback_reason"].lower()

    def test_photo_detail_routes_to_detail_model_not_photo_default(self):
        preset = PresetRegistry().get("Photo Detail")

        _, backend, config = select_model(
            preset=preset,
            model=preset.model_id,
            backend="onnx_directml",
            scale=2,
            processing_mode=ProcessingMode.AI_ENHANCE,
            strict_ai_mode=False,
        )

        assert backend == "onnx_directml"
        assert config["model_actual"] in {
            "swinir_realworld_x2_onnx",
            "realesrgan_general_x2_via_x4_onnx",
        }
        assert config["model_actual"] != "realesrgan_photo_x2_via_x4_onnx"
        assert config["model_strategy"] == "real-photo-detail-router"
        assert "model_routing_reason" in config

    def test_anime_clean_blocks_model_fallback_when_anime_model_missing(self, monkeypatch):
        preset = PresetRegistry().get("Anime Clean")
        monkeypatch.setattr("app.model_resolver.model_file_exists", lambda spec: False)

        with pytest.raises(AIModelUnavailableError):
            select_model(
                preset=preset,
                model=preset.model_id,
                backend="onnx_directml",
                scale=2,
                processing_mode=ProcessingMode.AI_ENHANCE,
                strict_ai_mode=False,
            )

    def test_anime_clean_uses_scale_adapter_when_native_x4_model_exists(self, monkeypatch):
        preset = PresetRegistry().get("Anime Clean")

        monkeypatch.setattr("app.model_resolver.model_file_exists", lambda spec: True)

        _, backend, config = select_model(
            preset=preset,
            model=preset.model_id,
            backend="onnx_directml",
            scale=2,
            processing_mode=ProcessingMode.AI_ENHANCE,
            strict_ai_mode=False,
        )

        assert backend == "onnx_directml"
        assert config["model_actual"] == "realesrgan_anime_x4_onnx"
        assert config["model_fallback_used"] is False
        assert config["scale_adapter"]["used"] is True
        assert config["scale_adapter"]["model_native_scale"] == 4
        assert config["scale_adapter"]["requested_scale"] == 2
        assert config["output_scale"] == 2

    def test_balanced_hd_blocks_silent_fallback_when_primary_missing(self, monkeypatch):
        preset = PresetRegistry().get("Balanced HD")

        def fake_exists(spec):
            return spec.id != "swinir_realworld_x2_onnx"

        monkeypatch.setattr("app.model_resolver.model_file_exists", fake_exists)

        with pytest.raises(AIModelUnavailableError, match="requires missing model"):
            select_model(
                preset=preset,
                model=preset.model_id,
                backend="onnx_directml",
                scale=2,
                processing_mode=ProcessingMode.AI_ENHANCE,
                strict_ai_mode=False,
            )

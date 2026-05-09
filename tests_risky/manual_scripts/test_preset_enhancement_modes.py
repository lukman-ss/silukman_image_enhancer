"""Test enhancement mode preset system implementation."""
import pytest
from app.preset_registry import PresetRegistry
from app.models import EnhancementMode, PostProcessingConfig


def test_all_presets_have_post_processing_config():
    """Verify all presets have post_processing_config defined."""
    registry = PresetRegistry()
    presets = registry.list_all()
    
    assert len(presets) > 0, "Registry should have presets"
    
    for preset in presets:
        assert preset.post_processing_config is not None, (
            f"Preset '{preset.name}' missing post_processing_config"
        )
        assert isinstance(preset.post_processing_config, PostProcessingConfig), (
            f"Preset '{preset.name}' has invalid post_processing_config type"
        )


def test_post_processing_config_values_in_range():
    """Verify all post-processing config values are in valid range [0.0, 1.0]."""
    registry = PresetRegistry()
    presets = registry.list_all()
    
    for preset in presets:
        config = preset.post_processing_config
        assert config is not None, f"Preset '{preset.name}' has no config"
        
        # Check all strength values are in valid range
        assert 0.0 <= config.detail_strength <= 1.0, (
            f"Preset '{preset.name}' detail_strength out of range: {config.detail_strength}"
        )
        assert 0.0 <= config.sharpen_strength <= 1.0, (
            f"Preset '{preset.name}' sharpen_strength out of range: {config.sharpen_strength}"
        )
        assert 0.0 <= config.noise_control_strength <= 1.0, (
            f"Preset '{preset.name}' noise_control_strength out of range: {config.noise_control_strength}"
        )
        assert 0.0 <= config.edge_enhancement_strength <= 1.0, (
            f"Preset '{preset.name}' edge_enhancement_strength out of range: {config.edge_enhancement_strength}"
        )


def test_enhancement_mode_specific_presets():
    """Verify mode-specific presets have appropriate configurations."""
    registry = PresetRegistry()
    
    # Text mode should have high sharpening, no noise control
    text_presets = registry.get_for_mode(EnhancementMode.TEXT_UI)
    assert len(text_presets) > 0, "Should have TEXT_UI presets"
    for preset in text_presets:
        config = preset.post_processing_config
        assert config.sharpen_strength >= 0.8, (
            f"Text preset '{preset.name}' should have high sharpening"
        )
        assert config.noise_control_strength <= 0.1, (
            f"Text preset '{preset.name}' should have minimal noise control"
        )
    
    # Anime mode should have minimal sharpening, strong edge enhancement
    anime_presets = registry.get_for_mode(EnhancementMode.ANIME)
    assert len(anime_presets) > 0, "Should have ANIME presets"
    for preset in anime_presets:
        config = preset.post_processing_config
        assert config.sharpen_strength <= 0.4, (
            f"Anime preset '{preset.name}' should have minimal sharpening"
        )
        assert config.edge_enhancement_strength >= 0.6, (
            f"Anime preset '{preset.name}' should have strong edge enhancement"
        )
    
    # Photo mode should have balanced settings
    photo_presets = registry.get_for_mode(EnhancementMode.PHOTO)
    assert len(photo_presets) > 0, "Should have PHOTO presets"
    # Just verify they exist and have valid configs
    for preset in photo_presets:
        assert preset.post_processing_config is not None


def test_specialized_presets_exist():
    """Verify specialized presets mentioned in design doc exist."""
    registry = PresetRegistry()
    
    specialized_presets = [
        "Photo Natural",
        "Photo Detail",
        "Portrait Natural",
        "Strong Detail",
        "Product HD",
        "Anime Clean",
        "Text Safe",
        "Repair + Upscale",
    ]
    
    for preset_name in specialized_presets:
        preset = registry.get(preset_name)
        assert preset is not None, f"Specialized preset '{preset_name}' not found"
        assert preset.post_processing_config is not None, (
            f"Specialized preset '{preset_name}' missing post_processing_config"
        )


def test_preset_registry_get_for_mode():
    """Test that get_for_mode returns correct presets."""
    registry = PresetRegistry()
    
    # Test each enhancement mode
    for mode in EnhancementMode:
        if mode == EnhancementMode.AUTO:
            continue  # AUTO is not assigned to specific presets
        
        presets = registry.get_for_mode(mode)
        # Should have at least one preset for each mode
        if mode in [EnhancementMode.PHOTO, EnhancementMode.TEXT_UI, 
                    EnhancementMode.ANIME, EnhancementMode.COMPRESSED_RECOVERY]:
            assert len(presets) > 0, f"Should have presets for mode {mode.value}"
            
            # Verify all returned presets match the mode
            for preset in presets:
                assert preset.enhancement_mode == mode, (
                    f"Preset '{preset.name}' has wrong mode: "
                    f"expected {mode.value}, got {preset.enhancement_mode.value}"
                )


def test_portrait_natural_preset_configuration():
    """Verify Portrait Natural preset has appropriate settings for portraits."""
    registry = PresetRegistry()
    preset = registry.get("Portrait Natural")
    
    config = preset.post_processing_config
    assert config is not None
    
    # Face-friendly should have gentle sharpening
    assert config.sharpen_strength <= 0.4, "Should have gentle sharpening for faces"
    
    # Face-friendly should have strong noise control for smooth skin
    assert config.noise_control_strength >= 0.5, "Should have strong noise control for skin"
    
    # Face-friendly should have gentle edge enhancement
    assert config.edge_enhancement_strength <= 0.4, "Should have gentle edge enhancement"


def test_strong_detail_preset_configuration():
    """Verify Strong Detail preset has strong enhancement settings."""
    registry = PresetRegistry()
    preset = registry.get("Strong Detail")
    
    config = preset.post_processing_config
    assert config is not None
    
    # Strong detail should have strong detail enhancement
    assert config.detail_strength >= 0.8, "Should have strong detail enhancement"
    
    # Strong detail should have strong sharpening
    assert config.sharpen_strength >= 0.6, "Should have strong sharpening"
    
    # Strong detail should have strong edge enhancement
    assert config.edge_enhancement_strength >= 0.7, "Should have strong edge enhancement"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

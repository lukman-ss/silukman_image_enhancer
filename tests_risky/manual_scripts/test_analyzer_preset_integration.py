"""Test Analyzer integration with enhancement mode presets."""
import numpy as np
import pytest
from app.analyzer import Analyzer
from app.preset_registry import PresetRegistry


@pytest.fixture
def analyzer():
    """Create an Analyzer instance."""
    return Analyzer()


@pytest.fixture
def registry():
    """Create a PresetRegistry instance."""
    return PresetRegistry()


def test_analyzer_recommends_valid_presets(analyzer, registry):
    """Verify Analyzer recommends presets that exist in registry."""
    # Create a simple test image (100x100 RGB)
    test_image = np.random.rand(100, 100, 3).astype(np.float32)
    
    result = analyzer.analyze(test_image)
    
    # Verify recommended preset exists
    preset = registry.get(result.recommended_preset.name)
    assert preset is not None, "Recommended preset should exist in registry"
    
    # Verify preset has post_processing_config
    assert preset.post_processing_config is not None, (
        "Recommended preset should have post_processing_config"
    )


def test_analyzer_text_image_recommendation(analyzer, registry):
    """Verify Analyzer recommends Text Sharp preset for text images."""
    # This test verifies the logic, actual text detection requires cv2
    # We'll test the _select_mode_and_preset method directly
    from app.models import EnhancementMode
    
    mode, preset_name = analyzer._select_mode_and_preset(
        image_type="text",
        has_faces=False,
        has_thin_text=True,
        artifact_level=0.2,
        blur_level=0.3,
        noise_level=0.2,
    )
    
    assert mode == EnhancementMode.TEXT_UI
    assert preset_name == "Text Sharp"
    
    # Verify the preset exists and has appropriate config
    preset = registry.get(preset_name)
    assert preset.post_processing_config.sharpen_strength >= 0.8
    assert preset.post_processing_config.noise_control_strength <= 0.1


def test_analyzer_anime_image_recommendation(analyzer, registry):
    """Verify Analyzer recommends Anime Clean preset for anime images."""
    from app.models import EnhancementMode
    
    mode, preset_name = analyzer._select_mode_and_preset(
        image_type="anime",
        has_faces=False,
        has_thin_text=False,
        artifact_level=0.2,
        blur_level=0.3,
        noise_level=0.2,
    )
    
    assert mode == EnhancementMode.ANIME
    assert preset_name == "Anime Clean"
    
    # Verify the preset exists and has appropriate config
    preset = registry.get(preset_name)
    assert preset.post_processing_config.sharpen_strength <= 0.4
    assert preset.post_processing_config.edge_enhancement_strength >= 0.6


def test_analyzer_compressed_image_recommendation(analyzer, registry):
    """Verify Analyzer recommends Compressed WhatsApp Repair for high artifact images."""
    from app.models import EnhancementMode
    
    mode, preset_name = analyzer._select_mode_and_preset(
        image_type="photo",
        has_faces=False,
        has_thin_text=False,
        artifact_level=0.6,  # High artifact level
        blur_level=0.3,
        noise_level=0.2,
    )
    
    assert mode == EnhancementMode.COMPRESSED_RECOVERY
    assert preset_name == "Compressed WhatsApp Repair"
    
    # Verify the preset exists and has appropriate config
    preset = registry.get(preset_name)
    assert preset.post_processing_config is not None


def test_analyzer_blurry_image_recommendation(analyzer, registry):
    """Verify Analyzer recommends Strong Detail for blurry non-face images."""
    from app.models import EnhancementMode
    
    mode, preset_name = analyzer._select_mode_and_preset(
        image_type="photo",
        has_faces=False,
        has_thin_text=False,
        artifact_level=0.2,
        blur_level=0.7,  # High blur level
        noise_level=0.2,
    )
    
    assert mode == EnhancementMode.PHOTO
    assert preset_name == "Strong Detail"
    
    # Verify the preset exists and has appropriate config
    preset = registry.get(preset_name)
    assert preset.post_processing_config.detail_strength >= 0.7


def test_analyzer_noisy_image_recommendation(analyzer, registry):
    """Verify Analyzer recommends Photo Natural for noisy images."""
    from app.models import EnhancementMode
    
    mode, preset_name = analyzer._select_mode_and_preset(
        image_type="photo",
        has_faces=False,
        has_thin_text=False,
        artifact_level=0.2,
        blur_level=0.3,
        noise_level=0.7,  # High noise level
    )
    
    assert mode == EnhancementMode.PHOTO
    assert preset_name == "Photo Natural"
    
    # Verify the preset exists and has appropriate config
    preset = registry.get(preset_name)
    assert preset.post_processing_config.noise_control_strength >= 0.3


def test_analyzer_default_recommendation(analyzer, registry):
    """Verify Analyzer recommends Photo Detail as default."""
    from app.models import EnhancementMode
    
    mode, preset_name = analyzer._select_mode_and_preset(
        image_type="photo",
        has_faces=False,
        has_thin_text=False,
        artifact_level=0.2,
        blur_level=0.3,
        noise_level=0.3,
    )
    
    assert mode == EnhancementMode.PHOTO
    assert preset_name == "Photo Detail"
    
    # Verify the preset exists
    preset = registry.get(preset_name)
    assert preset.post_processing_config is not None


def test_analyzer_alternative_presets(analyzer):
    """Test get_alternative_presets method."""
    from app.models import AnalysisResult, EnhancementMode
    from app.preset_registry import PresetRegistry
    
    registry = PresetRegistry()
    
    # Create a mock analysis result for a photo with faces
    analysis = AnalysisResult(
        recommended_mode=EnhancementMode.PHOTO,
        recommended_preset=registry.get("Photo Natural"),
        noise_level=0.3,
        blur_level=0.3,
        artifact_level=0.2,
        has_faces=True,
        has_thin_text=False,
        image_type="photo",
    )
    
    alternatives = analyzer.get_alternative_presets(analysis)
    
    # Should recommend face-friendly presets for photos with faces
    assert "Portrait Natural" in alternatives
    
    # Should have multiple alternatives
    assert len(alternatives) > 0


def test_analyzer_alternative_presets_for_compressed(analyzer):
    """Test alternative presets for compressed images."""
    from app.models import AnalysisResult, EnhancementMode
    from app.preset_registry import PresetRegistry
    
    registry = PresetRegistry()
    
    # Create a mock analysis result for compressed image
    analysis = AnalysisResult(
        recommended_mode=EnhancementMode.COMPRESSED_RECOVERY,
        recommended_preset=registry.get("Compressed WhatsApp Repair"),
        noise_level=0.3,
        blur_level=0.3,
        artifact_level=0.6,  # High artifacts
        has_faces=False,
        has_thin_text=False,
        image_type="photo",
    )
    
    alternatives = analyzer.get_alternative_presets(analysis)
    
    # Should recommend compressed recovery presets
    assert any(
        preset in alternatives 
        for preset in ["Compressed Recovery", "Compressed WhatsApp Repair"]
    )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

"""Safe unit tests for Analyzer preset routing."""
from __future__ import annotations

from app.analyzer import Analyzer
from app.models import AnalysisResult, EnhancementMode
from app.preset_registry import PresetRegistry


def test_analyzer_routes_faces_to_portrait_natural():
    mode, preset_name = Analyzer()._select_mode_and_preset(
        image_type="photo",
        has_faces=True,
        has_thin_text=False,
        artifact_level=0.1,
        blur_level=0.2,
        noise_level=0.2,
    )

    assert mode == EnhancementMode.PHOTO
    assert preset_name == "Portrait Natural"


def test_analyzer_routes_damaged_faces_to_portrait_hd():
    mode, preset_name = Analyzer()._select_mode_and_preset(
        image_type="photo",
        has_faces=True,
        has_thin_text=False,
        artifact_level=0.35,
        blur_level=0.2,
        noise_level=0.2,
    )

    assert mode == EnhancementMode.PHOTO
    assert preset_name == "Portrait HD"


def test_analyzer_routes_compressed_photo_to_existing_repair_preset():
    mode, preset_name = Analyzer()._select_mode_and_preset(
        image_type="photo",
        has_faces=False,
        has_thin_text=False,
        artifact_level=0.7,
        blur_level=0.2,
        noise_level=0.2,
    )

    assert mode == EnhancementMode.COMPRESSED_RECOVERY
    assert preset_name == "Compressed WhatsApp Repair"
    assert PresetRegistry().get(preset_name).name == preset_name


def test_analyzer_routes_blurry_non_face_photo_to_strong_detail():
    mode, preset_name = Analyzer()._select_mode_and_preset(
        image_type="photo",
        has_faces=False,
        has_thin_text=False,
        artifact_level=0.1,
        blur_level=0.8,
        noise_level=0.2,
    )

    assert mode == EnhancementMode.PHOTO
    assert preset_name == "Strong Detail"


def test_alternative_presets_only_returns_registered_names():
    registry = PresetRegistry()
    analysis = AnalysisResult(
        recommended_mode=EnhancementMode.PHOTO,
        recommended_preset=registry.get("Photo Detail"),
        noise_level=0.2,
        blur_level=0.5,
        artifact_level=0.5,
        has_faces=True,
        has_thin_text=False,
        image_type="photo",
    )

    alternatives = Analyzer().get_alternative_presets(analysis)

    assert alternatives
    for name in alternatives:
        assert registry.get(name).name == name

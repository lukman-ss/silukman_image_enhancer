"""Unit tests for lightweight enhance.py CLI helpers."""
from __future__ import annotations

from types import SimpleNamespace

from app.models import EnhancementMode
from app.preset_registry import PresetRegistry
from enhance import _image_type_for_selection, _is_auto_preset_name


def test_is_auto_preset_name_accepts_router_aliases():
    assert _is_auto_preset_name("auto")
    assert _is_auto_preset_name("auto-router")
    assert _is_auto_preset_name("analyze")


def test_image_type_for_selection_uses_analysis_when_available():
    preset = PresetRegistry().get("Photo Detail")
    analysis = SimpleNamespace(image_type="anime")

    assert _image_type_for_selection(preset, analysis) == "anime"


def test_image_type_for_selection_maps_anime_preset():
    preset = PresetRegistry().get("Anime Clean")

    assert preset.enhancement_mode == EnhancementMode.ANIME
    assert _image_type_for_selection(preset, None) == "anime"


def test_image_type_for_selection_maps_text_preset():
    preset = PresetRegistry().get("Text Safe")

    assert preset.enhancement_mode == EnhancementMode.TEXT_UI
    assert _image_type_for_selection(preset, None) == "text"

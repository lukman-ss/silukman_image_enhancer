"""Tests for content-aware preset blocking."""
from __future__ import annotations

import pytest

from app.preset_compatibility import (
    IncompatiblePresetError,
    normalize_image_type,
    validate_preset_compatibility,
)


def test_normalize_photo_with_faces_to_portrait():
    assert normalize_image_type("photo", has_faces=True) == "portrait"


def test_normalize_photo_without_faces_to_general_photo():
    assert normalize_image_type("photo", has_faces=False) == "general_photo"


def test_anime_clean_blocks_real_photo():
    with pytest.raises(IncompatiblePresetError, match="Anime Clean"):
        validate_preset_compatibility("Anime Clean", "photo", has_faces=True)


def test_product_detail_blocks_portrait():
    with pytest.raises(IncompatiblePresetError, match="Product Detail"):
        validate_preset_compatibility("Product Detail", "photo", has_faces=True)


def test_photo_detail_allows_portrait():
    validate_preset_compatibility("Photo Detail", "photo", has_faces=True)


def test_anime_clean_allows_anime():
    validate_preset_compatibility("Anime Clean", "anime", has_faces=False)

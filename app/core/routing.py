"""Content-aware preset routing helpers."""
from __future__ import annotations

from app.preset_compatibility import normalize_image_type


_PORTRAIT_TYPES = {"portrait", "selfie", "group_photo"}
_OBJECT_TYPES = {"product", "object", "building", "texture"}
_ANIME_TYPES = {"anime", "cartoon", "illustration", "digital_art"}
_TEXT_TYPES = {"document", "text", "screenshot", "logo"}
_UNSAFE_PORTRAIT_PRESETS = {
    "Fast Upscale",
    "Natural Photo",
    "Strong Detail",
    "Product HD",
    "Building / Texture HD",
    "Repair + Upscale",
    "Product Detail",
    "Anime Clean",
    "Text Sharp",
    "Text Safe",
    "Text/Object Sharp",
    "Photo Natural",
    "Compressed Recovery",
    "Compressed WhatsApp Repair",
    "Old Photo Gentle",
    "Transparent Asset",
}


def choose_preset_for_image(
    image_type: str,
    requested_preset: str | None = None,
    *,
    has_faces: bool = False,
) -> str:
    """Choose a safe preset name for the detected content type."""
    detected = normalize_image_type(image_type, has_faces=has_faces)
    requested = requested_preset or None

    if detected in _PORTRAIT_TYPES:
        if requested in _UNSAFE_PORTRAIT_PRESETS:
            return "Portrait Natural"
        return requested or "Portrait Natural"

    if detected in _OBJECT_TYPES:
        return requested or "Strong Detail"

    if detected in _ANIME_TYPES:
        return "Anime Clean"

    if detected in _TEXT_TYPES:
        return "Text Sharp"

    return requested or "Photo Detail"

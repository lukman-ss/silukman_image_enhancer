"""Image type detection module for preset mode routing."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Image type taxonomy (consistent with preset_compatibility.py)
# ---------------------------------------------------------------------------

REAL_PHOTO_TYPES: frozenset[str] = frozenset({
    "portrait", "selfie", "group_photo", "real_photo", "general_photo",
    "landscape", "object", "product", "building", "texture",
})

ANIME_TYPES: frozenset[str] = frozenset({
    "anime", "cartoon", "illustration", "digital_art",
})

TEXT_TYPES: frozenset[str] = frozenset({
    "text", "document", "screenshot", "logo",
})


@dataclass
class ImageTypeResult:
    """Result of image type detection."""
    image_type: str
    is_real_photo: bool
    has_face: bool
    has_text: bool
    is_anime: bool
    is_document: bool
    confidence: float  # 0.0 - 1.0


class ImageTypeDetector:
    """Detects image type and returns metadata for routing decisions."""

    def detect(self, image_type: str, *, has_faces: bool = False) -> ImageTypeResult:
        """
        Detect image type and return metadata.

        Args:
            image_type: Raw image type string (e.g., "portrait", "anime", "photo")
            has_faces: Whether the image contains faces (from FaceDetector)

        Returns:
            ImageTypeResult with classification metadata
        """
        # Normalize the image type using the same logic as preset_compatibility.py
        normalized = self._normalize(image_type, has_faces=has_faces)

        is_real_photo = normalized in REAL_PHOTO_TYPES
        is_anime = normalized in ANIME_TYPES
        is_document = normalized in TEXT_TYPES
        has_text = normalized in TEXT_TYPES

        # Confidence: higher for well-known types, lower for generic
        confidence = self._estimate_confidence(normalized, image_type)

        return ImageTypeResult(
            image_type=normalized,
            is_real_photo=is_real_photo,
            has_face=has_faces,
            has_text=has_text,
            is_anime=is_anime,
            is_document=is_document,
            confidence=confidence,
        )

    def _normalize(self, image_type: str, *, has_faces: bool = False) -> str:
        """Normalize image type string to taxonomy."""
        normalized = (image_type or "general_photo").strip().lower().replace("-", "_").replace(" ", "_")

        if normalized in ANIME_TYPES:
            return normalized
        if normalized in TEXT_TYPES:
            return normalized
        if normalized in {"portrait", "selfie", "group_photo"}:
            return normalized
        if normalized in {"photo", "real_photo", "general_photo"}:
            return "portrait" if has_faces else "general_photo"
        if normalized in REAL_PHOTO_TYPES:
            return normalized
        # Unknown type — default to general_photo
        return "general_photo"

    def _estimate_confidence(self, normalized: str, original: str) -> float:
        """Estimate confidence based on how specific the type is."""
        # Specific types get high confidence
        specific_types = {"portrait", "selfie", "group_photo", "anime", "cartoon",
                          "illustration", "digital_art", "text", "document", "screenshot",
                          "logo", "landscape", "product", "building", "texture"}
        if normalized in specific_types:
            return 0.9
        # Generic types get medium confidence
        if normalized in {"general_photo", "real_photo"}:
            return 0.7
        # Unknown/fallback gets low confidence
        return 0.5

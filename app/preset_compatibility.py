"""Preset compatibility rules for blocking wrong content/preset pairings."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path


class IncompatiblePresetError(ValueError):
    """Raised when a preset is unsafe or misleading for the detected image type."""


@lru_cache(maxsize=1)
def load_preset_compatibility() -> dict[str, dict[str, list[str]]]:
    path = Path(__file__).resolve().parent / "config" / "preset_compatibility.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    rules: dict[str, dict[str, list[str]]] = {}
    for preset_name, rule in data.items():
        if not isinstance(rule, dict):
            continue
        rules[str(preset_name)] = {
            "allowed_image_types": [str(item) for item in rule.get("allowed_image_types") or []],
            "blocked_image_types": [str(item) for item in rule.get("blocked_image_types") or []],
            "blocked_enhancement_modes": [str(item) for item in rule.get("blocked_enhancement_modes") or []],
        }
    return rules


def normalize_image_type(image_type: str, *, has_faces: bool = False) -> str:
    """Map analyzer output to the richer compatibility taxonomy."""
    normalized = (image_type or "photo").strip().lower().replace("-", "_").replace(" ", "_")
    if normalized in {"anime", "cartoon", "illustration", "digital_art"}:
        return normalized
    if normalized in {"text", "document", "screenshot", "logo"}:
        return normalized
    if normalized in {"portrait", "selfie", "group_photo"}:
        return normalized
    if normalized in {"photo", "real_photo", "general_photo"}:
        return "portrait" if has_faces else "general_photo"
    return normalized or "general_photo"


def is_real_photo_type(image_type: str) -> bool:
    return image_type in {
        "portrait",
        "selfie",
        "group_photo",
        "real_photo",
        "general_photo",
        "photo",
        "landscape",
        "object",
        "product",
        "building",
        "texture",
    }


def validate_preset_compatibility(
    preset_name: str,
    image_type: str,
    *,
    has_faces: bool = False,
    force: bool = False,
) -> None:
    """Raise when a preset should not be used for a detected image type."""
    if force:
        return

    detected = normalize_image_type(image_type, has_faces=has_faces)
    rules = load_preset_compatibility()
    rule = rules.get(preset_name)
    if rule is None:
        return

    blocked = set(rule.get("blocked_image_types") or [])
    allowed = set(rule.get("allowed_image_types") or [])

    blocked_aliases = {detected}
    if is_real_photo_type(detected):
        blocked_aliases.update({"real_photo", "photo"})

    if blocked_aliases & blocked:
        raise IncompatiblePresetError(_message_for_block(preset_name, detected))

    if allowed and detected not in allowed:
        raise IncompatiblePresetError(_message_for_block(preset_name, detected))


def _message_for_block(preset_name: str, image_type: str) -> str:
    if preset_name == "Anime Clean":
        return (
            "Anime Clean is only for anime, cartoon, illustration, or digital art. "
            f"Detected image type: {image_type}."
        )
    if preset_name in {"Product HD", "Product Detail"} and image_type in {"portrait", "selfie", "group_photo"}:
        return (
            f"{preset_name} is blocked for portraits because it can over-sharpen faces. "
            "Use Portrait Natural or Portrait HD instead."
        )
    if preset_name in {"Text Sharp", "Text Safe", "Text/Object Sharp"}:
        return (
            f"{preset_name} is only for text, documents, screenshots, or logos. "
            f"Detected image type: {image_type}."
        )
    return f"Preset '{preset_name}' is not compatible with detected image type '{image_type}'."

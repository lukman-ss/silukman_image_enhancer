"""Enhancement mode resolver — maps (image_type, preset_name) to the correct enhancement mode."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from app.core.image_type_detector import REAL_PHOTO_TYPES, ANIME_TYPES, TEXT_TYPES


@dataclass
class ModeResolutionResult:
    """Result of enhancement mode resolution."""
    resolved_mode: str
    override_applied: bool
    override_reason: Optional[str]
    original_mode: str


class IncompatibleModeError(ValueError):
    """Raised when a mode is incompatible with the image type and strict_mode=True."""


class EnhancementModeResolver:
    """
    Resolves the correct enhancement mode for a given (image_type, preset_name) combination.

    Hard rule: preset "High Quality" + real_photo_types → resolved_mode = "photo" (NEVER "anime")
    General mapping: real_photo_types → "photo", anime_types → "anime", text_types → "text_ui"
    """

    # Hard rules: (preset_name, image_type_category) → forced_mode
    # These override any requested_mode
    _HARD_RULES: dict[tuple[str, str], str] = {
        # High Quality preset must NEVER use anime mode on real photos
        ("High Quality", "real_photo"): "photo",
    }

    # General mode mapping by image type category
    _CATEGORY_MODE_MAP: dict[str, str] = {
        "real_photo": "photo",
        "anime": "anime",
        "text": "text_ui",
    }

    def resolve(
        self,
        image_type: str,
        preset_name: str,
        requested_mode: str,
        *,
        auto_correct: bool = True,
        strict_mode: bool = False,
    ) -> ModeResolutionResult:
        """
        Resolve the correct enhancement mode.

        Args:
            image_type: Detected image type (e.g., "portrait", "anime")
            preset_name: Name of the preset (e.g., "High Quality")
            requested_mode: The mode requested by the preset (e.g., "anime", "photo")
            auto_correct: If True, auto-correct incompatible modes (default: True)
            strict_mode: If True, raise IncompatibleModeError instead of auto-correcting

        Returns:
            ModeResolutionResult with resolved_mode, override_applied, override_reason, original_mode

        Raises:
            IncompatibleModeError: If strict_mode=True and mode is incompatible
        """
        category = self._get_category(image_type)

        # Check hard rules first
        hard_rule_key = (preset_name, category)
        if hard_rule_key in self._HARD_RULES:
            forced_mode = self._HARD_RULES[hard_rule_key]
            if requested_mode != forced_mode:
                reason = (
                    f"Hard rule: preset '{preset_name}' with image_type '{image_type}' "
                    f"(category: {category}) must use mode '{forced_mode}', "
                    f"not '{requested_mode}'."
                )
                if strict_mode:
                    raise IncompatibleModeError(reason)
                return ModeResolutionResult(
                    resolved_mode=forced_mode,
                    override_applied=True,
                    override_reason=reason,
                    original_mode=requested_mode,
                )
            # Hard rule matches requested mode — no override needed
            return ModeResolutionResult(
                resolved_mode=requested_mode,
                override_applied=False,
                override_reason=None,
                original_mode=requested_mode,
            )

        # Check general category mapping
        expected_mode = self._CATEGORY_MODE_MAP.get(category)
        if expected_mode is not None and requested_mode != expected_mode:
            reason = (
                f"Image type '{image_type}' (category: {category}) "
                f"should use mode '{expected_mode}', not '{requested_mode}'."
            )
            if strict_mode:
                raise IncompatibleModeError(reason)
            if auto_correct:
                return ModeResolutionResult(
                    resolved_mode=expected_mode,
                    override_applied=True,
                    override_reason=reason,
                    original_mode=requested_mode,
                )

        # No override needed
        return ModeResolutionResult(
            resolved_mode=requested_mode,
            override_applied=False,
            override_reason=None,
            original_mode=requested_mode,
        )

    def _get_category(self, image_type: str) -> str:
        """Map image_type to a broad category for rule matching."""
        normalized = (image_type or "").strip().lower()
        if normalized in REAL_PHOTO_TYPES:
            return "real_photo"
        if normalized in ANIME_TYPES:
            return "anime"
        if normalized in TEXT_TYPES:
            return "text"
        return "unknown"

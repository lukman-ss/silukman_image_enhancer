"""Preset validator — validates (preset, image_type, enhancement_mode) combinations."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from app.preset_compatibility import load_preset_compatibility
from app.core.enhancement_mode_resolver import EnhancementModeResolver, IncompatibleModeError


@dataclass
class ValidationResult:
    """Result of preset validation."""
    is_valid: bool
    corrected_mode: Optional[str]
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


class PresetValidator:
    """
    Validates (preset_name, image_type, enhancement_mode) combinations.

    Uses preset_compatibility.json rules and EnhancementModeResolver for auto-correction.
    """

    def __init__(self) -> None:
        self._resolver = EnhancementModeResolver()

    def validate(
        self,
        preset_name: str,
        image_type: str,
        enhancement_mode: str,
        *,
        auto_correct: bool = True,
        strict_mode: bool = False,
    ) -> ValidationResult:
        """
        Validate a (preset_name, image_type, enhancement_mode) combination.

        Args:
            preset_name: Name of the preset (e.g., "High Quality")
            image_type: Detected image type (e.g., "portrait")
            enhancement_mode: Requested enhancement mode (e.g., "anime")
            auto_correct: If True, auto-correct incompatible modes (default: True)
            strict_mode: If True, return is_valid=False without correction

        Returns:
            ValidationResult with is_valid, corrected_mode, warnings, errors
        """
        warnings: list[str] = []
        errors: list[str] = []

        # Check blocked_enhancement_modes from config
        rules = load_preset_compatibility()
        rule = rules.get(preset_name, {})
        blocked_modes = rule.get("blocked_enhancement_modes", [])

        if enhancement_mode in blocked_modes:
            # Mode is explicitly blocked for this preset
            try:
                resolution = self._resolver.resolve(
                    image_type=image_type,
                    preset_name=preset_name,
                    requested_mode=enhancement_mode,
                    auto_correct=auto_correct,
                    strict_mode=strict_mode,
                )
            except IncompatibleModeError as exc:
                errors.append(str(exc))
                return ValidationResult(
                    is_valid=False,
                    corrected_mode=None,
                    warnings=warnings,
                    errors=errors,
                )

            if resolution.override_applied:
                warning_msg = (
                    f"Enhancement mode '{enhancement_mode}' is blocked for preset "
                    f"'{preset_name}' with image type '{image_type}'. "
                    f"Auto-corrected to '{resolution.resolved_mode}'."
                )
                warnings.append(warning_msg)
                return ValidationResult(
                    is_valid=True,
                    corrected_mode=resolution.resolved_mode,
                    warnings=warnings,
                    errors=errors,
                )

        # Use resolver for general mode compatibility check
        try:
            resolution = self._resolver.resolve(
                image_type=image_type,
                preset_name=preset_name,
                requested_mode=enhancement_mode,
                auto_correct=auto_correct,
                strict_mode=strict_mode,
            )
        except IncompatibleModeError as exc:
            errors.append(str(exc))
            return ValidationResult(
                is_valid=False,
                corrected_mode=None,
                warnings=warnings,
                errors=errors,
            )

        if resolution.override_applied:
            warnings.append(
                f"Enhancement mode '{enhancement_mode}' is incompatible with "
                f"image type '{image_type}'. "
                f"Auto-corrected to '{resolution.resolved_mode}'."
            )
            return ValidationResult(
                is_valid=True,
                corrected_mode=resolution.resolved_mode,
                warnings=warnings,
                errors=errors,
            )

        # All good — mode is compatible
        return ValidationResult(
            is_valid=True,
            corrected_mode=None,
            warnings=warnings,
            errors=errors,
        )

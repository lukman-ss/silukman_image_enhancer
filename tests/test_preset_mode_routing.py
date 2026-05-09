"""
Bug condition exploration tests for preset mode routing fix.

Property 1: Bug Condition — Real Photo Gets Anime Mode (High Quality Preset)
These tests MUST FAIL on unfixed code. Failure confirms the bug exists.

**Validates: Requirements 1.1, 1.3, 1.4, 1.5, 1.6, 1.7, 1.10**
"""
from __future__ import annotations

import sys
import os

# Ensure workspace root is on sys.path so `app` is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from hypothesis import given, settings
import hypothesis.strategies as st

# ---------------------------------------------------------------------------
# Image type taxonomy (from design.md and preset_compatibility.py)
# ---------------------------------------------------------------------------

real_photo_types = ["portrait", "selfie", "group_photo", "real_photo", "general_photo"]
anime_types = ["anime", "cartoon", "illustration", "digital_art"]


# ---------------------------------------------------------------------------
# Test 1 — Bug Condition: Real Photo Gets Anime Mode (High Quality Preset)
#
# Property 1: For any image_type IN real_photo_types, requesting preset
# "High Quality" MUST resolve enhancement_mode to "photo" — NEVER "anime".
#
# This test MUST FAIL on unfixed code because EnhancementModeResolver does
# not exist yet. Failure confirms the bug exists.
#
# **Validates: Requirements 1.1, 1.4, 1.5**
# ---------------------------------------------------------------------------

try:
    from app.core.enhancement_mode_resolver import EnhancementModeResolver  # type: ignore
    _resolver_available = True
except (ImportError, ModuleNotFoundError):
    _resolver_available = False


@given(st.sampled_from(real_photo_types))
@settings(max_examples=50)
def test_real_photo_high_quality_never_gets_anime_mode(image_type: str) -> None:
    """
    Property 1 (Bug Condition): For any real photo type, preset "High Quality"
    must resolve to enhancement_mode == "photo", never "anime".

    This test MUST FAIL on unfixed code — failure confirms the bug exists.

    **Validates: Requirements 1.1, 1.4, 1.5**
    """
    if not _resolver_available:
        pytest.fail(
            f"EnhancementModeResolver not found at app/core/enhancement_mode_resolver.py. "
            f"Bug confirmed: no resolver exists to prevent anime mode for real photos. "
            f"Counterexample: image_type='{image_type}' + preset='High Quality' "
            f"→ enhancement_mode stays 'anime' instead of 'photo'."
        )

    resolver = EnhancementModeResolver()
    result = resolver.resolve(
        image_type=image_type,
        preset_name="High Quality",
        requested_mode="anime",
    )

    assert result.resolved_mode == "photo", (
        f"Bug confirmed: image_type='{image_type}' + preset='High Quality' "
        f"→ resolved_mode='{result.resolved_mode}' instead of 'photo'. "
        f"Real photos must NEVER get anime mode with High Quality preset."
    )
    assert result.resolved_mode != "anime", (
        f"Bug confirmed: image_type='{image_type}' + preset='High Quality' "
        f"→ resolved_mode='anime'. This is the exact bug condition."
    )


# ---------------------------------------------------------------------------
# Test 2 — Anti-Plastic Guard: QualityReport with face_naturalness=6.30 and
# skin_texture_loss=6.62 must produce verdict AI_FACE_TOO_PLASTIC.
#
# This test MUST FAIL on unfixed code because:
#   (a) QualityReport doesn't have face_naturalness or skin_texture_loss fields
#   (b) The verdict AI_FACE_TOO_PLASTIC doesn't exist yet
#
# **Validates: Requirements 1.3, 1.6, 1.7**
# ---------------------------------------------------------------------------

def test_anti_plastic_guard_produces_correct_verdict() -> None:
    """
    Anti-Plastic Guard: QualityReport with face_naturalness=6.30 and
    skin_texture_loss=6.62 must produce verdict AI_FACE_TOO_PLASTIC.

    This test MUST FAIL on unfixed code — failure confirms the bug exists.

    Evidence from bug report:
      face_naturalness_score: 6.30  (below threshold 7.5)
      skin_texture_loss_score: 6.62 (above threshold 5.5)

    **Validates: Requirements 1.3, 1.6, 1.7**
    """
    from app.models import QualityReport

    # Attempt to create QualityReport with the new fields.
    # This will fail if the fields don't exist yet.
    try:
        report = QualityReport(
            detail_score=0.0,
            sharpness_score=0.0,
            noise_score=5.0,
            artifact_score=5.0,
            naturalness_score=5.0,
            color_score=5.0,
            enhancement_score=0.0,
            verdict="WEAK",
            face_naturalness=6.30,
            skin_texture_loss=6.62,
        )
    except TypeError as exc:
        pytest.fail(
            f"Bug confirmed: QualityReport does not have 'face_naturalness' or "
            f"'skin_texture_loss' fields yet. "
            f"Counterexample: face_naturalness=6.30, skin_texture_loss=6.62 "
            f"cannot be stored in report. Error: {exc}"
        )

    # Now verify the verdict logic produces AI_FACE_TOO_PLASTIC.
    # This requires the anti-plastic guard to exist in quality_scorer.
    from app.quality_scorer import _assign_gated_verdict

    verdict = _assign_gated_verdict(
        enhancement_score=0.0,
        detail_score=0.0,
        sharpness_score=0.0,
        scale_factor=1,
        is_real_enhancer=True,
        fallback_used=False,
        face_naturalness=6.30,
        skin_texture_loss=6.62,
    )

    assert verdict == "AI_FACE_TOO_PLASTIC", (
        f"Bug confirmed: face_naturalness=6.30 (< 7.5) and skin_texture_loss=6.62 (> 5.5) "
        f"should produce verdict 'AI_FACE_TOO_PLASTIC', but got '{verdict}'. "
        f"The anti-plastic face guard does not exist yet."
    )


# ---------------------------------------------------------------------------
# Test 3 — Report Fields: QualityReport must include detected_image_type
# and mode_override_applied fields.
#
# This test MUST FAIL on unfixed code because these fields don't exist yet
# in app/models.py.
#
# **Validates: Requirements 1.10**
# ---------------------------------------------------------------------------

def test_quality_report_has_required_routing_fields() -> None:
    """
    Report Fields: QualityReport must include detected_image_type and
    mode_override_applied fields for full diagnostic visibility.

    This test MUST FAIL on unfixed code — failure confirms the bug exists.

    **Validates: Requirements 1.10**
    """
    from app.models import QualityReport
    import dataclasses

    report_fields = {f.name for f in dataclasses.fields(QualityReport)}

    missing_fields = []

    if "detected_image_type" not in report_fields:
        missing_fields.append("detected_image_type")

    if "mode_override_applied" not in report_fields:
        missing_fields.append("mode_override_applied")

    assert not missing_fields, (
        f"Bug confirmed: QualityReport is missing required routing fields: "
        f"{missing_fields}. "
        f"These fields are needed to surface mode mismatch in the report. "
        f"Current fields: {sorted(report_fields)}"
    )

    # Also verify the fields can be set with expected types
    try:
        report = QualityReport(
            detail_score=5.0,
            sharpness_score=5.0,
            noise_score=5.0,
            artifact_score=5.0,
            naturalness_score=5.0,
            color_score=5.0,
            enhancement_score=5.0,
            verdict="GOOD",
            detected_image_type="portrait",
            mode_override_applied=True,
        )
    except TypeError as exc:
        pytest.fail(
            f"Bug confirmed: QualityReport fields 'detected_image_type' and/or "
            f"'mode_override_applied' cannot be set. Error: {exc}"
        )

    assert report.detected_image_type == "portrait", (
        f"detected_image_type field should store 'portrait', got '{report.detected_image_type}'"
    )
    assert report.mode_override_applied is True, (
        f"mode_override_applied field should store True, got '{report.mode_override_applied}'"
    )


# ===========================================================================
# PRESERVATION TESTS (Task 2)
#
# These tests observe BASELINE behavior on UNFIXED code.
# They MUST PASS on unfixed code — they establish what must be preserved
# after the fix is applied.
#
# **Validates: Requirements 3.1, 3.2, 3.3, 3.5**
# ===========================================================================

import numpy as np
from app.preset_registry import PresetRegistry
from app.models import EnhancementMode, ProcessingMode
from app.preset_compatibility import validate_preset_compatibility
from app.quality_scorer import QualityScorer


# ---------------------------------------------------------------------------
# Preservation Test 1 — Anime images keep anime mode
#
# Baseline: PresetRegistry already stores EnhancementMode.ANIME for anime
# presets. validate_preset_compatibility("Anime Clean", "anime") does NOT
# raise. This must remain true after the fix.
#
# **Validates: Requirements 3.1, 3.2**
# ---------------------------------------------------------------------------

@given(st.sampled_from(anime_types))
@settings(max_examples=20)
def test_preservation_anime_images_keep_anime_mode(image_type: str) -> None:
    """
    Preservation Test 1: Anime images keep anime mode.

    For all image_type IN anime_types, the preset registry returns
    EnhancementMode.ANIME for the "Anime Clean" preset, and
    validate_preset_compatibility does NOT raise an error.

    This MUST PASS on unfixed code — it is the baseline to preserve.

    **Validates: Requirements 3.1, 3.2**
    """
    registry = PresetRegistry()
    preset = registry.get("Anime Clean")

    # The preset registry must already have the correct mode for anime presets
    assert preset.enhancement_mode == EnhancementMode.ANIME, (
        f"Anime Clean preset must have enhancement_mode=ANIME, "
        f"got {preset.enhancement_mode!r}"
    )

    # validate_preset_compatibility must NOT raise for anime image types
    # with the Anime Clean preset (anime is in its allowed_image_types)
    try:
        validate_preset_compatibility("Anime Clean", image_type)
    except Exception as exc:
        pytest.fail(
            f"validate_preset_compatibility('Anime Clean', '{image_type}') "
            f"raised unexpectedly: {exc}. "
            f"Anime images must remain compatible with Anime Clean preset."
        )


# ---------------------------------------------------------------------------
# Preservation Test 2 — Real photos already using photo mode are not changed
#
# Baseline: Portrait HD, Portrait Natural, and Natural Photo presets already
# have EnhancementMode.PHOTO. The fix must not alter these.
#
# **Validates: Requirements 3.3**
# ---------------------------------------------------------------------------

def test_preservation_real_photo_presets_already_have_photo_mode() -> None:
    """
    Preservation Test 2: Real photos already using photo mode are not changed.

    Portrait HD, Portrait Natural, and Natural Photo presets already have
    enhancement_mode=PHOTO. These must not be changed by the fix.

    This MUST PASS on unfixed code — it is the baseline to preserve.

    **Validates: Requirements 3.3**
    """
    registry = PresetRegistry()

    portrait_hd = registry.get("Portrait HD")
    assert portrait_hd.enhancement_mode == EnhancementMode.PHOTO, (
        f"Portrait HD must have enhancement_mode=PHOTO, "
        f"got {portrait_hd.enhancement_mode!r}"
    )

    portrait_natural = registry.get("Portrait Natural")
    assert portrait_natural.enhancement_mode == EnhancementMode.PHOTO, (
        f"Portrait Natural must have enhancement_mode=PHOTO, "
        f"got {portrait_natural.enhancement_mode!r}"
    )

    natural_photo = registry.get("Natural Photo")
    assert natural_photo.enhancement_mode == EnhancementMode.PHOTO, (
        f"Natural Photo must have enhancement_mode=PHOTO, "
        f"got {natural_photo.enhancement_mode!r}"
    )


# ---------------------------------------------------------------------------
# Preservation Test 3 — Presets other than "High Quality" are unaffected
#
# Baseline: All listed presets return valid Preset objects with the expected
# enhancement_mode. The fix must not alter any of these.
#
# **Validates: Requirements 3.2**
# ---------------------------------------------------------------------------

# Expected modes for each preset in the "other_presets" list
_EXPECTED_MODES: dict[str, EnhancementMode] = {
    "Natural Photo":    EnhancementMode.PHOTO,
    "Balanced HD":      EnhancementMode.PHOTO,
    "Portrait HD":      EnhancementMode.PHOTO,
    "Portrait Natural": EnhancementMode.PHOTO,
    "Anime Clean":      EnhancementMode.ANIME,
    "Text Safe":        EnhancementMode.TEXT_UI,
    "Photo Detail":     EnhancementMode.PHOTO,
}

other_presets = list(_EXPECTED_MODES.keys())


@given(st.sampled_from(other_presets))
@settings(max_examples=len(other_presets))
def test_preservation_other_presets_unaffected(preset_name: str) -> None:
    """
    Preservation Test 3: Presets other than "High Quality" are unaffected.

    For each preset in other_presets, PresetRegistry.get() returns a valid
    Preset without error, and the enhancement_mode matches the expected value.

    This MUST PASS on unfixed code — it is the baseline to preserve.

    **Validates: Requirements 3.2**
    """
    registry = PresetRegistry()

    # Must not raise
    try:
        preset = registry.get(preset_name)
    except KeyError as exc:
        pytest.fail(
            f"PresetRegistry.get('{preset_name}') raised KeyError: {exc}. "
            f"This preset must remain accessible after the fix."
        )

    expected_mode = _EXPECTED_MODES[preset_name]
    assert preset.enhancement_mode == expected_mode, (
        f"Preset '{preset_name}' must have enhancement_mode={expected_mode!r}, "
        f"got {preset.enhancement_mode!r}. "
        f"The fix must not alter the configured mode of non-bug presets."
    )


# ---------------------------------------------------------------------------
# Preservation Test 4 — Resize-only mode is unaffected by routing logic
#
# Baseline: ProcessingMode.RESIZE_ONLY exists and QualityScorer.score()
# with is_real_enhancer=False returns a report with verdict in
# ["RESIZE_ONLY", "UPSCALE_ONLY"]. The fix must not change this.
#
# **Validates: Requirements 3.5**
# ---------------------------------------------------------------------------

def test_preservation_resize_only_mode_unaffected() -> None:
    """
    Preservation Test 4: Resize-only mode is unaffected by routing logic.

    ProcessingMode.RESIZE_ONLY must exist as a valid enum value.
    QualityScorer.score() with is_real_enhancer=False and
    processing_mode=ProcessingMode.RESIZE_ONLY must return a report
    with verdict in ["RESIZE_ONLY", "UPSCALE_ONLY"].

    This MUST PASS on unfixed code — it is the baseline to preserve.

    **Validates: Requirements 3.5**
    """
    # Verify ProcessingMode.RESIZE_ONLY exists
    assert hasattr(ProcessingMode, "RESIZE_ONLY"), (
        "ProcessingMode.RESIZE_ONLY must exist as a valid enum value."
    )
    assert ProcessingMode.RESIZE_ONLY.value == "resize_only", (
        f"ProcessingMode.RESIZE_ONLY.value must be 'resize_only', "
        f"got {ProcessingMode.RESIZE_ONLY.value!r}"
    )

    # Create simple 50x50 test images (before and after at same size for scale_factor=1,
    # or 50x50 → 100x100 for scale_factor=2)
    rng = np.random.default_rng(42)
    before = rng.integers(0, 256, (50, 50, 3), dtype=np.uint8)
    # Simulate a 2x resize output
    after = np.repeat(np.repeat(before, 2, axis=0), 2, axis=1)

    scorer = QualityScorer()
    report = scorer.score(
        before=before,
        after=after,
        scale_factor=2,
        is_real_enhancer=False,
        processing_mode=ProcessingMode.RESIZE_ONLY,
    )

    assert report.verdict in ("RESIZE_ONLY", "UPSCALE_ONLY"), (
        f"QualityScorer.score() with is_real_enhancer=False and "
        f"processing_mode=RESIZE_ONLY must return verdict in "
        f"['RESIZE_ONLY', 'UPSCALE_ONLY'], got '{report.verdict}'. "
        f"Resize-only mode must not be affected by routing logic changes."
    )

"""Unit tests for PresetRegistry — task 9."""
from __future__ import annotations

import pytest

from app.models import EnhancementMode, OperationType
from app.preset_registry import PresetRegistry

_VALID_MODEL_IDS = {
    "opencv_edsr_x2",
    "opencv_edsr_x4",
    "realesrgan_photo_x2_via_x4_onnx",
    "realesrgan_general_x2_via_x4_onnx",
    "realesrgan_general_x4_onnx",
    "realesrgan_anime_x4_onnx",
    "swinir_realworld_x2_onnx",
}

_EXPECTED_PRESET_NAMES = {
    "Fast Upscale",
    "Natural Photo",
    "Balanced HD",
    "Strong Detail",
    "Product HD",
    "Building / Texture HD",
    "Repair + Upscale",
    "Portrait HD",
    "Photo Detail",
    "High Quality",
    "Text Safe",
    "Text Sharp",
    "Anime Clean",
    "Photo Natural",
    "Compressed Recovery",
    "Compressed WhatsApp Repair",
    "Portrait Natural",
    "Portrait Beautify",
    "Photo Enhance",
    "Product Detail",
    "Text/Object Sharp",
    "Auto Best",
    "Old Photo Gentle",
    "Transparent Asset",
}


class TestPresetRegistryListAll:
    def test_returns_twenty_four_presets(self):
        registry = PresetRegistry()
        assert len(registry.list_all()) == 24

    def test_all_expected_names_present(self):
        registry = PresetRegistry()
        names = {p.name for p in registry.list_all()}
        assert names == _EXPECTED_PRESET_NAMES

    def test_returns_new_list_each_call(self):
        registry = PresetRegistry()
        a = registry.list_all()
        b = registry.list_all()
        assert a is not b
        assert len(a) == len(b)


class TestPresetRegistryGet:
    @pytest.mark.parametrize("name", sorted(_EXPECTED_PRESET_NAMES))
    def test_get_returns_preset_by_name(self, name: str):
        registry = PresetRegistry()
        preset = registry.get(name)
        assert preset.name == name

    def test_get_unknown_raises_key_error(self):
        registry = PresetRegistry()
        with pytest.raises(KeyError, match="not found"):
            registry.get("NonExistentPreset")

    def test_get_empty_string_raises_key_error(self):
        registry = PresetRegistry()
        with pytest.raises(KeyError):
            registry.get("")

    def test_old_name_fast_no_longer_exists(self):
        registry = PresetRegistry()
        with pytest.raises(KeyError):
            registry.get("Fast")

    def test_old_name_balanced_no_longer_exists(self):
        registry = PresetRegistry()
        with pytest.raises(KeyError):
            registry.get("Balanced")

    def test_old_name_restore_compressed_no_longer_exists(self):
        registry = PresetRegistry()
        with pytest.raises(KeyError):
            registry.get("Restore Compressed")


class TestPresetValidity:
    """Each preset must have at least one operation, a valid mode, and a valid model_id."""

    @pytest.mark.parametrize("name", sorted(_EXPECTED_PRESET_NAMES))
    def test_has_at_least_one_operation(self, name: str):
        preset = PresetRegistry().get(name)
        assert len(preset.operations) >= 1

    @pytest.mark.parametrize("name", sorted(_EXPECTED_PRESET_NAMES))
    def test_has_valid_enhancement_mode(self, name: str):
        preset = PresetRegistry().get(name)
        assert isinstance(preset.enhancement_mode, EnhancementMode)

    @pytest.mark.parametrize("name", sorted(_EXPECTED_PRESET_NAMES))
    def test_has_non_empty_model_id(self, name: str):
        preset = PresetRegistry().get(name)
        assert preset.model_id and len(preset.model_id) > 0

    @pytest.mark.parametrize("name", sorted(_EXPECTED_PRESET_NAMES))
    def test_model_id_is_registered_strategy_model(self, name: str):
        """All model_ids must be registered strategy model ids."""
        preset = PresetRegistry().get(name)
        assert preset.model_id in _VALID_MODEL_IDS, (
            f"Preset '{name}' has invalid model_id '{preset.model_id}'. "
            f"Expected one of: {_VALID_MODEL_IDS}"
        )

    @pytest.mark.parametrize("name", sorted(_EXPECTED_PRESET_NAMES))
    def test_all_operations_have_valid_op_type(self, name: str):
        preset = PresetRegistry().get(name)
        for op in preset.operations:
            assert isinstance(op.op_type, OperationType)

    @pytest.mark.parametrize("name", sorted(_EXPECTED_PRESET_NAMES))
    def test_all_operations_have_valid_strength(self, name: str):
        preset = PresetRegistry().get(name)
        for op in preset.operations:
            assert 0.0 <= op.strength <= 1.0

    def test_each_preset_contains_upscale_operation(self):
        """Every preset must include an UPSCALE operation."""
        registry = PresetRegistry()
        for preset in registry.list_all():
            op_types = {op.op_type for op in preset.operations}
            assert OperationType.UPSCALE in op_types, (
                f"Preset '{preset.name}' is missing UPSCALE operation"
            )

    def test_all_model_ids_are_valid(self):
        """All presets must use model_ids that are valid MODEL_MAP entries."""
        registry = PresetRegistry()
        for preset in registry.list_all():
            assert preset.model_id in _VALID_MODEL_IDS, (
                f"Preset '{preset.name}' uses invalid model_id '{preset.model_id}'"
            )


class TestPortraitNaturalPreset:
    """Portrait Natural preset must have FACE_ENHANCE operation."""

    def test_portrait_natural_exists(self):
        registry = PresetRegistry()
        preset = registry.get("Portrait Natural")
        assert preset.name == "Portrait Natural"

    def test_portrait_natural_has_face_enhance(self):
        registry = PresetRegistry()
        preset = registry.get("Portrait Natural")
        op_types = {op.op_type for op in preset.operations}
        assert OperationType.FACE_ENHANCE in op_types, (
            "Portrait Natural preset must include FACE_ENHANCE operation"
        )

    def test_portrait_natural_has_denoise(self):
        registry = PresetRegistry()
        preset = registry.get("Portrait Natural")
        op_types = {op.op_type for op in preset.operations}
        assert OperationType.DENOISE in op_types

    def test_portrait_natural_has_upscale(self):
        registry = PresetRegistry()
        preset = registry.get("Portrait Natural")
        op_types = {op.op_type for op in preset.operations}
        assert OperationType.UPSCALE in op_types

    def test_portrait_natural_has_color_cleanup(self):
        registry = PresetRegistry()
        preset = registry.get("Portrait Natural")
        op_types = {op.op_type for op in preset.operations}
        assert OperationType.COLOR_CLEANUP in op_types

    def test_portrait_natural_has_sharpen_light(self):
        registry = PresetRegistry()
        preset = registry.get("Portrait Natural")
        sharpen_ops = [op for op in preset.operations if op.op_type == OperationType.SHARPEN]
        assert len(sharpen_ops) == 1
        assert sharpen_ops[0].strength <= 0.5, "Portrait Natural sharpen should be light (≤ 0.5)"

    def test_portrait_natural_uses_photo_model_strategy(self):
        registry = PresetRegistry()
        preset = registry.get("Portrait Natural")
        assert preset.model_id == "swinir_realworld_x2_onnx"
        assert "realesrgan_photo_x2_via_x4_onnx" in preset.model_candidates
        assert preset.face_safe is True
        assert preset.post_processing_config.noise_control_strength <= 0.12
        assert preset.post_processing_config.sharpen_strength <= 0.20
        assert preset.post_processing_config.skin_smoothing_strength <= 0.05


class TestRenamedPresets:
    """Verify renamed presets exist with correct names."""

    def test_fast_upscale_exists(self):
        registry = PresetRegistry()
        preset = registry.get("Fast Upscale")
        assert preset.name == "Fast Upscale"

    def test_fast_upscale_uses_x2_model(self):
        registry = PresetRegistry()
        preset = registry.get("Fast Upscale")
        assert preset.model_id == "opencv_edsr_x2"

    def test_photo_detail_exists(self):
        registry = PresetRegistry()
        preset = registry.get("Photo Detail")
        assert preset.name == "Photo Detail"

    def test_compressed_recovery_exists(self):
        registry = PresetRegistry()
        preset = registry.get("Compressed Recovery")
        assert preset.name == "Compressed Recovery"

    def test_compressed_recovery_mode(self):
        registry = PresetRegistry()
        preset = registry.get("Compressed Recovery")
        assert preset.enhancement_mode == EnhancementMode.COMPRESSED_RECOVERY

    def test_strong_detail_has_stronger_post_processing(self):
        registry = PresetRegistry()
        preset = registry.get("Strong Detail")
        assert preset.post_processing_config is not None
        assert preset.post_processing_config.detail_strength >= 0.55
        assert preset.post_processing_config.sharpen_strength >= 0.55
        assert preset.post_processing_config.local_contrast_strength >= 0.45
        assert preset.post_processing_config.face_protection is False

    def test_repair_upscale_uses_compressed_recovery_mode(self):
        registry = PresetRegistry()
        preset = registry.get("Repair + Upscale")
        assert preset.enhancement_mode == EnhancementMode.COMPRESSED_RECOVERY

    def test_portrait_hd_has_face_enhance(self):
        registry = PresetRegistry()
        preset = registry.get("Portrait HD")
        op_types = {op.op_type for op in preset.operations}
        assert OperationType.FACE_ENHANCE in op_types
        assert preset.model_id == "swinir_realworld_x2_onnx"
        assert preset.face_safe is True

    def test_high_quality_is_portrait_safe_first(self):
        registry = PresetRegistry()
        preset = registry.get("High Quality")
        assert preset.model_id == "swinir_realworld_x2_onnx"
        assert "realesrgan_photo_x2_via_x4_onnx" in preset.model_candidates
        assert "realesrgan_general_x2_via_x4_onnx" in preset.model_candidates
        assert preset.face_safe is True


class TestPresetRegistryGetForMode:
    def test_photo_mode_returns_multiple_presets(self):
        registry = PresetRegistry()
        photo_presets = registry.get_for_mode(EnhancementMode.PHOTO)
        assert len(photo_presets) >= 1
        for p in photo_presets:
            assert p.enhancement_mode == EnhancementMode.PHOTO

    def test_anime_mode_returns_anime_clean(self):
        registry = PresetRegistry()
        anime_presets = registry.get_for_mode(EnhancementMode.ANIME)
        names = {p.name for p in anime_presets}
        assert "Anime Clean" in names

    def test_text_ui_mode_returns_text_safe(self):
        registry = PresetRegistry()
        text_presets = registry.get_for_mode(EnhancementMode.TEXT_UI)
        names = {p.name for p in text_presets}
        assert "Text Safe" in names
        assert "Text Sharp" in names

    def test_old_photo_mode_returns_old_photo_gentle(self):
        registry = PresetRegistry()
        old_presets = registry.get_for_mode(EnhancementMode.OLD_PHOTO)
        names = {p.name for p in old_presets}
        assert "Old Photo Gentle" in names

    def test_compressed_recovery_mode_returns_compressed_recovery(self):
        registry = PresetRegistry()
        presets = registry.get_for_mode(EnhancementMode.COMPRESSED_RECOVERY)
        names = {p.name for p in presets}
        assert "Compressed Recovery" in names

    def test_transparent_png_mode_returns_transparent_asset(self):
        registry = PresetRegistry()
        presets = registry.get_for_mode(EnhancementMode.TRANSPARENT_PNG)
        names = {p.name for p in presets}
        assert "Transparent Asset" in names

    def test_auto_mode_returns_auto_best(self):
        registry = PresetRegistry()
        auto_presets = registry.get_for_mode(EnhancementMode.AUTO)
        assert {preset.name for preset in auto_presets} == {"Auto Best"}
        assert auto_presets[0].fast_max_input_side == 1600

    def test_fast_photo_presets_have_internal_size_cap(self):
        registry = PresetRegistry()
        assert registry.get("Photo Enhance").fast_max_input_side == 1800
        assert registry.get("Portrait Beautify").fast_max_input_side == 1800

    def test_every_preset_has_speed_cap(self):
        registry = PresetRegistry()
        assert all(preset.fast_max_input_side > 0 for preset in registry.list_all())

    def test_all_presets_covered_by_mode_filter(self):
        """Union of all mode filters should equal all presets."""
        registry = PresetRegistry()
        all_names = {p.name for p in registry.list_all()}
        covered: set[str] = set()
        for mode in EnhancementMode:
            for p in registry.get_for_mode(mode):
                covered.add(p.name)
        assert covered == all_names

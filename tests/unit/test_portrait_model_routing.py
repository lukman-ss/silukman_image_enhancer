from app.core.routing import choose_preset_for_image


def test_group_photo_defaults_to_portrait_natural():
    preset = choose_preset_for_image(
        image_type="group_photo",
        requested_preset=None,
    )

    assert preset == "Portrait Natural"


def test_group_photo_does_not_use_strong_detail():
    preset = choose_preset_for_image(
        image_type="group_photo",
        requested_preset="Strong Detail",
    )

    assert preset == "Portrait Natural"


def test_portrait_does_not_use_product_hd():
    preset = choose_preset_for_image(
        image_type="portrait",
        requested_preset="Product HD",
    )

    assert preset == "Portrait Natural"


def test_portrait_legacy_photo_presets_route_to_portrait_safe():
    for requested in {
        "Natural Photo",
        "Photo Natural",
        "Repair + Upscale",
        "Compressed Recovery",
        "Old Photo Gentle",
    }:
        preset = choose_preset_for_image(
            image_type="portrait",
            requested_preset=requested,
        )

        assert preset == "Portrait Natural"


def test_portrait_utility_presets_route_to_portrait_safe():
    for requested in {
        "Fast Upscale",
        "Building / Texture HD",
        "Transparent Asset",
    }:
        preset = choose_preset_for_image(
            image_type="group_photo",
            requested_preset=requested,
        )

        assert preset == "Portrait Natural"

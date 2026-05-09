from __future__ import annotations


QUALITY_PRESETS = {
    "Portrait Natural",
    "Portrait HD",
    "Photo Detail",
    "High Quality",
    "Product HD",
    "Strong Detail",
    "Text Sharp",
}


def is_quality_preset(preset: str) -> bool:
    return preset in QUALITY_PRESETS


def validate_performance_adapter(
    preset: str,
    processing_mode: str,
    performance_adapter: dict,
) -> None:
    if preset in QUALITY_PRESETS and performance_adapter.get("used") is True:
        raise RuntimeError(
            f"{preset} cannot use fast_internal_resize. "
            "Use tiled inference instead."
        )

    if processing_mode == "Quality Mode" and performance_adapter.get("used") is True:
        raise RuntimeError(
            "Quality Mode cannot use internal downscale. "
            "Use tiled inference instead."
        )

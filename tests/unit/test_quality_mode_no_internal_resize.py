import pytest

from app.core.processing_validator import validate_performance_adapter


def test_quality_mode_blocks_internal_resize():
    with pytest.raises(RuntimeError):
        validate_performance_adapter(
            preset="Portrait Natural",
            processing_mode="Quality Mode",
            performance_adapter={
                "used": True,
                "mode": "fast_internal_resize",
            },
        )


def test_fast_mode_allows_internal_resize():
    validate_performance_adapter(
        preset="Fast Mode",
        processing_mode="Fast Mode",
        performance_adapter={
            "used": True,
            "mode": "fast_internal_resize",
        },
    )

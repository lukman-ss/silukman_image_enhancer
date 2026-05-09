from __future__ import annotations

import numpy as np

from app.models import EnhancementMode, Operation, OperationType, Preset
from pipeline.pipeline import Pipeline


class _ResizeBackend:
    backend_type = "onnx_directml"
    scale = 2
    native_scale = 2
    output_scale = 2
    scale_adapter = {"used": False}
    is_real_enhancer = True
    fallback_used = False
    post_sharpen_strength = 0.0
    model_type = "super_resolution"

    def __init__(self) -> None:
        self.seen_shape: tuple[int, int] | None = None

    def initialize(self, model_path: str, config: dict) -> None:
        return None

    def run(self, input_array: np.ndarray) -> np.ndarray:
        self.seen_shape = input_array.shape[:2]
        return np.repeat(np.repeat(input_array, 2, axis=0), 2, axis=1).astype(np.float32)

    def unload(self) -> None:
        return None

    def is_available(self) -> bool:
        return True


def test_fast_preset_processes_bounded_input_and_restores_requested_output_size():
    preset = Preset(
        name="Auto Best",
        operations=[Operation(OperationType.UPSCALE)],
        model_id="test",
        enhancement_mode=EnhancementMode.AUTO,
        fast_max_input_side=64,
    )
    backend = _ResizeBackend()
    pipeline = Pipeline(preset, backend)
    image = np.ones((120, 80, 3), dtype=np.float32) * 0.5

    result = pipeline.process(image)

    assert backend.seen_shape == (64, 43)
    assert result.shape == (240, 160, 3)
    assert pipeline.last_performance_adapter["used"] is True
    assert pipeline.last_performance_adapter["internal_input_size"] == {"width": 43, "height": 64}

"""ONNX Runtime backend using CPUExecutionProvider."""

from __future__ import annotations

import logging
import os

import numpy as np

from inference.base import BackendInterface
from inference.onnx_sr import (
    OnnxSRRuntime,
    create_onnx_sr_runtime,
    run_onnx_sr,
    warmup_onnx_sr_session,
)

logger = logging.getLogger(__name__)


class OnnxCpuBackend(BackendInterface):
    """
    CPU ONNX backend for real SR models.

    CPU fallback stays in the AI path when the same real ONNX model is used; it
    is distinct from resize fallback and keeps the report honest.
    """

    def __init__(self) -> None:
        self._session = None
        self._model_id = ""
        self._model_config: dict = {}
        self._model_path = ""
        self._provider_used = ""
        self._runtime = OnnxSRRuntime()

    @property
    def backend_type(self) -> str:
        return "onnx_cpu"

    def is_available(self) -> bool:
        """Return True when onnxruntime can be imported."""
        try:
            import onnxruntime  # noqa: F401

            return True
        except ImportError:
            return False

    def initialize(self, model_path: str, config: dict) -> None:
        """Load an ONNX model using CPUExecutionProvider."""
        import onnxruntime as ort

        self._model_id = str(config.get("model_id") or "")
        self._model_config = dict(config)
        self._model_path = model_path
        logger.info("[ONNX] Available providers: %s", ", ".join(ort.get_available_providers()))

        sess_options = ort.SessionOptions()
        cpu_count = os.cpu_count() or 4
        thread_count = max(1, cpu_count - 1)
        sess_options.intra_op_num_threads = thread_count
        sess_options.inter_op_num_threads = 1
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._session = ort.InferenceSession(
            model_path,
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        providers = self._session.get_providers()
        self._provider_used = providers[0] if providers else "CPUExecutionProvider"
        logger.info("[ONNX] Selected provider: %s", self._provider_used)
        logger.info("[ONNX] Session created: true")

        self._runtime = create_onnx_sr_runtime(self._session, self._model_config, logger)
        if bool(self._model_config.get("validate_warmup", self.is_real_enhancer)):
            warmup_onnx_sr_session(self._session, self._runtime, logger)

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def model_type(self) -> str:
        return str(self._model_config.get("model_type") or "")

    @property
    def is_real_enhancer(self) -> bool:
        return bool(self._model_config.get("is_real_enhancer", False))

    @property
    def fallback_used(self) -> bool:
        return bool(self._model_config.get("fallback", False))

    @property
    def provider_used(self) -> str:
        return self._provider_used or "CPUExecutionProvider"

    @property
    def model_path(self) -> str:
        return self._model_path

    @property
    def model_requested(self) -> str:
        return str(self._model_config.get("model_requested") or self._model_id)

    @property
    def model_actual(self) -> str:
        return str(self._model_config.get("model_actual") or self._model_id)

    @property
    def fallback_reason(self) -> str | None:
        value = self._model_config.get("fallback_reason")
        return str(value) if value else None

    @property
    def preferred_tile_size(self) -> int:
        return int(self._model_config.get("preferred_tile_size") or 0)

    @property
    def preferred_overlap(self) -> int:
        return int(self._model_config.get("preferred_overlap") or 0)

    @property
    def post_sharpen_strength(self) -> float:
        return float(self._model_config.get("post_sharpen_strength") or 0.0)

    @property
    def post_sharpen_radius(self) -> float:
        return float(self._model_config.get("post_sharpen_radius") or 0.9)

    @property
    def scale(self) -> int:
        """Return the native model scale."""
        return int(self._model_config.get("scale") or 2)

    @property
    def output_scale(self) -> int:
        """Return the requested final output scale after any scale adapter."""
        return int(self._model_config.get("output_scale") or self.scale)

    @property
    def native_scale(self) -> int:
        return int(self._model_config.get("model_native_scale") or self.scale)

    @property
    def scale_adapter(self) -> dict:
        value = self._model_config.get("scale_adapter") or {}
        return dict(value) if isinstance(value, dict) else {"used": False}

    @property
    def scale_adapter_used(self) -> bool:
        return bool(self.scale_adapter.get("used", False))

    def run(self, input_array: np.ndarray) -> np.ndarray:
        """
        Run inference.

        Args:
            input_array: float32 HWC array in [0, 1]

        Returns:
            float32 HWC array in [0, 1]
        """
        if self._session is None:
            raise RuntimeError("Backend belum diinisialisasi. Panggil initialize() terlebih dahulu.")
        return run_onnx_sr(self._session, self._runtime, input_array)

    def unload(self) -> None:
        """Release the ONNX Runtime session."""
        self._session = None
        self._runtime = OnnxSRRuntime()

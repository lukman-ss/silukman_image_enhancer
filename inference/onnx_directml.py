"""ONNX Runtime backend using DirectML for Windows GPU inference."""

from __future__ import annotations

import logging

import numpy as np

from inference.base import BackendInterface
from inference.onnx_sr import (
    OnnxSRRuntime,
    create_onnx_sr_runtime,
    run_onnx_sr,
    warmup_onnx_sr_session,
)

logger = logging.getLogger(__name__)


class OnnxDirectMLBackend(BackendInterface):
    """
    ONNX Runtime backend using DmlExecutionProvider.

    Real SR models run through DirectML first. If DirectML session creation fails
    and ``allow_cpu_fallback`` is true, the same ONNX model is retried on CPU.
    This is still AI inference, not resize fallback.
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
        return "onnx_directml"

    def is_available(self) -> bool:
        """Return True when ONNX Runtime exposes the DirectML provider."""
        try:
            import onnxruntime as ort

            return "DmlExecutionProvider" in ort.get_available_providers()
        except ImportError:
            return False

    def initialize(self, model_path: str, config: dict) -> None:
        """Load an ONNX model using DirectML, with optional CPU provider retry."""
        import onnxruntime as ort

        self._model_id = str(config.get("model_id") or "")
        self._model_config = dict(config)
        self._model_path = model_path

        available = ort.get_available_providers()
        if isinstance(available, (list, tuple, set)):
            logger.info("[ONNX] Available providers: %s", ", ".join(str(item) for item in available))
        else:
            logger.info("[ONNX] Available providers: %s", available)
        if isinstance(available, (list, tuple, set)) and "DmlExecutionProvider" not in available:
            raise RuntimeError("DirectML provider failed to initialize")

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.enable_mem_pattern = False
        sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        device_id = int(config.get("directml_device_id") or 0)
        providers: list = [
            ("DmlExecutionProvider", {"device_id": device_id}),
            "CPUExecutionProvider",
        ]
        try:
            self._session = ort.InferenceSession(
                model_path,
                sess_options=sess_options,
                providers=providers,
            )
        except Exception as directml_error:  # noqa: BLE001
            logger.error("[ERROR] Failed to load AI model")
            logger.error("[ERROR] Provider: DmlExecutionProvider")
            logger.error("[ERROR] Model path: %s", model_path)
            logger.error("[ERROR] Exception: %s", directml_error)
            if not bool(config.get("allow_cpu_fallback", True)):
                raise RuntimeError("DirectML provider failed to initialize") from directml_error
            logger.warning("[ONNX] DirectML failed; retrying with CPUExecutionProvider.")
            self._session = ort.InferenceSession(
                model_path,
                sess_options=sess_options,
                providers=["CPUExecutionProvider"],
            )
            self._model_config["fallback_reason"] = "DirectML provider failed; CPU ONNX fallback used."

        providers_used = self._session.get_providers()
        self._provider_used = providers_used[0] if providers_used else "DmlExecutionProvider"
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
        return self._provider_used or "DmlExecutionProvider"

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

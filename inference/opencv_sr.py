"""OpenCV DNN Super Resolution backend."""
import logging
import os
import numpy as np
from inference.base import BackendInterface

logger = logging.getLogger(__name__)


class DimensionMismatchError(Exception):
    """Raised when output dimensions do not match expected (H*scale, W*scale, C)."""
    pass


def _import_dnn_superres():
    """
    Import cv2.dnn_superres dan kembalikan module-nya.
    Dipisahkan sebagai fungsi agar mudah di-mock dalam tests.

    Raises:
        ImportError / AttributeError: jika cv2.dnn_superres tidak tersedia.
    """
    import cv2.dnn_superres as dnn_superres  # noqa: F401
    return dnn_superres


class OpenCVSRBackend(BackendInterface):
    """
    Backend inference menggunakan OpenCV DNN Super Resolution.
    Menggunakan EDSR atau ESPCN model yang disediakan via model_path.
    """

    def __init__(self) -> None:
        self._sr = None
        self._scale = 2
        self._fast_resize = False
        self.model_id = "opencv_edsr_x2"
        self._model_config: dict = {}
        self._model_path = ""
        self._provider_used = "OpenCV DNN CPU"
        self._opencl_target_enabled = False

    @property
    def backend_type(self) -> str:
        return "opencv_sr"

    def is_available(self) -> bool:
        """Return True only when OpenCV contrib SuperRes is importable."""
        try:
            _import_dnn_superres()
            return True
        except Exception:  # noqa: BLE001
            return False

    def initialize(self, model_path: str, config: dict) -> None:
        """Initialize OpenCV DNN Super Resolution.

        Args:
            model_path: Path ke file model .pb yang akan digunakan.
            config: Dict dengan key 'scale' (2 atau 4) dan 'algorithm' (misal 'edsr').

        Raises if dnn_superres or the model cannot load. Silent resize fallback is
        intentionally forbidden because it produces fake "enhanced" output.
        """
        self._scale = config.get("scale", 2)
        self._model_config = dict(config)
        self._model_path = model_path
        algorithm = config.get("algorithm", "edsr")
        self._fast_resize = bool(config.get("fast_resize", False))
        self.model_id = str(config.get("model_id") or f"opencv_edsr_x{self._scale}")
        self._sr = None

        if self._fast_resize:
            self.model_id = str(config.get("model_id") or f"opencv_fast_x{self._scale}")
            logger.info(
                "OpenCV fast upscale initialized: algorithm=%s scale=%s",
                algorithm.lower(),
                self._scale,
            )
            return

        try:
            dnn_superres = _import_dnn_superres()
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to import cv2.dnn_superres")
            logger.error(f"Error: {exc}")
            raise RuntimeError(
                "OpenCV DNN Super Resolution tidak tersedia. Install "
                "opencv-contrib-python, bukan opencv-python, agar cv2.dnn_superres ada."
            ) from exc

        logger.info(f"Model path requested: {model_path}")
        logger.info(f"Model path exists: {os.path.exists(model_path)}")
        
        if not os.path.exists(model_path):
            logger.error(f"Model file not found at: {model_path}")
            logger.error(f"Current working directory: {os.getcwd()}")
            import sys
            if getattr(sys, "frozen", False):
                logger.error(f"Running in frozen mode")
                logger.error(f"_MEIPASS: {getattr(sys, '_MEIPASS', 'NOT SET')}")
                logger.error(f"Executable dir: {os.path.dirname(sys.executable)}")
            raise FileNotFoundError(f"File model tidak ditemukan: {model_path}")

        try:
            self._sr = dnn_superres.DnnSuperResImpl_create()
            logger.info(f"Created DnnSuperResImpl instance")
            
            self._sr.readModel(model_path)
            logger.info(f"Successfully read model from: {model_path}")
            
            self._sr.setModel(algorithm.lower(), self._scale)
            logger.info(f"Successfully set model: algorithm={algorithm.lower()}, scale={self._scale}")
            self._configure_acceleration()
            
            logger.info(
                "OpenCV SR initialized: algorithm=%s scale=%s provider=%s model=%s",
                algorithm.lower(),
                self._scale,
                self._provider_used,
                model_path,
            )
        except Exception as exc:
            logger.error(f"Failed to initialize OpenCV SR: {exc}")
            logger.error(f"Model path: {model_path}")
            logger.error(f"Algorithm: {algorithm.lower()}")
            logger.error(f"Scale: {self._scale}")
            raise

    def _configure_acceleration(self) -> None:
        """Prefer OpenCL on AMD GPUs when OpenCV DNN supports it."""
        self._provider_used = "OpenCV DNN CPU"
        self._opencl_target_enabled = False
        if self._sr is None:
            return

        try:
            import cv2

            if not cv2.ocl.haveOpenCL():
                logger.info("OpenCV OpenCL unavailable; using CPU target")
                return

            cv2.ocl.setUseOpenCL(True)
            self._sr.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            try:
                self._sr.setPreferableTarget(cv2.dnn.DNN_TARGET_OPENCL_FP16)
                self._provider_used = "OpenCV DNN OpenCL FP16"
            except Exception:  # noqa: BLE001
                self._sr.setPreferableTarget(cv2.dnn.DNN_TARGET_OPENCL)
                self._provider_used = "OpenCV DNN OpenCL"

            self._opencl_target_enabled = True
            logger.info("OpenCV SR acceleration target: %s", self._provider_used)
        except Exception as exc:  # noqa: BLE001
            self._provider_used = "OpenCV DNN CPU"
            self._opencl_target_enabled = False
            logger.warning("OpenCV SR OpenCL target unavailable; using CPU: %s", exc)

    def _fallback_to_cpu_target(self) -> None:
        """Retry on CPU if OpenCL target fails for a specific model/layer."""
        if self._sr is None:
            return
        try:
            import cv2

            self._sr.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self._sr.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        except Exception:  # noqa: BLE001
            pass
        self._provider_used = "OpenCV DNN CPU"
        self._opencl_target_enabled = False

    @property
    def model_type(self) -> str:
        return str(self._model_config.get("model_type") or ("resize" if self._fast_resize else "super_resolution"))

    @property
    def is_real_enhancer(self) -> bool:
        if "is_real_enhancer" in self._model_config:
            return bool(self._model_config.get("is_real_enhancer"))
        return not self._fast_resize

    @property
    def fallback_used(self) -> bool:
        return bool(self._model_config.get("fallback", False))

    @property
    def provider_used(self) -> str:
        return self._provider_used if not self._fast_resize else "OpenCV Lanczos"

    @property
    def model_path(self) -> str:
        return self._model_path

    @property
    def model_requested(self) -> str:
        return str(self._model_config.get("model_requested") or self.model_id)

    @property
    def model_actual(self) -> str:
        return str(self._model_config.get("model_actual") or self.model_id)

    @property
    def fallback_reason(self) -> str | None:
        value = self._model_config.get("fallback_reason")
        return str(value) if value else None

    @property
    def scale(self) -> int:
        """Return the native model scale."""
        return self._scale

    @property
    def output_scale(self) -> int:
        """Return the requested final output scale after any scale adapter."""
        return int(self._model_config.get("output_scale") or self._scale)

    @property
    def native_scale(self) -> int:
        return int(self._model_config.get("model_native_scale") or self._scale)

    @property
    def scale_adapter(self) -> dict:
        value = self._model_config.get("scale_adapter") or {}
        return dict(value) if isinstance(value, dict) else {"used": False}

    @property
    def scale_adapter_used(self) -> bool:
        return bool(self.scale_adapter.get("used", False))

    def run(self, input_array: np.ndarray) -> np.ndarray:
        """
        Jalankan super resolution.

        Args:
            input_array: float32 numpy array shape (H, W, C), range [0, 1]

        Returns:
            float32 numpy array shape (H*scale, W*scale, C), range [0, 1]

        Raises:
            DimensionMismatchError: jika output dimensions tidak sesuai scale.
        """
        h, w = input_array.shape[:2]
        c = input_array.shape[2] if input_array.ndim == 3 else 1
        expected_shape = (h * self._scale, w * self._scale, c)

        import cv2

        # Convert float32 [0,1] to uint8 [0,255] untuk OpenCV
        img_u8 = np.clip(input_array * 255.0, 0, 255).astype(np.uint8)

        if self._fast_resize:
            result_u8 = cv2.resize(
                img_u8,
                (w * self._scale, h * self._scale),
                interpolation=cv2.INTER_LANCZOS4,
            )
            blurred = cv2.GaussianBlur(result_u8, (0, 0), 1.0)
            result_u8 = cv2.addWeighted(result_u8, 3.0, blurred, -2.0, 0)
        else:
            if img_u8.ndim == 3 and img_u8.shape[2] == 3:
                img_u8 = cv2.cvtColor(img_u8, cv2.COLOR_RGB2BGR)

            if self._sr is None:
                raise RuntimeError("OpenCV SR backend belum di-initialize.")

            try:
                result_u8 = self._sr.upsample(img_u8)
            except Exception as exc:  # noqa: BLE001
                if self._opencl_target_enabled:
                    logger.warning("OpenCV SR OpenCL failed, retrying on CPU: %s", exc)
                    self._fallback_to_cpu_target()
                    try:
                        result_u8 = self._sr.upsample(img_u8)
                    except Exception as cpu_exc:  # noqa: BLE001
                        raise RuntimeError(f"OpenCV SR upsample gagal: {cpu_exc}") from cpu_exc
                else:
                    raise RuntimeError(f"OpenCV SR upsample gagal: {exc}") from exc

            if result_u8.ndim == 3 and result_u8.shape[2] == 3:
                result_u8 = cv2.cvtColor(result_u8, cv2.COLOR_BGR2RGB)

        # Convert back to float32 [0,1]
        result = result_u8.astype(np.float32) / 255.0
        result = np.clip(result, 0.0, 1.0)

        # Validasi dimensi output
        if result.shape != expected_shape:
            raise DimensionMismatchError(
                f"Output dimension mismatch: expected {expected_shape}, got {result.shape}. "
                f"Scale factor: {self._scale}"
            )

        return result

    def unload(self) -> None:
        """Bebaskan model dari memory."""
        self._sr = None

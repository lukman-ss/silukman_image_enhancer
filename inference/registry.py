"""BackendRegistry — deteksi hardware, lazy loading backend, dan model reuse cache."""

from __future__ import annotations

import logging
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from inference.base import BackendInterface

logger = logging.getLogger(__name__)


class BackendType(Enum):
    OPENCV_SR = "opencv_sr"
    ONNX_CPU = "onnx_cpu"
    ONNX_DIRECTML = "onnx_directml"
    PYTORCH_CUDA = "pytorch_cuda"


# Mapping BackendType → backend class (lazy import di dalam method)
_BACKEND_CLASS_MAP: dict[BackendType, str] = {
    BackendType.PYTORCH_CUDA: "inference.pytorch_cuda.PytorchCudaBackend",
    BackendType.ONNX_DIRECTML: "inference.onnx_directml.OnnxDirectMLBackend",
    BackendType.OPENCV_SR: "inference.opencv_sr.OpenCVSRBackend",
    BackendType.ONNX_CPU: "inference.onnx_cpu.OnnxCpuBackend",
}


def _import_backend_class(dotted_path: str) -> type:
    """Import class dari dotted path string."""
    module_path, class_name = dotted_path.rsplit(".", 1)
    import importlib
    module = importlib.import_module(module_path)
    return getattr(module, class_name)


# ---------------------------------------------------------------------------
# Backend Capability Matrix
# ---------------------------------------------------------------------------

BACKEND_CAPABILITIES: dict[str, dict] = {
    "opencv_sr": {
        "supports_rgb": True,
        "supports_rgba": False,
        "supports_scale": [2, 4],
        "supports_gpu": False,
        "model_formats": [".pb"],
    },
    "onnx_cpu": {
        "supports_rgb": True,
        "supports_rgba": False,
        "supports_scale": [2, 4],
        "supports_gpu": False,
        "model_formats": [".onnx"],
    },
    "onnx_directml": {
        "supports_rgb": True,
        "supports_rgba": False,
        "supports_scale": [2, 4],
        "supports_gpu": True,
        "model_formats": [".onnx"],
    },
    "pytorch_cuda": {
        "supports_rgb": True,
        "supports_rgba": False,
        "supports_scale": [2, 4],
        "supports_gpu": True,
        "model_formats": [".pt", ".pth", ".torchscript"],
    },
}


def get_backend_capabilities() -> dict:
    """Return Backend_Capability_Matrix untuk semua backend."""
    return BACKEND_CAPABILITIES


class IncompatibleModelFormatError(Exception):
    """Raised when a model format is not supported by the chosen backend."""


def validate_model_format(model_path: str, backend_type: BackendType) -> None:
    """
    Validasi format model kompatibel dengan backend.

    Args:
        model_path: Path ke file model (ekstensi digunakan untuk deteksi format).
        backend_type: Backend yang akan digunakan.

    Raises:
        IncompatibleModelFormatError: jika format tidak didukung backend.
    """
    import os
    ext = os.path.splitext(model_path)[1].lower()
    caps = BACKEND_CAPABILITIES.get(backend_type.value, {})
    supported_formats: list[str] = caps.get("model_formats", [])

    if ext not in supported_formats:
        # Cari backend yang mendukung format ini
        suggested_backends = [
            name for name, info in BACKEND_CAPABILITIES.items()
            if ext in info.get("model_formats", [])
        ]
        suggestion = (
            f"Gunakan backend '{suggested_backends[0]}' untuk model {ext}."
            if suggested_backends
            else f"Tidak ada backend yang mendukung format '{ext}'."
        )
        raise IncompatibleModelFormatError(
            f"Format '{ext}' tidak didukung oleh backend '{backend_type.value}'. "
            f"Format yang didukung: {supported_formats}. "
            f"{suggestion}"
        )


class ModelCache:
    """
    Cache untuk backend yang sudah di-initialize dengan model tertentu.

    Key: (model_path, BackendType)
    Value: BackendInterface yang sudah di-initialize

    Memastikan model yang sama tidak di-reload untuk batch jobs
    dengan preset yang sama (Req 13.1).
    """

    def __init__(self) -> None:
        self._cache: dict[tuple[str, BackendType], BackendInterface] = {}

    def get(self, model_path: str, backend_type: BackendType) -> BackendInterface | None:
        """Return cached initialized backend, atau None jika belum ada."""
        return self._cache.get((model_path, backend_type))

    def put(self, model_path: str, backend_type: BackendType, backend: BackendInterface) -> None:
        """Simpan initialized backend ke cache."""
        self._cache[(model_path, backend_type)] = backend
        logger.debug("Model cached: %s on %s", model_path, backend_type.value)

    def invalidate(self, model_path: str, backend_type: BackendType) -> None:
        """Hapus entry dari cache dan unload model dari memory."""
        key = (model_path, backend_type)
        if key in self._cache:
            backend = self._cache.pop(key)
            try:
                backend.unload()
            except Exception as exc:  # noqa: BLE001
                logger.warning("Gagal unload model %s: %s", model_path, exc)
            logger.debug("Model cache invalidated: %s on %s", model_path, backend_type.value)

    def clear(self) -> None:
        """Unload semua model dan kosongkan cache."""
        for (model_path, backend_type), backend in list(self._cache.items()):
            try:
                backend.unload()
            except Exception as exc:  # noqa: BLE001
                logger.warning("Gagal unload model %s: %s", model_path, exc)
        self._cache.clear()
        logger.debug("Model cache cleared.")

    def __len__(self) -> int:
        return len(self._cache)


class BackendRegistry:
    """
    Registry untuk mendeteksi, memuat, dan mengelola inference backends.

    Lazy loading (Req 13.4): backend instance hanya dibuat saat pertama kali
    dibutuhkan via load_backend() atau get_best_available(), bukan saat startup.

    Model reuse (Req 13.1): ModelCache memastikan initialize() hanya dipanggil
    sekali per (model_path, backend_type) combination.

    Fallback chain (Req 2.4): CUDA → DirectML → CPU.
    """

    FALLBACK_CHAIN: list[BackendType] = [
        BackendType.PYTORCH_CUDA,
        BackendType.ONNX_DIRECTML,
        BackendType.OPENCV_SR,
        BackendType.ONNX_CPU,
    ]

    def __init__(self) -> None:
        # Lazy cache: backend instances yang sudah dibuat (tapi belum tentu initialize())
        self._loaded_backends: dict[BackendType, BackendInterface] = {}
        # Cache untuk model yang sudah di-initialize
        self.model_cache = ModelCache()

    # ------------------------------------------------------------------
    # Task 2.4 — detect_available_backends
    # ------------------------------------------------------------------

    def detect_available_backends(self) -> list[BackendType]:
        """
        Deteksi backend yang tersedia di hardware saat ini.

        Instantiate setiap backend class dan panggil is_available().
        Tidak memuat model — hanya cek ketersediaan hardware/library.

        Returns:
            List BackendType yang tersedia, diurutkan sesuai FALLBACK_CHAIN.
        """
        available: list[BackendType] = []
        for backend_type in self.FALLBACK_CHAIN:
            try:
                cls = _import_backend_class(_BACKEND_CLASS_MAP[backend_type])
                instance = cls()
                if instance.is_available():
                    available.append(backend_type)
                    logger.debug("Backend tersedia: %s", backend_type.value)
                else:
                    logger.debug("Backend tidak tersedia: %s", backend_type.value)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Gagal memeriksa backend %s: %s", backend_type.value, exc)
        return available

    # ------------------------------------------------------------------
    # Task 2.4 + 2.5 — load_backend (lazy loading)
    # ------------------------------------------------------------------

    def load_backend(self, backend_type: BackendType) -> BackendInterface:
        """
        Kembalikan backend instance untuk backend_type yang diminta.

        Lazy loading: instance hanya dibuat saat pertama kali dipanggil.
        Instance di-cache di _loaded_backends untuk reuse berikutnya.
        initialize() TIDAK dipanggil di sini — itu tanggung jawab pipeline
        saat model pertama kali dibutuhkan.

        Args:
            backend_type: Tipe backend yang diminta.

        Returns:
            BackendInterface instance (belum tentu initialize()).

        Raises:
            RuntimeError: Jika backend_type tidak dikenal.
        """
        if backend_type in self._loaded_backends:
            logger.debug("Reuse backend instance: %s", backend_type.value)
            return self._loaded_backends[backend_type]

        if backend_type not in _BACKEND_CLASS_MAP:
            raise RuntimeError(f"Backend tidak dikenal: {backend_type}")

        cls = _import_backend_class(_BACKEND_CLASS_MAP[backend_type])
        instance = cls()
        self._loaded_backends[backend_type] = instance
        logger.debug("Backend instance dibuat (lazy): %s", backend_type.value)
        return instance

    # ------------------------------------------------------------------
    # Task 2.4 — get_best_available (fallback chain)
    # ------------------------------------------------------------------

    def get_best_available(self) -> BackendInterface:
        """
        Kembalikan backend terbaik yang tersedia berdasarkan FALLBACK_CHAIN.

        Walk FALLBACK_CHAIN (CUDA → DirectML → CPU), return instance pertama
        yang is_available() == True. Lazy loading berlaku: instance dibuat
        hanya saat pertama kali dibutuhkan.

        Returns:
            BackendInterface instance terbaik yang tersedia.

        Raises:
            RuntimeError: Jika tidak ada backend yang tersedia sama sekali.
        """
        for backend_type in self.FALLBACK_CHAIN:
            try:
                instance = self.load_backend(backend_type)
                if instance.is_available():
                    logger.info("Backend terpilih: %s", backend_type.value)
                    return instance
                logger.debug("Backend %s tidak tersedia, coba berikutnya.", backend_type.value)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Gagal load backend %s: %s. Coba fallback berikutnya.",
                    backend_type.value,
                    exc,
                )

        raise RuntimeError(
            "Tidak ada backend yang tersedia. "
            "Pastikan onnxruntime terinstall untuk CPU fallback."
        )

    def get_loaded_backend(self, backend_type: BackendType) -> BackendInterface | None:
        """
        Kembalikan backend instance yang sudah di-load, atau None jika belum.

        Tidak membuat instance baru — hanya query cache.
        """
        return self._loaded_backends.get(backend_type)

    # ------------------------------------------------------------------
    # Task 2.6 — model reuse helpers
    # ------------------------------------------------------------------

    def get_or_initialize(
        self,
        backend_type: BackendType,
        model_path: str,
        config: dict,
    ) -> BackendInterface:
        """
        Kembalikan backend yang sudah di-initialize untuk (model_path, backend_type).

        Jika sudah ada di ModelCache, langsung return tanpa memanggil initialize()
        lagi (model reuse, Req 13.1). Jika belum, load backend, panggil initialize(),
        lalu simpan ke cache.

        Args:
            backend_type: Tipe backend yang diminta.
            model_path: Path ke file model.
            config: Konfigurasi tambahan untuk initialize().

        Returns:
            BackendInterface yang sudah di-initialize dan siap dipakai.
        """
        cached = self.model_cache.get(model_path, backend_type)
        if cached is not None:
            logger.debug(
                "Model reuse: %s on %s (initialize() tidak dipanggil ulang)",
                model_path,
                backend_type.value,
            )
            return cached

        backend = self.load_backend(backend_type)
        backend.initialize(model_path, config)
        self.model_cache.put(model_path, backend_type, backend)
        logger.info(
            "Model di-initialize: %s on %s",
            model_path,
            backend_type.value,
        )
        return backend

    def evict_model(self, model_path: str, backend_type: BackendType) -> None:
        """
        Unload model dari cache (Req 13.2: saat preset berubah, unload model lama).
        """
        self.model_cache.invalidate(model_path, backend_type)

    def clear_model_cache(self) -> None:
        """Unload semua model dari cache."""
        self.model_cache.clear()

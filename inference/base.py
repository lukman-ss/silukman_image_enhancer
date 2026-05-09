"""BackendInterface — kontrak abstract untuk semua inference backend."""

from abc import ABC, abstractmethod

import numpy as np


class BackendInterface(ABC):
    """
    Kontrak yang harus diimplementasikan oleh setiap inference backend.
    Pipeline hanya berinteraksi melalui interface ini.
    """

    @abstractmethod
    def initialize(self, model_path: str, config: dict) -> None:
        """Load model ke memory. Dipanggil sekali per model."""
        ...

    @abstractmethod
    def run(self, input_array: np.ndarray) -> np.ndarray:
        """
        Jalankan inference.
        Input: float32 numpy array, shape (H, W, C), range [0, 1]
        Output: float32 numpy array, shape (H*scale, W*scale, C), range [0, 1]
        """
        ...

    @abstractmethod
    def unload(self) -> None:
        """Bebaskan model dari memory (RAM/VRAM)."""
        ...

    @abstractmethod
    def is_available(self) -> bool:
        """Cek apakah backend ini bisa diinisialisasi di hardware saat ini."""
        ...

    @property
    @abstractmethod
    def backend_type(self) -> str:
        """Identifier backend: 'onnx_cpu' | 'onnx_directml' | 'pytorch_cuda'"""
        ...

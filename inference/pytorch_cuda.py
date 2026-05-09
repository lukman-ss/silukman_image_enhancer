"""PytorchCudaBackend — inference backend menggunakan PyTorch dengan CUDA."""

import numpy as np

from inference.base import BackendInterface


class PytorchCudaBackend(BackendInterface):
    """
    Backend inference menggunakan PyTorch dengan CUDA (NVIDIA GPU).
    Semua import torch dilakukan secara lazy agar app tidak crash
    jika library tidak terinstall.
    """

    def __init__(self) -> None:
        self._model = None
        self._model_config: dict = {}

    @property
    def backend_type(self) -> str:
        return "pytorch_cuda"

    def is_available(self) -> bool:
        """Return True jika torch terinstall dan CUDA tersedia."""
        try:
            import torch
            return torch.cuda.is_available()
        except ImportError:
            return False

    @property
    def scale(self) -> int:
        """Return the scale factor for this model (e.g., 2 for 2x upscale, 4 for 4x)."""
        return int(self._model_config.get("scale") or 2)

    def initialize(self, model_path: str, config: dict) -> None:
        """Load model PyTorch ke CUDA memory."""
        import torch

        self._model_config = dict(config)

        try:
            # Coba load sebagai TorchScript model terlebih dahulu
            self._model = torch.jit.load(model_path, map_location="cuda")
        except Exception:
            # Fallback ke torch.load untuk model biasa
            self._model = torch.load(model_path, map_location="cuda")

        self._model.eval()

    def run(self, input_array: np.ndarray) -> np.ndarray:
        """
        Jalankan inference.

        Args:
            input_array: float32 numpy array shape (H, W, C), range [0, 1]

        Returns:
            float32 numpy array shape (H*scale, W*scale, C), range [0, 1]
        """
        if self._model is None:
            raise RuntimeError("Backend belum diinisialisasi. Panggil initialize() terlebih dahulu.")

        import torch

        # HWC numpy → NCHW tensor di CUDA
        x = torch.from_numpy(
            input_array.transpose(2, 0, 1)[np.newaxis, ...].astype(np.float32)
        ).cuda()

        with torch.no_grad():
            output = self._model(x)

        # NCHW tensor → HWC numpy di CPU
        result = output[0].cpu().numpy().transpose(1, 2, 0)
        return np.clip(result, 0.0, 1.0).astype(np.float32)

    def unload(self) -> None:
        """Bebaskan model dari VRAM."""
        self._model = None

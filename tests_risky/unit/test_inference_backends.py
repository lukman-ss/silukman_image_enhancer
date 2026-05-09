"""Unit tests untuk OnnxCpuBackend, OnnxDirectMLBackend, dan PytorchCudaBackend."""

import numpy as np
import pytest
from unittest.mock import MagicMock, patch

from inference.base import BackendInterface
from inference.onnx_cpu import OnnxCpuBackend
from inference.onnx_directml import OnnxDirectMLBackend
from inference.onnx_sr import OnnxSRRuntime
from inference.pytorch_cuda import PytorchCudaBackend


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_hwc(h: int = 8, w: int = 8, c: int = 3) -> np.ndarray:
    """Buat dummy float32 HWC array dalam range [0, 1]."""
    rng = np.random.default_rng(42)
    return rng.random((h, w, c)).astype(np.float32)


def make_nchw_output(h: int, w: int, c: int = 3) -> np.ndarray:
    """Buat dummy NCHW output seperti yang dikembalikan ONNX session."""
    rng = np.random.default_rng(0)
    return rng.random((1, c, h, w)).astype(np.float32)


# ---------------------------------------------------------------------------
# BackendInterface contract
# ---------------------------------------------------------------------------

class TestBackendInterfaceContract:
    """Pastikan semua backend mengimplementasikan BackendInterface."""

    @pytest.mark.parametrize("cls", [OnnxCpuBackend, OnnxDirectMLBackend, PytorchCudaBackend])
    def test_is_subclass_of_backend_interface(self, cls):
        assert issubclass(cls, BackendInterface)

    @pytest.mark.parametrize("cls", [OnnxCpuBackend, OnnxDirectMLBackend, PytorchCudaBackend])
    def test_backend_type_is_string(self, cls):
        instance = cls()
        assert isinstance(instance.backend_type, str)
        assert len(instance.backend_type) > 0


# ---------------------------------------------------------------------------
# OnnxCpuBackend
# ---------------------------------------------------------------------------

class TestOnnxCpuBackend:
    def test_backend_type(self):
        assert OnnxCpuBackend().backend_type == "onnx_cpu"

    def test_is_available_returns_false_when_onnxruntime_missing(self):
        backend = OnnxCpuBackend()
        with patch.dict("sys.modules", {"onnxruntime": None}):
            # Paksa ImportError dengan menghapus modul dari sys.modules
            import sys
            original = sys.modules.pop("onnxruntime", None)
            try:
                # Simulasikan ImportError
                with patch("builtins.__import__", side_effect=ImportError):
                    result = backend.is_available()
                assert result is False
            finally:
                if original is not None:
                    sys.modules["onnxruntime"] = original

    def test_run_raises_if_not_initialized(self):
        backend = OnnxCpuBackend()
        with pytest.raises(RuntimeError, match="initialize"):
            backend.run(make_hwc())

    def test_unload_sets_session_to_none(self):
        backend = OnnxCpuBackend()
        backend._session = MagicMock()
        backend.unload()
        assert backend._session is None

    def test_run_preprocesses_hwc_to_nchw_and_postprocesses_back(self):
        """Verifikasi konversi HWC→NCHW→HWC dan output di-clip ke [0,1]."""
        backend = OnnxCpuBackend()

        h, w, c = 4, 6, 3
        input_hwc = make_hwc(h, w, c)

        # Mock session yang mengembalikan NCHW output (scale 2x)
        mock_session = MagicMock()
        mock_session.get_inputs.return_value = [MagicMock(name="input")]
        mock_session.run.return_value = [make_nchw_output(h * 2, w * 2, c)]
        backend._session = mock_session

        output = backend.run(input_hwc)

        # Verifikasi shape HWC
        assert output.shape == (h * 2, w * 2, c)
        # Verifikasi dtype
        assert output.dtype == np.float32
        # Verifikasi range [0, 1]
        assert output.min() >= 0.0
        assert output.max() <= 1.0

    def test_run_clips_output_above_one(self):
        """Output yang melebihi 1.0 harus di-clip."""
        backend = OnnxCpuBackend()

        h, w, c = 4, 4, 3
        input_hwc = make_hwc(h, w, c)

        # Output dengan nilai > 1.0
        raw_output = np.full((1, c, h, w), 2.5, dtype=np.float32)
        mock_session = MagicMock()
        mock_session.get_inputs.return_value = [MagicMock(name="input")]
        mock_session.run.return_value = [raw_output]
        backend._session = mock_session

        output = backend.run(input_hwc)
        assert output.max() <= 1.0

    def test_initialize_creates_session_with_cpu_provider(self):
        """initialize() harus membuat InferenceSession dengan CPUExecutionProvider."""
        import sys

        backend = OnnxCpuBackend()

        mock_session = MagicMock()
        mock_ort = MagicMock()
        mock_ort.InferenceSession.return_value = mock_session
        mock_ort.SessionOptions.return_value = MagicMock()

        with patch.dict(sys.modules, {"onnxruntime": mock_ort}):
            backend.initialize("model.onnx", {})

        # Verify SessionOptions was created
        mock_ort.SessionOptions.assert_called_once()
        
        # Verify InferenceSession was called with sess_options and providers
        assert mock_ort.InferenceSession.call_count == 1
        call_args = mock_ort.InferenceSession.call_args
        assert call_args[0][0] == "model.onnx"
        assert call_args[1]["providers"] == ["CPUExecutionProvider"]
        assert "sess_options" in call_args[1]
        
        assert backend._session is mock_session


# ---------------------------------------------------------------------------
# OnnxDirectMLBackend
# ---------------------------------------------------------------------------

class TestOnnxDirectMLBackend:
    def test_backend_type(self):
        assert OnnxDirectMLBackend().backend_type == "onnx_directml"

    def test_run_raises_if_not_initialized(self):
        backend = OnnxDirectMLBackend()
        with pytest.raises(RuntimeError, match="initialize"):
            backend.run(make_hwc())

    def test_unload_sets_session_to_none(self):
        backend = OnnxDirectMLBackend()
        backend._session = MagicMock()
        backend.unload()
        assert backend._session is None

    def test_is_available_true_when_dml_provider_present(self):
        backend = OnnxDirectMLBackend()
        mock_ort = MagicMock()
        mock_ort.get_available_providers.return_value = ["DmlExecutionProvider", "CPUExecutionProvider"]
        with patch.dict("sys.modules", {"onnxruntime": mock_ort}):
            result = backend.is_available()
        assert result is True

    def test_is_available_false_when_dml_provider_absent(self):
        backend = OnnxDirectMLBackend()
        mock_ort = MagicMock()
        mock_ort.get_available_providers.return_value = ["CPUExecutionProvider"]
        with patch.dict("sys.modules", {"onnxruntime": mock_ort}):
            result = backend.is_available()
        assert result is False

    def test_run_output_shape_and_dtype(self):
        backend = OnnxDirectMLBackend()

        h, w, c = 4, 6, 3
        input_hwc = make_hwc(h, w, c)

        mock_session = MagicMock()
        mock_session.get_inputs.return_value = [MagicMock(name="input")]
        mock_session.run.return_value = [make_nchw_output(h * 2, w * 2, c)]
        backend._session = mock_session

        output = backend.run(input_hwc)

        assert output.shape == (h * 2, w * 2, c)
        assert output.dtype == np.float32
        assert 0.0 <= output.min() and output.max() <= 1.0

    def test_initialize_uses_dml_and_cpu_providers(self):
        import sys

        backend = OnnxDirectMLBackend()

        mock_session = MagicMock()
        mock_ort = MagicMock()
        mock_ort.InferenceSession.return_value = mock_session

        with patch.dict(sys.modules, {"onnxruntime": mock_ort}):
            backend.initialize("model.onnx", {})

        mock_ort.InferenceSession.assert_called_once()
        call_args = mock_ort.InferenceSession.call_args
        assert call_args[0][0] == "model.onnx"
        assert "sess_options" in call_args[1]
        assert call_args[1]["providers"][0][0] == "DmlExecutionProvider"
        assert call_args[1]["providers"][1] == "CPUExecutionProvider"

    def test_directml_run_pads_to_model_multiple_and_crops_output(self):
        backend = OnnxDirectMLBackend()
        mock_session = MagicMock()
        mock_session.get_inputs.return_value = [MagicMock(name="input")]
        fed_shapes: list[tuple[int, ...]] = []

        def fake_run(_output_names, feeds):
            tensor = next(iter(feeds.values()))
            fed_shapes.append(tensor.shape)
            _, _, h, w = tensor.shape
            return [np.zeros((1, 3, h * 2, w * 2), dtype=np.float32)]

        mock_session.run.side_effect = fake_run
        backend._session = mock_session
        backend._runtime = OnnxSRRuntime(
            input_name="input",
            scale=2,
            tile_pad_multiple=8,
            input_layout="nchw",
            output_layout="nchw",
        )

        output = backend.run(np.zeros((5, 6, 3), dtype=np.float32))

        assert fed_shapes == [(1, 3, 8, 8)]
        assert output.shape == (10, 12, 3)

    def test_directml_run_can_adapt_x4_model_to_x2_output(self):
        backend = OnnxDirectMLBackend()
        mock_session = MagicMock()
        mock_session.get_inputs.return_value = [MagicMock(name="input")]
        fed_shapes: list[tuple[int, ...]] = []

        def fake_run(_output_names, feeds):
            tensor = next(iter(feeds.values()))
            fed_shapes.append(tensor.shape)
            _, _, h, w = tensor.shape
            return [np.zeros((1, 3, h * 4, w * 4), dtype=np.float32)]

        mock_session.run.side_effect = fake_run
        backend._session = mock_session
        backend._runtime = OnnxSRRuntime(
            input_name="input",
            scale=4,
            requested_scale=2,
            pre_downscale=0.5,
            tile_pad_multiple=16,
            input_layout="nchw",
            output_layout="nchw",
        )

        output = backend.run(np.zeros((192, 160, 3), dtype=np.float32))

        assert fed_shapes == [(1, 3, 96, 80)]
        assert output.shape == (384, 320, 3)


# ---------------------------------------------------------------------------
# PytorchCudaBackend
# ---------------------------------------------------------------------------

class TestPytorchCudaBackend:
    def test_backend_type(self):
        assert PytorchCudaBackend().backend_type == "pytorch_cuda"

    def test_run_raises_if_not_initialized(self):
        backend = PytorchCudaBackend()
        with pytest.raises(RuntimeError, match="initialize"):
            backend.run(make_hwc())

    def test_unload_sets_model_to_none(self):
        backend = PytorchCudaBackend()
        backend._model = MagicMock()
        backend.unload()
        assert backend._model is None

    def test_is_available_false_when_torch_missing(self):
        backend = PytorchCudaBackend()
        with patch.dict("sys.modules", {"torch": None}):
            import sys
            original = sys.modules.pop("torch", None)
            try:
                with patch("builtins.__import__", side_effect=ImportError):
                    result = backend.is_available()
                assert result is False
            finally:
                if original is not None:
                    sys.modules["torch"] = original

    def test_is_available_false_when_cuda_not_available(self):
        backend = PytorchCudaBackend()
        mock_torch = MagicMock()
        mock_torch.cuda.is_available.return_value = False
        with patch.dict("sys.modules", {"torch": mock_torch}):
            result = backend.is_available()
        assert result is False

    def test_is_available_true_when_cuda_available(self):
        backend = PytorchCudaBackend()
        mock_torch = MagicMock()
        mock_torch.cuda.is_available.return_value = True
        with patch.dict("sys.modules", {"torch": mock_torch}):
            result = backend.is_available()
        assert result is True

    def test_run_output_shape_and_dtype(self):
        """Verifikasi konversi HWC→NCHW CUDA tensor→HWC numpy dan clip [0,1]."""
        import sys

        backend = PytorchCudaBackend()

        h, w, c = 4, 6, 3
        input_hwc = make_hwc(h, w, c)

        # Buat output tensor mock yang mensimulasikan CUDA tensor
        output_np = np.clip(
            np.random.default_rng(1).random((1, c, h * 2, w * 2)).astype(np.float32),
            0.0, 1.0,
        )

        mock_tensor = MagicMock()
        mock_tensor.__getitem__ = MagicMock(
            return_value=MagicMock(
                cpu=MagicMock(
                    return_value=MagicMock(
                        numpy=MagicMock(return_value=output_np[0])
                    )
                )
            )
        )

        mock_model = MagicMock(return_value=mock_tensor)
        mock_model.eval = MagicMock()

        mock_torch = MagicMock()
        mock_torch.no_grad.return_value.__enter__ = MagicMock(return_value=None)
        mock_torch.no_grad.return_value.__exit__ = MagicMock(return_value=False)

        # Simulasikan from_numpy().cuda()
        mock_input_tensor = MagicMock()
        mock_input_tensor.cuda.return_value = mock_input_tensor
        mock_torch.from_numpy.return_value = mock_input_tensor

        backend._model = mock_model

        with patch.dict(sys.modules, {"torch": mock_torch}):
            output = backend.run(input_hwc)

        # Shape harus HWC
        assert output.shape == (h * 2, w * 2, c)
        assert output.dtype == np.float32
        assert output.min() >= 0.0
        assert output.max() <= 1.0

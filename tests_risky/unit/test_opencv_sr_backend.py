"""Unit tests untuk OpenCVSRBackend (`inference/opencv_sr.py`)."""

import os
import sys
import numpy as np
import pytest
from unittest.mock import MagicMock, patch

from inference.opencv_sr import OpenCVSRBackend, DimensionMismatchError
from inference.base import BackendInterface


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_input(h: int = 8, w: int = 8, c: int = 3) -> np.ndarray:
    """Buat dummy float32 HWC array dalam range [0, 1]."""
    rng = np.random.default_rng(42)
    return rng.random((h, w, c)).astype(np.float32)


def make_mock_sr_impl(output_shape: tuple) -> MagicMock:
    """Buat mock DnnSuperResImpl dengan upsample() yang mengembalikan output_shape."""
    mock_sr_impl = MagicMock()
    mock_sr_impl.upsample.return_value = np.zeros(output_shape, dtype=np.uint8)
    return mock_sr_impl


def make_mock_dnn_superres_module(sr_impl: MagicMock) -> MagicMock:
    """Buat mock cv2.dnn_superres module."""
    mock_module = MagicMock()
    mock_module.DnnSuperResImpl_create.return_value = sr_impl
    return mock_module


def patch_dnn_superres(sr_impl: MagicMock):
    """
    Context manager: patch import cv2.dnn_superres di dalam inference.opencv_sr
    dengan mock module yang menggunakan sr_impl yang diberikan.
    """
    mock_module = make_mock_dnn_superres_module(sr_impl)
    return patch("inference.opencv_sr.cv2_dnn_superres_import", mock_module)


def setup_initialized_backend(tmp_path, scale: int, output_h: int, output_w: int, c: int = 3):
    """
    Helper: buat dan inisialisasi backend dengan mock cv2.dnn_superres.
    Returns (backend, mock_sr_impl).
    """
    model_file = tmp_path / "model.pb"
    model_file.write_bytes(b"fake model content")

    mock_sr_impl = make_mock_sr_impl((output_h, output_w, c))
    mock_module = make_mock_dnn_superres_module(mock_sr_impl)

    backend = OpenCVSRBackend()
    with patch("inference.opencv_sr._import_dnn_superres", return_value=mock_module):
        backend.initialize(str(model_file), {"scale": scale, "algorithm": "edsr"})

    return backend, mock_sr_impl


# ---------------------------------------------------------------------------
# Contract
# ---------------------------------------------------------------------------

class TestOpenCVSRBackendContract:
    def test_is_subclass_of_backend_interface(self):
        assert issubclass(OpenCVSRBackend, BackendInterface)

    def test_backend_type(self):
        assert OpenCVSRBackend().backend_type == "opencv_sr"


# ---------------------------------------------------------------------------
# initialize() — menggunakan model_path dari parameter
# ---------------------------------------------------------------------------

class TestInitialize:
    def test_uses_model_path_from_parameter(self, tmp_path):
        """initialize() harus memanggil readModel dengan model_path yang diberikan, bukan hardcoded."""
        model_file = tmp_path / "edsr_x2.pb"
        model_file.write_bytes(b"fake model content")

        mock_sr_impl = make_mock_sr_impl((16, 16, 3))
        mock_module = make_mock_dnn_superres_module(mock_sr_impl)

        backend = OpenCVSRBackend()
        with patch("inference.opencv_sr._import_dnn_superres", return_value=mock_module):
            backend.initialize(str(model_file), {"scale": 2, "algorithm": "edsr"})

        mock_sr_impl.readModel.assert_called_once_with(str(model_file))

    def test_uses_algorithm_from_config(self, tmp_path):
        """initialize() harus memanggil setModel dengan algorithm dari config."""
        model_file = tmp_path / "edsr_x4.pb"
        model_file.write_bytes(b"fake model content")

        mock_sr_impl = make_mock_sr_impl((32, 32, 3))
        mock_module = make_mock_dnn_superres_module(mock_sr_impl)

        backend = OpenCVSRBackend()
        with patch("inference.opencv_sr._import_dnn_superres", return_value=mock_module):
            backend.initialize(str(model_file), {"scale": 4, "algorithm": "edsr"})

        mock_sr_impl.setModel.assert_called_once_with("edsr", 4)

    def test_does_not_use_hardcoded_path(self, tmp_path):
        """initialize() tidak boleh menggunakan path hardcoded."""
        custom_path = tmp_path / "my_custom_model.pb"
        custom_path.write_bytes(b"fake model content")

        mock_sr_impl = make_mock_sr_impl((16, 16, 3))
        mock_module = make_mock_dnn_superres_module(mock_sr_impl)

        backend = OpenCVSRBackend()
        with patch("inference.opencv_sr._import_dnn_superres", return_value=mock_module):
            backend.initialize(str(custom_path), {"scale": 2, "algorithm": "edsr"})

        # readModel harus dipanggil dengan path yang diberikan persis
        call_args = mock_sr_impl.readModel.call_args[0][0]
        assert call_args == str(custom_path)

    def test_raises_file_not_found_for_nonexistent_path(self):
        """initialize() harus raise FileNotFoundError jika model_path tidak ada."""
        mock_sr_impl = make_mock_sr_impl((16, 16, 3))
        mock_module = make_mock_dnn_superres_module(mock_sr_impl)

        backend = OpenCVSRBackend()
        with patch("inference.opencv_sr._import_dnn_superres", return_value=mock_module):
            with pytest.raises(FileNotFoundError):
                backend.initialize("/nonexistent/path/model.pb", {"scale": 2})

    def test_file_not_found_error_mentions_path(self):
        """FileNotFoundError harus menyebutkan path yang dicari."""
        mock_sr_impl = make_mock_sr_impl((16, 16, 3))
        mock_module = make_mock_dnn_superres_module(mock_sr_impl)

        backend = OpenCVSRBackend()
        with patch("inference.opencv_sr._import_dnn_superres", return_value=mock_module):
            with pytest.raises(FileNotFoundError, match="/nonexistent/path/model.pb"):
                backend.initialize("/nonexistent/path/model.pb", {"scale": 2})

    def test_raises_runtime_error_when_dnn_superres_unavailable(self, tmp_path):
        """initialize() harus raise RuntimeError jika cv2.dnn_superres tidak tersedia."""
        model_file = tmp_path / "model.pb"
        model_file.write_bytes(b"fake")

        backend = OpenCVSRBackend()
        with patch("inference.opencv_sr._import_dnn_superres", side_effect=ImportError("No module")):
            with pytest.raises(RuntimeError, match="opencv-contrib-python"):
                backend.initialize(str(model_file), {"scale": 2})

    def test_sets_scale_from_config(self, tmp_path):
        """initialize() harus menyimpan scale dari config."""
        model_file = tmp_path / "model.pb"
        model_file.write_bytes(b"fake")

        mock_sr_impl = make_mock_sr_impl((32, 32, 3))
        mock_module = make_mock_dnn_superres_module(mock_sr_impl)

        backend = OpenCVSRBackend()
        with patch("inference.opencv_sr._import_dnn_superres", return_value=mock_module):
            backend.initialize(str(model_file), {"scale": 4, "algorithm": "edsr"})

        assert backend._scale == 4

    def test_default_scale_is_2_when_not_in_config(self, tmp_path):
        """Jika 'scale' tidak ada di config, default ke 2."""
        model_file = tmp_path / "model.pb"
        model_file.write_bytes(b"fake")

        mock_sr_impl = make_mock_sr_impl((16, 16, 3))
        mock_module = make_mock_dnn_superres_module(mock_sr_impl)

        backend = OpenCVSRBackend()
        with patch("inference.opencv_sr._import_dnn_superres", return_value=mock_module):
            backend.initialize(str(model_file), {})

        assert backend._scale == 2


# ---------------------------------------------------------------------------
# run() — output dimensions
# ---------------------------------------------------------------------------

class TestRun:
    def test_output_dimensions_correct_for_scale_2(self, tmp_path):
        """run() harus menghasilkan output (H*2, W*2, C) untuk scale 2."""
        h, w, c = 8, 10, 3
        backend, _ = setup_initialized_backend(tmp_path, scale=2, output_h=h * 2, output_w=w * 2, c=c)

        output = backend.run(make_input(h, w, c))
        assert output.shape == (h * 2, w * 2, c)

    def test_output_dimensions_correct_for_scale_4(self, tmp_path):
        """run() harus menghasilkan output (H*4, W*4, C) untuk scale 4."""
        h, w, c = 6, 8, 3
        backend, _ = setup_initialized_backend(tmp_path, scale=4, output_h=h * 4, output_w=w * 4, c=c)

        output = backend.run(make_input(h, w, c))
        assert output.shape == (h * 4, w * 4, c)

    def test_output_dtype_is_float32(self, tmp_path):
        """run() harus mengembalikan float32."""
        h, w, c = 4, 4, 3
        backend, _ = setup_initialized_backend(tmp_path, scale=2, output_h=h * 2, output_w=w * 2, c=c)

        output = backend.run(make_input(h, w, c))
        assert output.dtype == np.float32

    def test_output_range_is_0_to_1(self, tmp_path):
        """run() harus mengembalikan nilai dalam range [0, 1]."""
        h, w, c = 4, 4, 3
        backend, mock_sr_impl = setup_initialized_backend(tmp_path, scale=2, output_h=h * 2, output_w=w * 2, c=c)

        # Override upsample untuk mengembalikan nilai uint8 penuh
        mock_sr_impl.upsample.return_value = np.full((h * 2, w * 2, c), 200, dtype=np.uint8)

        output = backend.run(make_input(h, w, c))
        assert output.min() >= 0.0
        assert output.max() <= 1.0

    def test_raises_dimension_mismatch_error_when_output_wrong_shape(self, tmp_path):
        """run() harus raise DimensionMismatchError jika output shape tidak sesuai scale."""
        h, w, c = 8, 8, 3
        backend, mock_sr_impl = setup_initialized_backend(tmp_path, scale=2, output_h=h * 2, output_w=w * 2, c=c)

        # Override upsample untuk mengembalikan shape yang salah (sama dengan input, bukan 2x)
        mock_sr_impl.upsample.return_value = np.zeros((h, w, c), dtype=np.uint8)

        with pytest.raises(DimensionMismatchError) as exc_info:
            backend.run(make_input(h, w, c))

        error_msg = str(exc_info.value)
        assert "expected" in error_msg.lower()

    def test_dimension_mismatch_error_mentions_expected_and_actual(self, tmp_path):
        """DimensionMismatchError harus menyebutkan expected dan actual dimensions."""
        h, w, c = 8, 8, 3
        backend, mock_sr_impl = setup_initialized_backend(tmp_path, scale=2, output_h=h * 2, output_w=w * 2, c=c)

        mock_sr_impl.upsample.return_value = np.zeros((h, w, c), dtype=np.uint8)

        with pytest.raises(DimensionMismatchError) as exc_info:
            backend.run(make_input(h, w, c))

        error_msg = str(exc_info.value)
        # Harus menyebutkan scale factor
        assert "2" in error_msg
        # Harus menyebutkan expected shape
        assert str(h * 2) in error_msg or "expected" in error_msg.lower()

    def test_raises_runtime_error_if_not_initialized(self):
        """run() harus raise RuntimeError jika initialize() belum dipanggil."""
        backend = OpenCVSRBackend()
        with pytest.raises(RuntimeError, match="initialize"):
            backend.run(make_input())

    def test_upsample_called_with_uint8_input(self, tmp_path):
        """run() harus mengkonversi input float32 ke uint8 sebelum memanggil upsample."""
        h, w, c = 4, 4, 3
        backend, mock_sr_impl = setup_initialized_backend(tmp_path, scale=2, output_h=h * 2, output_w=w * 2, c=c)

        backend.run(make_input(h, w, c))

        call_args = mock_sr_impl.upsample.call_args[0][0]
        assert call_args.dtype == np.uint8


# ---------------------------------------------------------------------------
# unload()
# ---------------------------------------------------------------------------

class TestUnload:
    def test_unload_sets_sr_to_none(self, tmp_path):
        backend, _ = setup_initialized_backend(tmp_path, scale=2, output_h=16, output_w=16)

        assert backend._sr is not None
        backend.unload()
        assert backend._sr is None

    def test_run_raises_after_unload(self, tmp_path):
        """Setelah unload(), run() harus raise RuntimeError."""
        backend, _ = setup_initialized_backend(tmp_path, scale=2, output_h=16, output_w=16)
        backend.unload()

        with pytest.raises(RuntimeError, match="initialize"):
            backend.run(make_input())


# ---------------------------------------------------------------------------
# is_available()
# ---------------------------------------------------------------------------

class TestIsAvailable:
    def test_returns_false_when_dnn_superres_not_importable(self):
        """is_available() harus return False jika cv2.dnn_superres tidak bisa diimport."""
        backend = OpenCVSRBackend()
        with patch("inference.opencv_sr._import_dnn_superres", side_effect=ImportError):
            result = backend.is_available()
        assert result is False

    def test_returns_false_when_attribute_error(self):
        """is_available() harus return False jika terjadi AttributeError."""
        backend = OpenCVSRBackend()
        with patch("inference.opencv_sr._import_dnn_superres", side_effect=AttributeError):
            result = backend.is_available()
        assert result is False

    def test_returns_true_when_dnn_superres_importable(self):
        """is_available() harus return True jika cv2.dnn_superres berhasil diimport."""
        backend = OpenCVSRBackend()
        mock_module = MagicMock()
        with patch("inference.opencv_sr._import_dnn_superres", return_value=mock_module):
            result = backend.is_available()
        assert result is True

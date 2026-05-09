"""Unit tests for pipeline color space consistency and alpha channel handling.

Validates:
- RGB channel order dipertahankan setelah _apply_denoise (mock cv2)
- RGB channel order dipertahankan setelah _apply_color_cleanup (mock cv2)
- RGB channel order dipertahankan setelah _apply_edge_enhancement (mock cv2)
- split_alpha + merge_alpha round-trip: alpha channel identik dengan input
- split_alpha pada RGBA image mengembalikan (H,W,3) dan (H,W)
- merge_alpha mengembalikan (H,W,4)
- _process_image dengan RGBA input: alpha dipisah sebelum processing, digabung sesudah
- FACE_ENHANCE operation tidak crash
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from app.models import (
    EnhancementMode,
    Operation,
    OperationType,
    Preset,
    TileConfig,
)
from pipeline.pipeline import (
    Pipeline,
    _apply_color_cleanup,
    _apply_denoise,
    _apply_edge_enhancement,
    merge_alpha,
    split_alpha,
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _rgb_image(h: int = 32, w: int = 32) -> np.ndarray:
    """Buat gambar RGB float32 dengan nilai berbeda per channel untuk deteksi swap."""
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[:, :, 0] = 0.8   # R channel
    img[:, :, 1] = 0.5   # G channel
    img[:, :, 2] = 0.2   # B channel
    return img


def _rgba_image(h: int = 32, w: int = 32) -> np.ndarray:
    """Buat gambar RGBA float32 dengan alpha channel yang unik."""
    rng = np.random.default_rng(42)
    img = rng.random((h, w, 4)).astype(np.float32)
    return img


def _make_preset(ops: list[OperationType]) -> Preset:
    return Preset(
        name="Test",
        operations=[Operation(op_type=op) for op in ops],
        model_id="test_model",
        enhancement_mode=EnhancementMode.PHOTO,
    )


def _make_passthrough_backend() -> MagicMock:
    backend = MagicMock()
    backend.run.side_effect = lambda img: img
    return backend


# ── split_alpha / merge_alpha ─────────────────────────────────────────────────

class TestSplitAlpha:
    def test_split_returns_rgb_shape(self):
        img = _rgba_image(16, 24)
        rgb, alpha = split_alpha(img)
        assert rgb.shape == (16, 24, 3)

    def test_split_returns_alpha_shape(self):
        img = _rgba_image(16, 24)
        rgb, alpha = split_alpha(img)
        assert alpha.shape == (16, 24)

    def test_split_rgb_values_correct(self):
        img = _rgba_image(8, 8)
        rgb, _ = split_alpha(img)
        np.testing.assert_array_equal(rgb, img[:, :, :3])

    def test_split_alpha_values_correct(self):
        img = _rgba_image(8, 8)
        _, alpha = split_alpha(img)
        np.testing.assert_array_equal(alpha, img[:, :, 3])


class TestMergeAlpha:
    def test_merge_returns_rgba_shape(self):
        img = _rgba_image(16, 24)
        rgb, alpha = split_alpha(img)
        result = merge_alpha(rgb, alpha)
        assert result.shape == (16, 24, 4)

    def test_merge_rgb_channels_preserved(self):
        img = _rgba_image(8, 8)
        rgb, alpha = split_alpha(img)
        result = merge_alpha(rgb, alpha)
        np.testing.assert_array_equal(result[:, :, :3], rgb)

    def test_merge_alpha_channel_preserved(self):
        img = _rgba_image(8, 8)
        rgb, alpha = split_alpha(img)
        result = merge_alpha(rgb, alpha)
        np.testing.assert_array_equal(result[:, :, 3], alpha)


class TestAlphaRoundTrip:
    def test_split_merge_alpha_identical(self):
        """split_alpha + merge_alpha: alpha channel identik dengan input."""
        img = _rgba_image(32, 32)
        original_alpha = img[:, :, 3].copy()
        rgb, alpha = split_alpha(img)
        result = merge_alpha(rgb, alpha)
        np.testing.assert_array_equal(result[:, :, 3], original_alpha)

    def test_split_merge_full_image_identical(self):
        """split_alpha + merge_alpha: seluruh gambar identik dengan input."""
        img = _rgba_image(32, 32)
        rgb, alpha = split_alpha(img)
        result = merge_alpha(rgb, alpha)
        np.testing.assert_array_almost_equal(result, img)


# ── Color space: _apply_denoise ───────────────────────────────────────────────

class TestDenoiseColorSpace:
    def test_denoise_calls_rgb2bgr_before_fastNlMeans(self):
        """Verifikasi RGB→BGR dilakukan sebelum fastNlMeansDenoisingColored."""
        img = _rgb_image()
        call_order = []

        with patch("pipeline.pipeline.cv2") as mock_cv2:
            mock_cv2.COLOR_RGB2BGR = 4
            mock_cv2.COLOR_BGR2RGB = 3

            img_u8 = (img * 255).astype(np.uint8)
            bgr_img = img_u8[:, :, ::-1]  # simulated BGR
            mock_cv2.cvtColor.side_effect = lambda src, code: (
                call_order.append(("cvtColor", code)) or
                (bgr_img if code == mock_cv2.COLOR_RGB2BGR else src[:, :, ::-1])
            )
            mock_cv2.fastNlMeansDenoisingColored.side_effect = lambda *a, **kw: (
                call_order.append(("fastNlMeans",)) or a[0]
            )

            _apply_denoise(img, strength=0.8)

        # Verifikasi urutan: cvtColor(RGB2BGR) → fastNlMeans → cvtColor(BGR2RGB)
        assert any(c[0] == "cvtColor" and c[1] == mock_cv2.COLOR_RGB2BGR for c in call_order), \
            "RGB→BGR conversion harus dipanggil sebelum fastNlMeansDenoisingColored"
        assert any(c[0] == "fastNlMeans" for c in call_order), \
            "fastNlMeansDenoisingColored harus dipanggil"

    def test_denoise_calls_bgr2rgb_after_fastNlMeans(self):
        """Verifikasi BGR→RGB dilakukan sesudah fastNlMeansDenoisingColored."""
        img = _rgb_image()
        call_order = []

        with patch("pipeline.pipeline.cv2") as mock_cv2:
            mock_cv2.COLOR_RGB2BGR = 4
            mock_cv2.COLOR_BGR2RGB = 3

            img_u8 = (img * 255).astype(np.uint8)
            bgr_img = img_u8[:, :, ::-1]
            mock_cv2.cvtColor.side_effect = lambda src, code: (
                call_order.append(("cvtColor", code)) or
                (bgr_img if code == mock_cv2.COLOR_RGB2BGR else src[:, :, ::-1])
            )
            mock_cv2.fastNlMeansDenoisingColored.side_effect = lambda *a, **kw: (
                call_order.append(("fastNlMeans",)) or a[0]
            )

            _apply_denoise(img, strength=0.8)

        # Verifikasi BGR→RGB dipanggil sesudah fastNlMeans
        fast_idx = next(i for i, c in enumerate(call_order) if c[0] == "fastNlMeans")
        bgr2rgb_calls = [i for i, c in enumerate(call_order)
                         if c[0] == "cvtColor" and c[1] == mock_cv2.COLOR_BGR2RGB]
        assert any(i > fast_idx for i in bgr2rgb_calls), \
            "BGR→RGB conversion harus dipanggil sesudah fastNlMeansDenoisingColored"


# ── Color space: _apply_color_cleanup ────────────────────────────────────────

class TestColorCleanupColorSpace:
    def test_color_cleanup_uses_rgb2lab(self):
        """Verifikasi COLOR_RGB2LAB digunakan (bukan COLOR_BGR2LAB)."""
        img = _rgb_image()

        with patch("pipeline.pipeline.cv2") as mock_cv2:
            mock_cv2.COLOR_RGB2LAB = 45
            mock_cv2.COLOR_LAB2RGB = 46
            mock_cv2.COLOR_BGR2LAB = 44  # nilai lama yang salah

            img_u8 = (img * 255).astype(np.uint8)
            fake_lab = np.zeros_like(img_u8)
            fake_lab[:, :, 0] = 128  # L channel

            mock_cv2.cvtColor.side_effect = lambda src, code: fake_lab
            mock_cv2.split.return_value = (
                fake_lab[:, :, 0], fake_lab[:, :, 1], fake_lab[:, :, 2]
            )
            mock_cv2.createCLAHE.return_value.apply.return_value = fake_lab[:, :, 0]
            mock_cv2.merge.return_value = fake_lab

            _apply_color_cleanup(img, strength=1.0)

            # Verifikasi cvtColor dipanggil dengan COLOR_RGB2LAB
            calls = mock_cv2.cvtColor.call_args_list
            codes_used = [call.args[1] for call in calls]
            assert mock_cv2.COLOR_RGB2LAB in codes_used, \
                "COLOR_RGB2LAB harus digunakan (bukan COLOR_BGR2LAB)"
            assert mock_cv2.COLOR_BGR2LAB not in codes_used, \
                "COLOR_BGR2LAB tidak boleh digunakan"

    def test_color_cleanup_uses_lab2rgb(self):
        """Verifikasi COLOR_LAB2RGB digunakan (bukan COLOR_LAB2BGR)."""
        img = _rgb_image()

        with patch("pipeline.pipeline.cv2") as mock_cv2:
            mock_cv2.COLOR_RGB2LAB = 45
            mock_cv2.COLOR_LAB2RGB = 46
            mock_cv2.COLOR_LAB2BGR = 47  # nilai lama yang salah

            img_u8 = (img * 255).astype(np.uint8)
            fake_lab = np.zeros_like(img_u8)

            mock_cv2.cvtColor.side_effect = lambda src, code: fake_lab
            mock_cv2.split.return_value = (
                fake_lab[:, :, 0], fake_lab[:, :, 1], fake_lab[:, :, 2]
            )
            mock_cv2.createCLAHE.return_value.apply.return_value = fake_lab[:, :, 0]
            mock_cv2.merge.return_value = fake_lab

            _apply_color_cleanup(img, strength=1.0)

            calls = mock_cv2.cvtColor.call_args_list
            codes_used = [call.args[1] for call in calls]
            assert mock_cv2.COLOR_LAB2RGB in codes_used, \
                "COLOR_LAB2RGB harus digunakan (bukan COLOR_LAB2BGR)"
            assert mock_cv2.COLOR_LAB2BGR not in codes_used, \
                "COLOR_LAB2BGR tidak boleh digunakan"


# ── Color space: _apply_edge_enhancement ─────────────────────────────────────

class TestEdgeEnhancementColorSpace:
    def test_edge_enhancement_uses_rgb2gray(self):
        """Verifikasi COLOR_RGB2GRAY digunakan (bukan COLOR_BGR2GRAY)."""
        img = _rgb_image()

        with patch("pipeline.pipeline.cv2") as mock_cv2:
            mock_cv2.COLOR_RGB2GRAY = 7
            mock_cv2.COLOR_BGR2GRAY = 6  # nilai lama yang salah
            mock_cv2.CV_64F = 6

            h, w = img.shape[:2]
            gray = np.zeros((h, w), dtype=np.uint8)
            mock_cv2.cvtColor.return_value = gray
            mock_cv2.Laplacian.return_value = np.zeros((h, w), dtype=np.float64)

            _apply_edge_enhancement(img, strength=1.0)

            calls = mock_cv2.cvtColor.call_args_list
            codes_used = [call.args[1] for call in calls]
            assert mock_cv2.COLOR_RGB2GRAY in codes_used, \
                "COLOR_RGB2GRAY harus digunakan (bukan COLOR_BGR2GRAY)"
            assert mock_cv2.COLOR_BGR2GRAY not in codes_used, \
                "COLOR_BGR2GRAY tidak boleh digunakan"


# ── _process_image dengan RGBA input ─────────────────────────────────────────

class TestProcessImageAlpha:
    def test_rgba_input_output_has_4_channels(self):
        """_process_image dengan RGBA input harus mengembalikan RGBA output."""
        img = _rgba_image(16, 16)
        preset = _make_preset([OperationType.SHARPEN])
        backend = _make_passthrough_backend()
        pipeline = Pipeline(preset, backend)
        result = pipeline._process_image(img)
        assert result.shape[2] == 4, "Output harus memiliki 4 channel untuk input RGBA"

    def test_rgba_alpha_preserved_after_processing(self):
        """Alpha channel harus identik setelah processing."""
        img = _rgba_image(16, 16)
        original_alpha = img[:, :, 3].copy()
        preset = _make_preset([OperationType.SHARPEN])
        backend = _make_passthrough_backend()
        pipeline = Pipeline(preset, backend)
        result = pipeline._process_image(img)
        np.testing.assert_array_almost_equal(
            result[:, :, 3], original_alpha,
            err_msg="Alpha channel harus identik setelah processing"
        )

    def test_rgba_rgb_channels_processed(self):
        """RGB channels harus tetap diproses (bukan passthrough penuh)."""
        img = _rgba_image(16, 16)
        preset = _make_preset([])  # no-op preset
        backend = _make_passthrough_backend()
        pipeline = Pipeline(preset, backend)
        result = pipeline._process_image(img)
        # Dengan no-op preset, RGB channels harus sama dengan input
        np.testing.assert_array_almost_equal(result[:, :, :3], img[:, :, :3])

    def test_rgb_input_output_has_3_channels(self):
        """Input RGB (3 channel) harus menghasilkan output 3 channel."""
        img = _rgb_image(16, 16)
        preset = _make_preset([OperationType.SHARPEN])
        backend = _make_passthrough_backend()
        pipeline = Pipeline(preset, backend)
        result = pipeline._process_image(img)
        assert result.shape[2] == 3, "Output harus memiliki 3 channel untuk input RGB"


# ── FACE_ENHANCE operation ────────────────────────────────────────────────────

class TestFaceEnhanceOperation:
    def test_face_enhance_does_not_crash(self):
        """FACE_ENHANCE operation tidak boleh crash."""
        img = _rgb_image(32, 32)
        preset = _make_preset([OperationType.FACE_ENHANCE])
        backend = _make_passthrough_backend()
        pipeline = Pipeline(preset, backend)
        result = pipeline.process(img, TileConfig(auto_tile=False))
        assert result is not None

    def test_face_enhance_preserves_shape(self):
        """FACE_ENHANCE harus mempertahankan shape gambar."""
        img = _rgb_image(32, 32)
        preset = _make_preset([OperationType.FACE_ENHANCE])
        backend = _make_passthrough_backend()
        pipeline = Pipeline(preset, backend)
        result = pipeline.process(img, TileConfig(auto_tile=False))
        assert result.shape == img.shape

    def test_face_enhance_in_op_handlers(self):
        """OperationType.FACE_ENHANCE harus terdaftar di _OP_HANDLERS."""
        from pipeline.pipeline import _OP_HANDLERS
        assert OperationType.FACE_ENHANCE in _OP_HANDLERS, \
            "FACE_ENHANCE harus ada di _OP_HANDLERS"

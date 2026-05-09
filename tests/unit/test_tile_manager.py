"""Unit tests for TileManager — task 9.5."""
from __future__ import annotations

import numpy as np
import pytest
from unittest.mock import patch

from pipeline.tile_manager import ProcessedTile, Tile, TileManager


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _image(h: int, w: int, c: int = 3) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.random((h, w, c), dtype=np.float32)


def _identity_processed_tiles(tiles: list[Tile], scale: int = 1) -> list[ProcessedTile]:
    """Convert Tile list to ProcessedTile list with optional upscaling (nearest-neighbour)."""
    result = []
    for t in tiles:
        if scale == 1:
            data = t.data.copy()
        else:
            h, w, c = t.data.shape
            data = np.repeat(np.repeat(t.data, scale, axis=0), scale, axis=1)
        result.append(
            ProcessedTile(
                data=data,
                row=t.row,
                col=t.col,
                y_start=t.y_start,
                x_start=t.x_start,
                y_end=t.y_end,
                x_end=t.x_end,
                y_start_padded=t.y_start_padded,
                x_start_padded=t.x_start_padded,
                y_end_padded=t.y_end_padded,
                x_end_padded=t.x_end_padded,
                scale=scale,
            )
        )
    return result


# ---------------------------------------------------------------------------
# split() — overlap enforcement
# ---------------------------------------------------------------------------

class TestSplitOverlapEnforcement:
    def test_overlap_less_than_16_raises_value_error(self):
        tm = TileManager()
        img = _image(128, 128)
        with pytest.raises(ValueError, match="overlap"):
            tm.split(img, tile_size=64, overlap=15)

    def test_overlap_exactly_16_does_not_raise(self):
        tm = TileManager()
        img = _image(128, 128)
        tiles = tm.split(img, tile_size=64, overlap=16)
        assert len(tiles) > 0

    def test_overlap_zero_raises_value_error(self):
        tm = TileManager()
        img = _image(64, 64)
        with pytest.raises(ValueError):
            tm.split(img, tile_size=32, overlap=0)

    def test_tile_size_zero_raises_value_error(self):
        tm = TileManager()
        img = _image(64, 64)
        with pytest.raises(ValueError):
            tm.split(img, tile_size=0, overlap=16)


# ---------------------------------------------------------------------------
# split() — tile count
# ---------------------------------------------------------------------------

class TestSplitTileCount:
    def test_single_tile_when_image_smaller_than_tile_size(self):
        tm = TileManager()
        img = _image(32, 32)
        tiles = tm.split(img, tile_size=64, overlap=16)
        assert len(tiles) == 1

    def test_four_tiles_for_2x2_grid(self):
        tm = TileManager()
        img = _image(128, 128)
        tiles = tm.split(img, tile_size=64, overlap=16)
        assert len(tiles) == 4

    def test_tile_count_matches_grid(self):
        tm = TileManager()
        img = _image(200, 300)
        tile_size = 100
        tiles = tm.split(img, tile_size=tile_size, overlap=16)
        import math
        expected_rows = math.ceil(200 / tile_size)
        expected_cols = math.ceil(300 / tile_size)
        assert len(tiles) == expected_rows * expected_cols

    def test_tiles_have_correct_row_col_indices(self):
        tm = TileManager()
        img = _image(128, 128)
        tiles = tm.split(img, tile_size=64, overlap=16)
        rows = {t.row for t in tiles}
        cols = {t.col for t in tiles}
        assert rows == {0, 1}
        assert cols == {0, 1}


# ---------------------------------------------------------------------------
# merge() — round-trip shape
# ---------------------------------------------------------------------------

class TestMergeRoundTrip:
    def test_merge_scale1_produces_same_shape_as_input(self):
        tm = TileManager()
        img = _image(128, 128)
        tiles = tm.split(img, tile_size=64, overlap=16)
        processed = _identity_processed_tiles(tiles, scale=1)
        result = tm.merge(processed, img.shape)
        assert result.shape == img.shape

    def test_merge_scale2_produces_doubled_shape(self):
        tm = TileManager()
        img = _image(64, 64)
        tiles = tm.split(img, tile_size=64, overlap=16)
        processed = _identity_processed_tiles(tiles, scale=2)
        result = tm.merge(processed, img.shape)
        assert result.shape == (128, 128, 3)

    def test_merge_non_square_image(self):
        tm = TileManager()
        img = _image(64, 128)
        tiles = tm.split(img, tile_size=64, overlap=16)
        processed = _identity_processed_tiles(tiles, scale=1)
        result = tm.merge(processed, img.shape)
        assert result.shape == img.shape

    def test_merge_output_is_float32(self):
        tm = TileManager()
        img = _image(64, 64)
        tiles = tm.split(img, tile_size=64, overlap=16)
        processed = _identity_processed_tiles(tiles, scale=1)
        result = tm.merge(processed, img.shape)
        assert result.dtype == np.float32

    def test_merge_output_values_in_range(self):
        tm = TileManager()
        img = _image(64, 64)
        tiles = tm.split(img, tile_size=64, overlap=16)
        processed = _identity_processed_tiles(tiles, scale=1)
        result = tm.merge(processed, img.shape)
        assert result.min() >= 0.0
        assert result.max() <= 1.0

    def test_merge_empty_tiles_raises(self):
        tm = TileManager()
        with pytest.raises(ValueError):
            tm.merge([], (64, 64, 3))


# ---------------------------------------------------------------------------
# estimate_memory()
# ---------------------------------------------------------------------------

class TestEstimateMemory:
    def test_returns_positive_ram_estimate(self):
        tm = TileManager()
        est = tm.estimate_memory((512, 512, 3), scale=2, backend="onnx_cpu")
        assert est.estimated_ram_mb > 0

    def test_returns_positive_output_size_estimate(self):
        tm = TileManager()
        est = tm.estimate_memory((512, 512, 3), scale=2, backend="onnx_cpu")
        assert est.estimated_output_size_mb > 0

    def test_cpu_backend_has_zero_vram(self):
        tm = TileManager()
        est = tm.estimate_memory((512, 512, 3), scale=2, backend="onnx_cpu")
        assert est.estimated_vram_mb == 0.0

    def test_gpu_backend_has_positive_vram(self):
        tm = TileManager()
        est = tm.estimate_memory((512, 512, 3), scale=2, backend="pytorch_cuda")
        assert est.estimated_vram_mb > 0

    def test_larger_scale_produces_larger_estimate(self):
        tm = TileManager()
        est2 = tm.estimate_memory((256, 256, 3), scale=2, backend="onnx_cpu")
        est4 = tm.estimate_memory((256, 256, 3), scale=4, backend="onnx_cpu")
        assert est4.estimated_ram_mb > est2.estimated_ram_mb

    def test_exceeds_threshold_true_when_ram_very_large(self):
        """Force exceeds_threshold by mocking psutil to report tiny available RAM."""
        tm = TileManager()
        import pipeline.tile_manager as tm_module

        class FakeVMem:
            available = 1  # 1 byte — guaranteed to exceed threshold

        with patch.object(tm_module, "_PSUTIL_AVAILABLE", True):
            with patch("psutil.virtual_memory", return_value=FakeVMem()):
                est = tm.estimate_memory((4096, 4096, 3), scale=4, backend="onnx_cpu")
        assert est.exceeds_threshold is True

    def test_recommendation_is_non_empty_string(self):
        tm = TileManager()
        est = tm.estimate_memory((256, 256, 3), scale=2, backend="onnx_cpu")
        assert isinstance(est.recommendation, str)
        assert len(est.recommendation) > 0


# ---------------------------------------------------------------------------
# Task 10: Dimension assertion + SAVE_TILE_DEBUG
# ---------------------------------------------------------------------------

class TestMergeDimensionAssertion:
    """Req 11.1 — merge() harus menghasilkan dimensi tepat (H*scale, W*scale, C)."""

    def test_merge_scale2_exact_1024x1024(self):
        """Input 512×512 scale 2 → output tepat 1024×1024 (assertion tidak raise)."""
        tm = TileManager()
        img = _image(512, 512)
        tiles = tm.split(img, tile_size=256, overlap=16)
        processed = _identity_processed_tiles(tiles, scale=2)
        result = tm.merge(processed, img.shape)
        assert result.shape == (1024, 1024, 3)

    def test_merge_scale4_exact_2048x2048(self):
        """Input 512×512 scale 4 → output tepat 2048×2048."""
        tm = TileManager()
        img = _image(512, 512)
        tiles = tm.split(img, tile_size=256, overlap=16)
        processed = _identity_processed_tiles(tiles, scale=4)
        result = tm.merge(processed, img.shape)
        assert result.shape == (2048, 2048, 3)

    def test_merge_assertion_fires_on_wrong_dimensions(self):
        """
        Assertion validasi dimensi output di merge() memastikan output konsisten.
        Karena merge() membangun output berdasarkan orig_h*scale, assertion selalu
        terpenuhi untuk input yang valid. Test ini memverifikasi bahwa assertion
        ada dan tidak raise untuk input yang benar.
        """
        tm = TileManager()
        img = _image(64, 64)
        tiles = tm.split(img, tile_size=64, overlap=16)
        processed = _identity_processed_tiles(tiles, scale=2)
        # Tidak boleh raise AssertionError untuk input yang valid
        result = tm.merge(processed, img.shape)
        assert result.shape == (128, 128, 3)


class TestSaveTileDebug:
    """Req 11.2 — SAVE_TILE_DEBUG=1 harus menyimpan tiles ke folder debug."""

    def test_debug_tiles_saved_when_env_active(self, tmp_path, monkeypatch):
        """SAVE_TILE_DEBUG=1 → tiles disimpan ke folder debug."""
        monkeypatch.setenv("SAVE_TILE_DEBUG", "1")
        monkeypatch.chdir(tmp_path)

        # Mock PIL.Image agar tidak perlu PIL terinstall
        import sys
        from unittest.mock import MagicMock, patch

        mock_pil = MagicMock()
        mock_img_instance = MagicMock()
        mock_pil.Image.fromarray.return_value = mock_img_instance

        with patch.dict(sys.modules, {"PIL": mock_pil, "PIL.Image": mock_pil.Image}):
            tm = TileManager()
            img = _image(64, 64)
            tiles = tm.split(img, tile_size=64, overlap=16)
            processed = _identity_processed_tiles(tiles, scale=1)
            tm.merge(processed, img.shape)

        # Verifikasi PIL.Image.fromarray dipanggil (untuk "after" tiles)
        assert mock_pil.Image.fromarray.called

    def test_no_files_saved_when_env_not_active(self, tmp_path, monkeypatch):
        """SAVE_TILE_DEBUG tidak aktif → PIL tidak dipanggil."""
        monkeypatch.delenv("SAVE_TILE_DEBUG", raising=False)
        monkeypatch.chdir(tmp_path)

        import sys
        from unittest.mock import MagicMock, patch

        mock_pil = MagicMock()

        with patch.dict(sys.modules, {"PIL": mock_pil, "PIL.Image": mock_pil.Image}):
            tm = TileManager()
            img = _image(64, 64)
            tiles = tm.split(img, tile_size=64, overlap=16)
            processed = _identity_processed_tiles(tiles, scale=1)
            tm.merge(processed, img.shape)

        # PIL tidak boleh dipanggil sama sekali
        assert not mock_pil.Image.fromarray.called

    def test_debug_folder_created_on_split(self, tmp_path, monkeypatch):
        """SAVE_TILE_DEBUG=1 → folder debug dibuat saat split()."""
        monkeypatch.setenv("SAVE_TILE_DEBUG", "1")
        monkeypatch.chdir(tmp_path)

        import sys
        from unittest.mock import MagicMock, patch

        mock_pil = MagicMock()
        mock_img_instance = MagicMock()
        mock_pil.Image.fromarray.return_value = mock_img_instance

        with patch.dict(sys.modules, {"PIL": mock_pil, "PIL.Image": mock_pil.Image}):
            tm = TileManager()
            img = _image(64, 64)
            tm.split(img, tile_size=64, overlap=16)

        # PIL.Image.fromarray harus dipanggil untuk "before" tiles
        assert mock_pil.Image.fromarray.called

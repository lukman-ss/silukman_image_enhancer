"""TileManager — memecah gambar besar menjadi tiles dan menyatukan kembali dengan overlap blending."""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

import numpy as np

from app.models import MemoryEstimate

try:
    import psutil
    _PSUTIL_AVAILABLE = True
except ImportError:  # pragma: no cover
    _PSUTIL_AVAILABLE = False

# Minimum overlap yang diizinkan sesuai Req 10.5
_MIN_OVERLAP = 16

# Overhead multiplier per backend untuk estimasi RAM
_RAM_OVERHEAD = {
    "onnx_cpu": 3.0,
    "onnx_directml": 2.0,
    "pytorch_cuda": 2.0,
}

# VRAM multiplier untuk GPU backends
_VRAM_MULTIPLIER = {
    "onnx_cpu": 0.0,
    "onnx_directml": 1.5,
    "pytorch_cuda": 1.5,
}


@dataclass
class Tile:
    """Potongan gambar input dengan informasi posisi dan padding overlap."""

    data: np.ndarray          # float32 (H, W, C)
    row: int                  # indeks baris tile
    col: int                  # indeks kolom tile
    y_start: int              # start y di gambar asli (tanpa overlap)
    x_start: int              # start x di gambar asli (tanpa overlap)
    y_end: int                # end y di gambar asli (tanpa overlap)
    x_end: int                # end x di gambar asli (tanpa overlap)
    y_start_padded: int       # start y dengan overlap padding
    x_start_padded: int       # start x dengan overlap padding
    y_end_padded: int         # end y dengan overlap padding
    x_end_padded: int         # end x dengan overlap padding


@dataclass
class ProcessedTile:
    """Tile yang sudah diproses (mungkin sudah di-scale)."""

    data: np.ndarray          # processed tile (mungkin sudah di-scale)
    row: int
    col: int
    y_start: int
    x_start: int
    y_end: int
    x_end: int
    y_start_padded: int
    x_start_padded: int
    y_end_padded: int
    x_end_padded: int
    scale: int = 1            # scale factor yang diterapkan


def _build_weight_map(h: int, w: int, overlap: int) -> np.ndarray:
    """
    Buat weight map 2D (H, W) float32 dengan nilai 1.0 di tengah
    dan taper linear ke 0 di zona overlap di setiap tepi.

    Digunakan untuk blending seamless antar tile yang berdekatan.
    """
    weight = np.ones((h, w), dtype=np.float32)

    # Taper di tepi atas
    if overlap > 0 and h > overlap:
        ramp = np.linspace(0.0, 1.0, overlap, dtype=np.float32)
        weight[:overlap, :] *= ramp[:, np.newaxis]

    # Taper di tepi bawah
    if overlap > 0 and h > overlap:
        ramp = np.linspace(1.0, 0.0, overlap, dtype=np.float32)
        weight[-overlap:, :] *= ramp[:, np.newaxis]

    # Taper di tepi kiri
    if overlap > 0 and w > overlap:
        ramp = np.linspace(0.0, 1.0, overlap, dtype=np.float32)
        weight[:, :overlap] *= ramp[np.newaxis, :]

    # Taper di tepi kanan
    if overlap > 0 and w > overlap:
        ramp = np.linspace(1.0, 0.0, overlap, dtype=np.float32)
        weight[:, -overlap:] *= ramp[np.newaxis, :]

    return weight


def _save_tile_debug(
    tile_data: np.ndarray,
    folder: str,
    filename: str,
) -> None:
    """
    Simpan tile ke folder debug sebagai PNG.
    Menggunakan PIL (lazy import). Graceful degradation jika tidak tersedia.
    tile_data: float32 array (H, W, C) range [0, 1]
    """
    try:
        from PIL import Image as _PILImage  # lazy import

        os.makedirs(folder, exist_ok=True)
        # Konversi float32 [0,1] → uint8 [0,255]
        arr_uint8 = (np.clip(tile_data, 0.0, 1.0) * 255).astype(np.uint8)
        img = _PILImage.fromarray(arr_uint8)
        img.save(os.path.join(folder, filename))
    except Exception:  # pragma: no cover — graceful degradation
        pass


class TileManager:
    """
    Memecah gambar besar menjadi tiles, memproses tiap tile,
    lalu menyatukan kembali dengan overlap blending.

    Memenuhi:
    - Req 10.1: split gambar saat melebihi threshold RAM/VRAM
    - Req 10.2: reassemble tiles menjadi output seamless
    - Req 10.5: overlap blending minimum 16 pixel
    - Req 11.1: estimasi RAM, VRAM, dan output file size
    """

    def split(
        self,
        image: np.ndarray,
        tile_size: int,
        overlap: int = 16,
    ) -> list[Tile]:
        """
        Pecah gambar menjadi tiles dengan overlap padding.

        Args:
            image: float32 array shape (H, W, C), range [0, 1]
            tile_size: ukuran tile dalam pixel (lebar dan tinggi)
            overlap: jumlah pixel overlap antar tile (minimum 16)

        Returns:
            List of Tile objects, urutan row-major (kiri ke kanan, atas ke bawah)

        Raises:
            ValueError: jika overlap < 16 atau tile_size <= 0
        """
        if tile_size <= 0:
            raise ValueError(f"tile_size harus > 0, dapat: {tile_size}")
        if overlap < _MIN_OVERLAP:
            raise ValueError(
                f"overlap harus >= {_MIN_OVERLAP} pixel (Req 10.5), dapat: {overlap}"
            )

        h, w = image.shape[:2]
        tiles: list[Tile] = []

        # Hitung posisi awal setiap tile (tanpa overlap)
        row_starts = list(range(0, h, tile_size))
        col_starts = list(range(0, w, tile_size))

        # SAVE_TILE_DEBUG: siapkan folder debug jika env var aktif
        _debug_folder: str | None = None
        if os.environ.get("SAVE_TILE_DEBUG") == "1":
            import datetime
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            _debug_folder = os.path.join("debug", f"tiles_{ts}")

        for row_idx, y_start in enumerate(row_starts):
            y_end = min(y_start + tile_size, h)

            for col_idx, x_start in enumerate(col_starts):
                x_end = min(x_start + tile_size, w)

                # Hitung koordinat dengan overlap (clamp ke batas gambar)
                y_start_padded = max(0, y_start - overlap)
                x_start_padded = max(0, x_start - overlap)
                y_end_padded = min(h, y_end + overlap)
                x_end_padded = min(w, x_end + overlap)

                tile_data = image[
                    y_start_padded:y_end_padded,
                    x_start_padded:x_end_padded,
                ].copy()

                # SAVE_TILE_DEBUG: simpan tile "before" (sebelum processing)
                if _debug_folder is not None:
                    _save_tile_debug(
                        tile_data,
                        _debug_folder,
                        f"tile_r{row_idx}_c{col_idx}_before.png",
                    )

                tiles.append(
                    Tile(
                        data=tile_data,
                        row=row_idx,
                        col=col_idx,
                        y_start=y_start,
                        x_start=x_start,
                        y_end=y_end,
                        x_end=x_end,
                        y_start_padded=y_start_padded,
                        x_start_padded=x_start_padded,
                        y_end_padded=y_end_padded,
                        x_end_padded=x_end_padded,
                    )
                )

        return tiles

    def merge(
        self,
        tiles: list[ProcessedTile],
        original_shape: tuple,
    ) -> np.ndarray:
        """
        Gabungkan processed tiles menjadi gambar output penuh dengan linear blending.

        Scale factor disimpulkan dari rasio ukuran tile terhadap koordinat aslinya.
        Output shape: (H*scale, W*scale, C).

        Args:
            tiles: list ProcessedTile hasil processing
            original_shape: shape gambar asli (H, W, C) atau (H, W)

        Returns:
            float32 array shape (H*scale, W*scale, C)
        """
        if not tiles:
            raise ValueError("tiles tidak boleh kosong")

        # Inferensi scale dari tile pertama
        first = tiles[0]
        orig_tile_h = first.y_end_padded - first.y_start_padded
        orig_tile_w = first.x_end_padded - first.x_start_padded
        proc_h, proc_w = first.data.shape[:2]

        # Hitung scale (gunakan rata-rata untuk robustness)
        scale_h = proc_h / orig_tile_h if orig_tile_h > 0 else 1
        scale_w = proc_w / orig_tile_w if orig_tile_w > 0 else 1
        scale = round((scale_h + scale_w) / 2)
        scale = max(1, scale)

        orig_h = original_shape[0]
        orig_w = original_shape[1]
        channels = original_shape[2] if len(original_shape) > 2 else first.data.shape[2]

        out_h = orig_h * scale
        out_w = orig_w * scale

        # Akumulasi weighted sum dan total weight
        output = np.zeros((out_h, out_w, channels), dtype=np.float32)
        weight_acc = np.zeros((out_h, out_w), dtype=np.float32)

        # SAVE_TILE_DEBUG: siapkan folder debug jika env var aktif
        _debug_folder: str | None = None
        if os.environ.get("SAVE_TILE_DEBUG") == "1":
            import datetime
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            _debug_folder = os.path.join("debug", f"tiles_{ts}")

        for tile in tiles:
            # SAVE_TILE_DEBUG: simpan tile "after" (sesudah processing)
            if _debug_folder is not None:
                _save_tile_debug(
                    tile.data,
                    _debug_folder,
                    f"tile_r{tile.row}_c{tile.col}_after.png",
                )

            # Koordinat output (scaled)
            out_y_start = tile.y_start * scale
            out_x_start = tile.x_start * scale
            out_y_end = tile.y_end * scale
            out_x_end = tile.x_end * scale

            # Koordinat padded output (scaled)
            out_y_start_pad = tile.y_start_padded * scale
            out_x_start_pad = tile.x_start_padded * scale
            out_y_end_pad = tile.y_end_padded * scale
            out_x_end_pad = tile.x_end_padded * scale

            # Offset dalam tile data untuk region tanpa overlap
            local_y_start = out_y_start - out_y_start_pad
            local_x_start = out_x_start - out_x_start_pad
            local_y_end = local_y_start + (out_y_end - out_y_start)
            local_x_end = local_x_start + (out_x_end - out_x_start)

            # Clamp ke ukuran tile data aktual
            tile_h, tile_w = tile.data.shape[:2]
            local_y_end = min(local_y_end, tile_h)
            local_x_end = min(local_x_end, tile_w)

            # Overlap size dalam output space
            overlap_scaled = (tile.y_start - tile.y_start_padded) * scale

            # Buat weight map untuk seluruh tile (padded region)
            wmap = _build_weight_map(tile_h, tile_w, overlap_scaled)

            # Crop weight map ke region tanpa overlap
            wmap_crop = wmap[local_y_start:local_y_end, local_x_start:local_x_end]
            tile_crop = tile.data[local_y_start:local_y_end, local_x_start:local_x_end]

            # Pastikan dimensi channel konsisten
            if tile_crop.ndim == 2:
                tile_crop = tile_crop[:, :, np.newaxis]

            actual_h = local_y_end - local_y_start
            actual_w = local_x_end - local_x_start

            # Clamp output coordinates
            dst_y_end = min(out_y_start + actual_h, out_h)
            dst_x_end = min(out_x_start + actual_w, out_w)
            src_h = dst_y_end - out_y_start
            src_w = dst_x_end - out_x_start

            output[out_y_start:dst_y_end, out_x_start:dst_x_end] += (
                tile_crop[:src_h, :src_w] * wmap_crop[:src_h, :src_w, np.newaxis]
            )
            weight_acc[out_y_start:dst_y_end, out_x_start:dst_x_end] += (
                wmap_crop[:src_h, :src_w]
            )

        # Normalisasi: bagi dengan total weight (hindari division by zero)
        weight_safe = np.where(weight_acc > 0, weight_acc, np.float32(1.0))
        result = output / weight_safe[:, :, np.newaxis]

        final = np.clip(result, 0.0, 1.0).astype(np.float32)

        # Req 11.1: validasi dimensi output sesuai scale factor
        assert final.shape == (orig_h * scale, orig_w * scale, channels), (
            f"Tile merge dimension mismatch: expected "
            f"{(orig_h * scale, orig_w * scale, channels)}, got {final.shape}"
        )

        return final

    def estimate_memory(
        self,
        image_shape: tuple,
        scale: int,
        backend: str,
    ) -> MemoryEstimate:
        """
        Estimasi kebutuhan RAM, VRAM, dan ukuran file output sebelum processing.

        Args:
            image_shape: (H, W, C) gambar input
            scale: faktor upscale (1, 2, 4, 8)
            backend: "onnx_cpu" | "onnx_directml" | "pytorch_cuda"

        Returns:
            MemoryEstimate dengan estimasi dan rekomendasi
        """
        h, w, c = image_shape[0], image_shape[1], image_shape[2] if len(image_shape) > 2 else 3

        bytes_per_pixel = 4  # float32
        input_bytes = h * w * c * bytes_per_pixel
        output_bytes = h * scale * w * scale * c * bytes_per_pixel

        overhead_multiplier = _RAM_OVERHEAD.get(backend, 3.0)
        estimated_ram_bytes = input_bytes + output_bytes + (input_bytes * overhead_multiplier)
        estimated_ram_mb = estimated_ram_bytes / (1024 * 1024)

        vram_multiplier = _VRAM_MULTIPLIER.get(backend, 0.0)
        estimated_vram_mb = (output_bytes * vram_multiplier) / (1024 * 1024)

        # Estimasi ukuran file PNG: output_pixels * channels * 3 bytes
        output_pixels = h * scale * w * scale
        estimated_output_size_mb = (output_pixels * c * 3) / (1024 * 1024)

        # Cek apakah melebihi 80% RAM tersedia
        exceeds_threshold = False
        available_ram_mb = 0.0

        if _PSUTIL_AVAILABLE:
            try:
                available_ram_mb = psutil.virtual_memory().available / (1024 * 1024)
                exceeds_threshold = estimated_ram_mb > (available_ram_mb * 0.8)
            except Exception:  # pragma: no cover
                exceeds_threshold = False
        else:
            # Fallback: anggap 4GB tersedia jika psutil tidak ada
            available_ram_mb = 4096.0
            exceeds_threshold = estimated_ram_mb > (available_ram_mb * 0.8)

        recommendation = _build_recommendation(
            estimated_ram_mb=estimated_ram_mb,
            estimated_vram_mb=estimated_vram_mb,
            estimated_output_size_mb=estimated_output_size_mb,
            exceeds_threshold=exceeds_threshold,
            scale=scale,
            backend=backend,
        )

        return MemoryEstimate(
            estimated_ram_mb=round(estimated_ram_mb, 2),
            estimated_vram_mb=round(estimated_vram_mb, 2),
            estimated_output_size_mb=round(estimated_output_size_mb, 2),
            exceeds_threshold=exceeds_threshold,
            recommendation=recommendation,
        )


def _build_recommendation(
    estimated_ram_mb: float,
    estimated_vram_mb: float,
    estimated_output_size_mb: float,
    exceeds_threshold: bool,
    scale: int,
    backend: str,
) -> str:
    """Buat pesan rekomendasi yang mudah dibaca user."""
    parts: list[str] = [
        f"Estimasi RAM: {estimated_ram_mb:.0f} MB",
        f"Output file: {estimated_output_size_mb:.0f} MB",
    ]

    if estimated_vram_mb > 0:
        parts.append(f"VRAM: {estimated_vram_mb:.0f} MB")

    if exceeds_threshold:
        parts.append(
            "Peringatan: estimasi RAM melebihi 80% RAM tersedia. "
            "Aktifkan Auto Tile atau kurangi Scale Factor."
        )
    elif scale == 8:
        parts.append(
            "Scale 8x membutuhkan banyak memori. Pertimbangkan mengaktifkan Auto Tile."
        )
    else:
        parts.append("Memori cukup untuk memproses gambar ini.")

    return " | ".join(parts)

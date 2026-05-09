from __future__ import annotations

import numpy as np
from PIL import Image


def split_tiles(image: Image.Image, tile_size: int = 512, overlap: int = 64):
    width, height = image.size
    stride = max(1, tile_size - overlap)
    tiles = []

    for y in range(0, height, stride):
        for x in range(0, width, stride):
            x2 = min(x + tile_size, width)
            y2 = min(y + tile_size, height)
            tiles.append({
                "x": x,
                "y": y,
                "box": (x, y, x2, y2),
                "tile": image.crop((x, y, x2, y2)),
            })

    return tiles


def blend_tiles(original_size, enhanced_tiles, scale_factor: int):
    out_width = original_size[0] * scale_factor
    out_height = original_size[1] * scale_factor

    accumulator = np.zeros((out_height, out_width, 3), dtype=np.float32)
    weights = np.zeros((out_height, out_width, 1), dtype=np.float32)

    for item in enhanced_tiles:
        x = item["x"] * scale_factor
        y = item["y"] * scale_factor
        tile = np.asarray(item["enhanced_tile"]).astype(np.float32)
        h, w = tile.shape[:2]
        weight = np.ones((h, w, 1), dtype=np.float32)
        accumulator[y:y + h, x:x + w] += tile[:, :, :3] * weight
        weights[y:y + h, x:x + w] += weight

    output = accumulator / np.maximum(weights, 1e-6)
    return Image.fromarray(np.clip(output, 0, 255).astype(np.uint8))

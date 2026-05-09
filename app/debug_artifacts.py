"""Debug image artifact writers for enhancement comparisons."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from app.quality_scorer import (
    _calculate_edge_detail_delta,
    _calculate_sharpness_delta,
    _resize_for_comparison,
    _to_gray_float,
)

logger = logging.getLogger(__name__)


def _to_uint8(image: np.ndarray) -> np.ndarray:
    arr = image.astype(np.float32)
    if arr.max(initial=0) <= 1.5:
        arr = arr * 255.0
    return np.clip(arr, 0, 255).astype(np.uint8)


def _save(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = _to_uint8(image)
    if arr.ndim == 2:
        Image.fromarray(arr, mode="L").save(path)
    else:
        if arr.shape[2] == 4:
            Image.fromarray(arr, mode="RGBA").save(path)
        else:
            Image.fromarray(arr[:, :, :3], mode="RGB").save(path)


def _edge_map(image: np.ndarray) -> np.ndarray:
    gray = _to_gray_float(image)
    try:
        import cv2  # noqa: PLC0415

        return cv2.Canny(np.clip(gray, 0, 255).astype(np.uint8), 80, 160)
    except Exception:  # noqa: BLE001
        gy, gx = np.gradient(gray)
        mag = np.sqrt(gx * gx + gy * gy)
        return np.clip(mag / max(float(mag.max()), 1e-6) * 255.0, 0, 255)


def _sharpness_map(image: np.ndarray) -> np.ndarray:
    gray = _to_gray_float(image)
    try:
        import cv2  # noqa: PLC0415

        lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    except Exception:  # noqa: BLE001
        gy, gx = np.gradient(gray)
        lap = np.abs(gx) + np.abs(gy)
    return np.clip(lap / max(float(lap.max()), 1e-6) * 255.0, 0, 255)


def _artifact_map(image: np.ndarray) -> np.ndarray:
    gray = _to_gray_float(image)
    h, w = gray.shape
    result = np.zeros((h, w), dtype=np.float32)
    result[::8, :] = 255
    result[:, ::8] = 255
    return result


def _extract_center_crop(image: np.ndarray, crop_size: int = 512) -> np.ndarray:
    """Extract a center crop of ``crop_size`` × ``crop_size`` from ``image``.

    If the image is smaller than ``crop_size`` in either dimension the full
    image is returned unchanged.
    """
    h, w = image.shape[:2]
    if h <= crop_size and w <= crop_size:
        return image
    crop_h = min(crop_size, h)
    crop_w = min(crop_size, w)
    y0 = (h - crop_h) // 2
    x0 = (w - crop_w) // 2
    return image[y0 : y0 + crop_h, x0 : x0 + crop_w]


def _calculate_local_metrics(
    original: np.ndarray,
    enhanced: np.ndarray,
    crop_size: int = 512,
) -> dict[str, float]:
    """Compute quality metrics on the center crop region for focused validation.

    Extracts a ``crop_size`` × ``crop_size`` center crop from both *original*
    and *enhanced*, resizes the original crop to match the enhanced crop
    dimensions, then computes sharpness and edge-detail improvement percentages
    on the crop region.

    Args:
        original: Original image as a numpy array (H×W or H×W×C, float or uint8).
        enhanced: Enhanced image as a numpy array (H×W or H×W×C, float or uint8).
        crop_size: Side length of the square center crop (default 512).

    Returns:
        A dict with keys:
        - ``crop_sharpness_delta`` (float): sharpness improvement % on the crop.
        - ``crop_detail_delta`` (float): edge-detail improvement % on the crop.
        On failure, both values are 0.0.
    """
    _zero: dict[str, float] = {"crop_sharpness_delta": 0.0, "crop_detail_delta": 0.0}
    try:
        # --- extract center crops ---
        orig_crop = _extract_center_crop(original, crop_size)
        enh_crop = _extract_center_crop(enhanced, crop_size)

        # --- resize original crop to match enhanced crop dimensions ---
        enh_h, enh_w = enh_crop.shape[:2]
        if orig_crop.shape[:2] != (enh_h, enh_w):
            orig_crop = _resize_for_comparison(orig_crop, enh_h, enh_w, interpolation="cubic")

        # --- compute delta metrics on the crop region ---
        crop_sharpness_delta = _calculate_sharpness_delta(orig_crop, enh_crop)
        crop_detail_delta = _calculate_edge_detail_delta(orig_crop, enh_crop)

        return {
            "crop_sharpness_delta": float(crop_sharpness_delta),
            "crop_detail_delta": float(crop_detail_delta),
        }

    except Exception:  # noqa: BLE001
        logger.warning("Failed to calculate local metrics", exc_info=True)
        return _zero


def _generate_crop_comparison(
    original: np.ndarray,
    enhanced: np.ndarray,
    output_dir: str | Path,
    crop_size: int = 512,
) -> Optional[Path]:
    """Generate a side-by-side 1:1 crop comparison image.

    Extracts a ``crop_size`` × ``crop_size`` center crop from both *original*
    and *enhanced*, resizes the original crop to match the enhanced crop so
    the comparison is fair, then saves a side-by-side PNG (original left,
    enhanced right) as ``crop_comparison.png`` inside *output_dir*.

    Args:
        original: Original image as a numpy array (H×W or H×W×C, float or uint8).
        enhanced: Enhanced image as a numpy array (H×W or H×W×C, float or uint8).
        output_dir: Directory where ``crop_comparison.png`` will be saved.
        crop_size: Side length of the square center crop (default 512).

    Returns:
        Path to the saved ``crop_comparison.png``, or ``None`` on failure.
    """
    try:
        output_path = Path(output_dir)

        # --- extract center crops ---
        orig_crop = _extract_center_crop(original, crop_size)
        enh_crop = _extract_center_crop(enhanced, crop_size)

        # --- convert both to uint8 for PIL ---
        orig_u8 = _to_uint8(orig_crop)
        enh_u8 = _to_uint8(enh_crop)

        # --- resize original crop to match enhanced crop dimensions ---
        enh_h, enh_w = enh_u8.shape[:2]
        if orig_u8.shape[:2] != (enh_h, enh_w):
            orig_pil = Image.fromarray(orig_u8[:, :, :3] if orig_u8.ndim == 3 else orig_u8)
            orig_pil = orig_pil.resize((enh_w, enh_h), Image.LANCZOS)
            orig_u8 = np.array(orig_pil)

        # --- ensure both are 3-channel RGB for consistent side-by-side ---
        def _to_rgb(arr: np.ndarray) -> np.ndarray:
            if arr.ndim == 2:
                return np.stack([arr, arr, arr], axis=2)
            if arr.shape[2] == 4:
                return arr[:, :, :3]
            return arr[:, :, :3]

        orig_rgb = _to_rgb(orig_u8)
        enh_rgb = _to_rgb(enh_u8)

        # --- create side-by-side canvas ---
        canvas_h = enh_h
        canvas_w = orig_rgb.shape[1] + enh_rgb.shape[1]
        canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
        canvas[:, : orig_rgb.shape[1]] = orig_rgb
        canvas[:, orig_rgb.shape[1] :] = enh_rgb

        # --- save ---
        save_path = output_path / "crop_comparison.png"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(canvas, mode="RGB").save(save_path)
        return save_path

    except Exception:  # noqa: BLE001
        logger.warning("Failed to generate crop comparison", exc_info=True)
        return None


def _generate_visual_diff(
    original: np.ndarray,
    enhanced: np.ndarray,
    output_dir: str | Path,
) -> Optional[Path]:
    """Generate a color-coded difference map between *original* and *enhanced*.

    The original image is resized to match the enhanced image dimensions before
    computing the per-pixel difference in grayscale.  The resulting map uses:

    - **Green channel**: pixels where enhanced is brighter/sharper than original
      (improvement areas).
    - **Red channel**: pixels where enhanced is darker/worse than original
      (degradation areas).
    - **Blue channel**: neutral / no-change areas.

    The map is saved as ``visual_diff.png`` inside *output_dir*.

    Args:
        original: Original image as a numpy array (H×W or H×W×C, float or uint8).
        enhanced: Enhanced image as a numpy array (H×W or H×W×C, float or uint8).
        output_dir: Directory where ``visual_diff.png`` will be saved.

    Returns:
        Path to the saved ``visual_diff.png``, or ``None`` on failure.
    """
    try:
        output_path = Path(output_dir)

        # --- convert both images to uint8 ---
        orig_u8 = _to_uint8(original)
        enh_u8 = _to_uint8(enhanced)

        # --- resize original to match enhanced dimensions ---
        enh_h, enh_w = enh_u8.shape[:2]
        if orig_u8.shape[:2] != (enh_h, enh_w):
            orig_pil = Image.fromarray(
                orig_u8[:, :, :3] if orig_u8.ndim == 3 else orig_u8
            )
            orig_pil = orig_pil.resize((enh_w, enh_h), Image.LANCZOS)
            orig_u8 = np.array(orig_pil)

        # --- convert both to grayscale float for per-pixel difference ---
        orig_gray = _to_gray_float(orig_u8)
        enh_gray = _to_gray_float(enh_u8)

        # signed difference: positive = enhanced brighter, negative = enhanced darker
        diff = enh_gray.astype(np.float32) - orig_gray.astype(np.float32)

        # --- build color-coded RGB map ---
        diff_map = np.zeros((enh_h, enh_w, 3), dtype=np.uint8)

        # Green channel: improvement (enhanced > original)
        improvement = np.clip(diff, 0, None)
        improvement_norm = np.clip(improvement / max(float(improvement.max()), 1e-6) * 255.0, 0, 255).astype(np.uint8)
        diff_map[:, :, 1] = improvement_norm  # green

        # Red channel: degradation (enhanced < original)
        degradation = np.clip(-diff, 0, None)
        degradation_norm = np.clip(degradation / max(float(degradation.max()), 1e-6) * 255.0, 0, 255).astype(np.uint8)
        diff_map[:, :, 0] = degradation_norm  # red

        # Blue channel: neutral / no-change areas (where abs diff is small)
        abs_diff = np.abs(diff)
        threshold = max(float(abs_diff.max()), 1e-6) * 0.05  # 5% of max diff
        neutral_mask = abs_diff <= threshold
        diff_map[:, :, 2] = np.where(neutral_mask, 200, 0).astype(np.uint8)  # blue

        # --- save ---
        save_path = output_path / "visual_diff.png"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(diff_map, mode="RGB").save(save_path)
        return save_path

    except Exception:  # noqa: BLE001
        logger.warning("Failed to generate visual diff", exc_info=True)
        return None


def write_debug_artifacts(
    original: np.ndarray,
    enhanced: np.ndarray,
    debug_dir: str | Path,
) -> None:
    """Write comparison maps to ``debug_dir``."""
    debug_path = Path(debug_dir)
    baseline = _resize_for_comparison(
        original,
        enhanced.shape[0],
        enhanced.shape[1],
        interpolation="cubic",
    )
    diff = np.abs(_to_uint8(enhanced).astype(np.int16) - _to_uint8(baseline).astype(np.int16))
    diff = np.clip(diff * 4, 0, 255).astype(np.uint8)

    _save(debug_path / "original_resized_to_output.png", baseline)
    _save(debug_path / "enhanced_output.png", enhanced)
    _save(debug_path / "difference_map.png", diff)
    _save(debug_path / "edge_original.png", _edge_map(baseline))
    _save(debug_path / "edge_enhanced.png", _edge_map(enhanced))
    _save(debug_path / "sharpness_map.png", _sharpness_map(enhanced))
    _save(debug_path / "artifact_map.png", _artifact_map(enhanced))

    # Additive: generate 1:1 crop comparison for detailed validation (Req 2.10)
    _generate_crop_comparison(original, enhanced, debug_path)
    # Additive: generate color-coded visual diff map (Req 2.10)
    _generate_visual_diff(original, enhanced, debug_path)
    # Additive: compute crop-specific quality metrics and log them (Req 2.10)
    local_metrics = _calculate_local_metrics(original, enhanced)
    logger.debug(
        "Crop metrics — sharpness_delta: %.2f%%, detail_delta: %.2f%%",
        local_metrics["crop_sharpness_delta"],
        local_metrics["crop_detail_delta"],
    )


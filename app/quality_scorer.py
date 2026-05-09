"""Quality scoring for separating real enhancement from resize-only output."""
from __future__ import annotations

import numpy as np

from app.models import ProcessingMode, QualityReport


MAX_METRIC_SIDE = 2048


def _to_gray_float(image: np.ndarray) -> np.ndarray:
    img = image.astype(np.float32)
    if img.max(initial=0) <= 1.5:
        img = img * 255.0
    if img.ndim == 3:
        if img.shape[2] == 4:
            img = img[:, :, :3]
        return 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
    return img


def _resize_nearest(image: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    src_h, src_w = image.shape[:2]
    row_idx = np.clip((np.arange(target_h) * src_h / target_h).astype(int), 0, src_h - 1)
    col_idx = np.clip((np.arange(target_w) * src_w / target_w).astype(int), 0, src_w - 1)
    return image[np.ix_(row_idx, col_idx)]


def _resize_for_comparison(
    image: np.ndarray,
    target_h: int,
    target_w: int,
    interpolation: str = "area",
) -> np.ndarray:
    try:
        import cv2  # noqa: PLC0415

        interpolation_map = {
            "area": cv2.INTER_AREA,
            "linear": cv2.INTER_LINEAR,
            "cubic": cv2.INTER_CUBIC,
            "nearest": cv2.INTER_NEAREST,
        }
        return cv2.resize(
            image,
            (target_w, target_h),
            interpolation=interpolation_map.get(interpolation, cv2.INTER_AREA),
        )
    except Exception:  # noqa: BLE001
        return _resize_nearest(image, target_h, target_w)


def _limit_size(image: np.ndarray, max_side: int = MAX_METRIC_SIDE) -> np.ndarray:
    h, w = image.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return image
    ratio = max_side / longest
    return _resize_for_comparison(
        image,
        max(1, int(round(h * ratio))),
        max(1, int(round(w * ratio))),
        interpolation="area",
    )


def _sobel_energy(gray: np.ndarray) -> float:
    try:
        import cv2  # noqa: PLC0415

        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        return float(np.mean(gx * gx + gy * gy))
    except Exception:  # noqa: BLE001
        if gray.shape[0] < 3 or gray.shape[1] < 3:
            return 0.0
        gx = gray[1:-1, 2:] - gray[1:-1, :-2]
        gy = gray[2:, 1:-1] - gray[:-2, 1:-1]
        return float(np.mean(gx * gx + gy * gy))


def _laplacian_variance(gray: np.ndarray) -> float:
    try:
        import cv2  # noqa: PLC0415

        lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    except Exception:  # noqa: BLE001
        if gray.shape[0] < 3 or gray.shape[1] < 3:
            return 0.0
        center = gray[1:-1, 1:-1] * -4.0
        lap = center + gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:]
    return float(np.var(lap))


def _edge_density(gray: np.ndarray) -> float:
    try:
        import cv2  # noqa: PLC0415

        edges = cv2.Canny(np.clip(gray, 0, 255).astype(np.uint8), 80, 160)
        return float(np.mean(edges > 0))
    except Exception:  # noqa: BLE001
        energy = np.sqrt(max(_sobel_energy(gray), 0.0))
        return float(min(energy / 255.0, 1.0))


def _mad_noise(gray: np.ndarray) -> float:
    try:
        import cv2  # noqa: PLC0415

        blurred = cv2.GaussianBlur(gray, (5, 5), 1.0)
        residual = gray - blurred
    except Exception:  # noqa: BLE001
        if gray.shape[0] < 3 or gray.shape[1] < 3:
            return 0.0
        local = (
            gray[:-2, :-2] + gray[:-2, 1:-1] + gray[:-2, 2:]
            + gray[1:-1, :-2] + gray[1:-1, 1:-1] + gray[1:-1, 2:]
            + gray[2:, :-2] + gray[2:, 1:-1] + gray[2:, 2:]
        ) / 9.0
        residual = gray[1:-1, 1:-1] - local
    med = float(np.median(residual))
    return float(np.median(np.abs(residual - med)))


def _flat_region_noise(gray: np.ndarray) -> float:
    try:
        import cv2  # noqa: PLC0415

        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.sqrt(gx * gx + gy * gy)
        flat = grad < np.percentile(grad, 35)
        if not np.any(flat):
            return _mad_noise(gray)
        blurred = cv2.GaussianBlur(gray, (5, 5), 1.0)
        residual = np.abs(gray - blurred)
        return float(np.median(residual[flat]))
    except Exception:  # noqa: BLE001
        return _mad_noise(gray)


def _block_boundary_artifact(gray: np.ndarray, block_size: int = 8) -> float:
    h, w = gray.shape
    if h < block_size * 2 or w < block_size * 2:
        return 1.0

    row_diff = np.abs(gray[1:, :] - gray[:-1, :])
    col_diff = np.abs(gray[:, 1:] - gray[:, :-1])

    row_boundary = np.arange(1, h) % block_size == 0
    col_boundary = np.arange(1, w) % block_size == 0

    boundary = []
    non_boundary = []
    if np.any(row_boundary):
        boundary.append(float(np.mean(row_diff[row_boundary, :])))
        non_boundary.append(float(np.mean(row_diff[~row_boundary, :])))
    if np.any(col_boundary):
        boundary.append(float(np.mean(col_diff[:, col_boundary])))
        non_boundary.append(float(np.mean(col_diff[:, ~col_boundary])))

    base = float(np.mean(non_boundary)) if non_boundary else 0.0
    if base < 1e-6:
        return 1.0
    return float(np.mean(boundary) / base)


def _color_delta(before: np.ndarray, after_resized: np.ndarray) -> float:
    b = before.astype(np.float32)
    a = after_resized.astype(np.float32)
    if b.max(initial=0) <= 1.5:
        b *= 255.0
    if a.max(initial=0) <= 1.5:
        a *= 255.0
    if b.ndim == 3 and b.shape[2] == 4:
        b = b[:, :, :3]
    if a.ndim == 3 and a.shape[2] == 4:
        a = a[:, :, :3]
    return float(np.mean(np.abs(b - a)))


def _improvement_score(candidate: float, baseline: float, full_at: float = 0.35) -> float:
    """Map relative improvement to 0..10, with no-improvement pinned to zero."""
    if baseline < 1e-6:
        return 10.0 if candidate > 1e-6 else 0.0
    improvement = (candidate - baseline) / baseline
    return float(np.clip(improvement / full_at, 0.0, 1.0) * 10.0)


def _sharpness_improvement_score(gray_base: np.ndarray, gray_enh: np.ndarray) -> float:
    """Blend Tenengrad, Laplacian, and edge contrast into a stable score."""
    sobel_base = np.sqrt(max(_sobel_energy(gray_base), 0.0))
    sobel_enh = np.sqrt(max(_sobel_energy(gray_enh), 0.0))
    lap_base = np.sqrt(max(_laplacian_variance(gray_base), 0.0))
    lap_enh = np.sqrt(max(_laplacian_variance(gray_enh), 0.0))
    edge_base = _edge_density(gray_base)
    edge_enh = _edge_density(gray_enh)

    sobel_score = _improvement_score(sobel_enh, sobel_base, full_at=0.22)
    lap_score = _improvement_score(lap_enh, lap_base, full_at=0.28)
    edge_score = _improvement_score(edge_enh, edge_base, full_at=0.20)

    blended = sobel_score * 0.50 + lap_score * 0.40 + edge_score * 0.10
    return float(np.clip(max(blended, sobel_score * 0.75, lap_score * 0.75), 0.0, 10.0))


def calculate_detail_score(original: np.ndarray, enhanced: np.ndarray) -> float:
    h, w = enhanced.shape[:2]
    baseline = _resize_for_comparison(original, h, w, interpolation="cubic")
    baseline = _limit_size(baseline)
    enhanced_small = _limit_size(enhanced)
    if baseline.shape[:2] != enhanced_small.shape[:2]:
        baseline = _resize_for_comparison(baseline, *enhanced_small.shape[:2])

    gray_base = _to_gray_float(baseline)
    gray_enh = _to_gray_float(enhanced_small)
    hf_base = _laplacian_variance(gray_base) + (_edge_density(gray_base) * 1000.0)
    hf_enh = _laplacian_variance(gray_enh) + (_edge_density(gray_enh) * 1000.0)
    return _improvement_score(hf_enh, hf_base)


def calculate_sharpness_score(original: np.ndarray, enhanced: np.ndarray) -> float:
    h, w = enhanced.shape[:2]
    baseline = _resize_for_comparison(original, h, w, interpolation="cubic")
    baseline = _limit_size(baseline)
    enhanced_small = _limit_size(enhanced)
    if baseline.shape[:2] != enhanced_small.shape[:2]:
        baseline = _resize_for_comparison(baseline, *enhanced_small.shape[:2])

    output_res_score = _sharpness_improvement_score(
        _to_gray_float(baseline),
        _to_gray_float(enhanced_small),
    )

    orig_h, orig_w = original.shape[:2]
    enhanced_down = _resize_for_comparison(enhanced, orig_h, orig_w, interpolation="area")
    original_small = _limit_size(original)
    enhanced_down_small = _limit_size(enhanced_down)
    if original_small.shape[:2] != enhanced_down_small.shape[:2]:
        enhanced_down_small = _resize_for_comparison(
            enhanced_down_small,
            *original_small.shape[:2],
            interpolation="area",
        )

    native_res_score = _sharpness_improvement_score(
        _to_gray_float(original_small),
        _to_gray_float(enhanced_down_small),
    )

    return float(np.clip(max(output_res_score, native_res_score * 0.9), 0.0, 10.0))


def calculate_noise_score(original: np.ndarray, enhanced: np.ndarray) -> float:
    h, w = original.shape[:2]
    enhanced_down = _resize_for_comparison(enhanced, h, w, interpolation="area")
    before_noise = _flat_region_noise(_to_gray_float(_limit_size(original)))
    after_noise = _flat_region_noise(_to_gray_float(_limit_size(enhanced_down)))
    if before_noise < 1e-6:
        return 8.0 if after_noise < 1.0 else 5.0
    reduction = (before_noise - after_noise) / before_noise
    return float(np.clip(6.0 + reduction * 4.0, 0.0, 10.0))


def calculate_artifact_score(original: np.ndarray, enhanced: np.ndarray) -> float:
    del original
    gray = _to_gray_float(_limit_size(enhanced))
    if min(gray.shape[:2]) < 128:
        return 7.0
    blocking = _block_boundary_artifact(gray)
    blocking_penalty = max(0.0, blocking - 1.10) * 10.0
    return float(np.clip(10.0 - blocking_penalty, 0.0, 10.0))


def calculate_naturalness_score(original: np.ndarray, enhanced: np.ndarray) -> float:
    h, w = original.shape[:2]
    enhanced_down = _resize_for_comparison(enhanced, h, w, interpolation="area")
    color_diff = _color_delta(original, enhanced_down)

    baseline = _resize_for_comparison(original, enhanced.shape[0], enhanced.shape[1], "cubic")
    baseline = _limit_size(baseline)
    enhanced_small = _limit_size(enhanced)
    if baseline.shape[:2] != enhanced_small.shape[:2]:
        baseline = _resize_for_comparison(baseline, *enhanced_small.shape[:2])

    sharp_base = _sobel_energy(_to_gray_float(baseline))
    sharp_enh = _sobel_energy(_to_gray_float(enhanced_small))
    sharp_ratio = sharp_enh / max(sharp_base, 1e-6)

    score = 10.0
    if color_diff > 16.0:
        score -= min((color_diff - 16.0) / 6.0, 4.0)
    if sharp_ratio > 2.8:
        score -= min((sharp_ratio - 2.8) * 2.0, 4.0)
    if sharp_ratio < 0.65:
        score -= min((0.65 - sharp_ratio) * 4.0, 3.0)
    return float(np.clip(score, 0.0, 10.0))


def calculate_enhancement_score(scores: dict[str, float]) -> float:
    score = (
        scores["detail_score"] * 0.28
        + scores["sharpness_score"] * 0.28
        + scores["noise_score"] * 0.12
        + scores["artifact_score"] * 0.12
        + scores["naturalness_score"] * 0.12
        + scores["color_score"] * 0.08
    )
    return float(np.clip(score, 0.0, 10.0))


_VERDICT_RANK = {
    "FAILED": -2,
    "FAILED_FAKE_ENHANCEMENT": -2,
    "RESIZE_ONLY": -1,
    "UPSCALE_ONLY": -1,
    "AI_ENHANCED_LOW_QUALITY": 0,
    "WEAK": 0,
    "MODERATE": 1,
    "AI_ENHANCED": 2,
    "GOOD": 2,
    "STRONG": 3,
    # Backward-compatible names accepted by older tests/tools.
    "ACCEPTABLE": 1,
    "EXCELLENT": 3,
    # New verdicts for mode routing and face quality
    "AI_WRONG_MODE_FOR_PHOTO": -3,                  # worse than FAILED
    "AI_FACE_TOO_PLASTIC": -2,                      # same rank as FAILED
    "AI_PROCESSED_CLEANER_BUT_NOT_SHARPER": 0,      # same rank as WEAK
    "AI_PROCESSED_NOT_BETTER_THAN_RESIZE": -1,      # same rank as UPSCALE_ONLY
    "AI_ENHANCED_MODERATE": 1,                      # same rank as MODERATE
    "AI_ENHANCED_STRONG": 3,                        # same rank as STRONG
}


def _cap_verdict(verdict: str, max_verdict: str) -> str:
    if _VERDICT_RANK.get(verdict, 0) > _VERDICT_RANK.get(max_verdict, 0):
        return max_verdict
    return verdict


def _assign_verdict(enhancement_score: float) -> str:
    if enhancement_score < 2.0:
        return "WEAK"
    if enhancement_score < 4.0:
        return "MODERATE"
    if enhancement_score < 7.0:
        return "GOOD"
    return "STRONG"


def _calculate_sharpness_delta(before: np.ndarray, after: np.ndarray) -> float:
    """Calculate sharpness improvement as percentage delta.
    
    Compares sharpness metrics between original and enhanced images.
    Returns percentage improvement (e.g., 15.0 means 15% improvement).
    """
    h, w = after.shape[:2]
    baseline = _resize_for_comparison(before, h, w, interpolation="cubic")
    baseline = _limit_size(baseline)
    enhanced_small = _limit_size(after)
    if baseline.shape[:2] != enhanced_small.shape[:2]:
        baseline = _resize_for_comparison(baseline, *enhanced_small.shape[:2])
    
    gray_base = _to_gray_float(baseline)
    gray_enh = _to_gray_float(enhanced_small)
    
    # Calculate sharpness using Sobel energy
    sobel_base = np.sqrt(max(_sobel_energy(gray_base), 0.0))
    sobel_enh = np.sqrt(max(_sobel_energy(gray_enh), 0.0))
    
    if sobel_base < 1e-6:
        return 100.0 if sobel_enh > 1e-6 else 0.0
    
    delta = ((sobel_enh - sobel_base) / sobel_base) * 100.0
    return float(np.clip(delta, -100.0, 500.0))


def _calculate_edge_detail_delta(before: np.ndarray, after: np.ndarray) -> float:
    """Calculate edge detail improvement as percentage delta.
    
    Compares edge density and edge strength between original and enhanced.
    Returns percentage improvement (e.g., 20.0 means 20% improvement).
    """
    h, w = after.shape[:2]
    baseline = _resize_for_comparison(before, h, w, interpolation="cubic")
    baseline = _limit_size(baseline)
    enhanced_small = _limit_size(after)
    if baseline.shape[:2] != enhanced_small.shape[:2]:
        baseline = _resize_for_comparison(baseline, *enhanced_small.shape[:2])
    
    gray_base = _to_gray_float(baseline)
    gray_enh = _to_gray_float(enhanced_small)
    
    # Calculate edge density
    edge_base = _edge_density(gray_base)
    edge_enh = _edge_density(gray_enh)
    
    if edge_base < 1e-6:
        return 100.0 if edge_enh > 1e-6 else 0.0
    
    delta = ((edge_enh - edge_base) / edge_base) * 100.0
    return float(np.clip(delta, -100.0, 500.0))


def _calculate_texture_delta(before: np.ndarray, after: np.ndarray) -> float:
    """Calculate texture complexity improvement as percentage delta.
    
    Compares Laplacian variance (texture complexity) between original and enhanced.
    Returns percentage improvement (e.g., 25.0 means 25% improvement).
    """
    h, w = after.shape[:2]
    baseline = _resize_for_comparison(before, h, w, interpolation="cubic")
    baseline = _limit_size(baseline)
    enhanced_small = _limit_size(after)
    if baseline.shape[:2] != enhanced_small.shape[:2]:
        baseline = _resize_for_comparison(baseline, *enhanced_small.shape[:2])
    
    gray_base = _to_gray_float(baseline)
    gray_enh = _to_gray_float(enhanced_small)
    
    # Calculate texture complexity using Laplacian variance
    lap_base = _laplacian_variance(gray_base)
    lap_enh = _laplacian_variance(gray_enh)
    
    if lap_base < 1e-6:
        return 100.0 if lap_enh > 1e-6 else 0.0
    
    delta = ((lap_enh - lap_base) / lap_base) * 100.0
    return float(np.clip(delta, -100.0, 500.0))


def _assign_gated_verdict(
    enhancement_score: float,
    detail_score: float,
    sharpness_score: float,
    scale_factor: int,
    notes: list[str] | None = None,
    artifact_score: float = 10.0,
    naturalness_score: float = 10.0,
    is_real_enhancer: bool = True,
    fallback_used: bool = False,
    ai_model_switched: bool = False,
    sharpness_delta: float | None = None,
    edge_detail_delta: float | None = None,
    texture_delta: float | None = None,
    skin_texture_loss: float | None = None,
    face_naturalness: float | None = None,
    wrong_mode_detected: bool | None = None,
) -> str:
    """
    Assign verdict prioritizing measured quality improvement over model claims.
    
    Hierarchy:
    0. Anti-plastic face guard (highest priority — checked before all other logic)
    1. Primary criterion: delta metrics (sharpness_delta, edge_detail_delta, texture_delta)
    2. Secondary criterion: absolute scores (detail_score, sharpness_score)
    3. Tertiary criterion: model metadata (is_real_enhancer, fallback_used)
    """
    # ANTI-PLASTIC FACE GUARD: Check face quality metrics first
    # These guards take priority over all other verdict logic
    if wrong_mode_detected:
        if notes is not None:
            notes.append(
                "Wrong enhancement mode detected for this image type. "
                "Output blocked: AI_WRONG_MODE_FOR_PHOTO."
            )
        return "AI_WRONG_MODE_FOR_PHOTO"

    if skin_texture_loss is not None and skin_texture_loss > 5.5:
        if notes is not None:
            notes.append(
                f"Skin texture loss too high: {skin_texture_loss:.2f} > 5.5 threshold. "
                "Output blocked: AI_FACE_TOO_PLASTIC."
            )
        return "AI_FACE_TOO_PLASTIC"

    if face_naturalness is not None and face_naturalness < 7.5:
        if notes is not None:
            notes.append(
                f"Face naturalness too low: {face_naturalness:.2f} < 7.5 threshold. "
                "Output blocked: AI_FACE_TOO_PLASTIC."
            )
        return "AI_FACE_TOO_PLASTIC"

    # Add note for AI model switch (informational only)
    if ai_model_switched and notes is not None:
        notes.append("AI model was switched, but still using AI enhancement (not resize fallback).")

    # PRIMARY CRITERION: Delta metrics (measured improvement)
    # If delta metrics are available, use them as the primary decision factor
    if sharpness_delta is not None and edge_detail_delta is not None and texture_delta is not None:
        avg_delta = (sharpness_delta + edge_detail_delta + texture_delta) / 3.0
        
        # If all deltas < 5%, cap verdict at "WEAK" regardless of model claims
        if sharpness_delta < 5.0 and edge_detail_delta < 5.0 and texture_delta < 5.0:
            if notes is not None:
                notes.append(
                    f"All delta metrics below 5% (sharpness: {sharpness_delta:.1f}%, "
                    f"edge: {edge_detail_delta:.1f}%, texture: {texture_delta:.1f}%); "
                    "minimal improvement detected."
                )
            return "WEAK"
        
        # Assign base verdict from delta metrics
        if avg_delta < 5.0:
            verdict = "WEAK"
            if notes is not None:
                notes.append(f"Average delta {avg_delta:.1f}% indicates weak improvement.")
        elif avg_delta < 10.0:
            verdict = "MODERATE"
            if notes is not None:
                notes.append(f"Average delta {avg_delta:.1f}% indicates moderate improvement.")
        elif avg_delta < 20.0:
            verdict = "GOOD"
            if notes is not None:
                notes.append(f"Average delta {avg_delta:.1f}% indicates good improvement.")
        else:
            verdict = "STRONG"
            if notes is not None:
                notes.append(
                    f"Strong improvement detected (sharpness: {sharpness_delta:.1f}%, "
                    f"edge: {edge_detail_delta:.1f}%, texture: {texture_delta:.1f}%)."
                )
        
        # SECONDARY CRITERION: Absolute scores refine the verdict
        # Cap verdict based on absolute quality scores
        if detail_score < 2.0 or sharpness_score < 2.0:
            verdict = _cap_verdict(verdict, "WEAK")
            if notes is not None:
                notes.append("Absolute scores below 2.0; verdict capped at WEAK.")
        elif detail_score < 4.0 or sharpness_score < 4.0:
            verdict = _cap_verdict(verdict, "MODERATE")
            if notes is not None:
                notes.append("Absolute scores below 4.0; verdict capped at MODERATE.")
        elif detail_score < 6.5 or sharpness_score < 6.5:
            verdict = _cap_verdict(verdict, "GOOD")
            if notes is not None:
                notes.append("Absolute scores below 6.5; verdict capped at GOOD.")
        
        # Additional quality constraints
        if artifact_score < 5.0:
            verdict = _cap_verdict(verdict, "WEAK")
            if notes is not None:
                notes.append("Artifact score below 5.0; verdict capped at WEAK.")
        if naturalness_score < 6.0:
            verdict = _cap_verdict(verdict, "MODERATE")
            if notes is not None:
                notes.append("Naturalness score below 6.0; verdict capped at MODERATE.")
        
        return verdict
    
    # FALLBACK: If delta metrics are not available, use legacy logic
    # TERTIARY CRITERION: Model metadata (only when delta metrics unavailable)
    if not is_real_enhancer:
        if notes is not None:
            if fallback_used:
                notes.append("Fallback resize was used.")
            else:
                notes.append("Resize only mode used.")
            notes.append("Resolution changed, but no real visual enhancement was applied.")
        return "UPSCALE_ONLY"

    if scale_factor > 1 and detail_score <= 0.05 and sharpness_score <= 0.05:
        if notes is not None:
            notes.append(
                "Resolution changed, but no real detail or sharpness improvement detected."
            )
        return "UPSCALE_ONLY" if fallback_used else "WEAK"

    # Legacy verdict assignment based on enhancement_score
    if notes is not None:
        notes.append("Delta metrics unavailable; using legacy verdict logic based on absolute scores.")
    
    verdict = _assign_verdict(enhancement_score)

    if detail_score < 4.0 or sharpness_score < 4.0:
        verdict = _cap_verdict(verdict, "MODERATE")
        if notes is not None:
            notes.append("Detail or sharpness improvement is low; verdict capped.")
    elif detail_score < 6.5 or sharpness_score < 6.5:
        verdict = _cap_verdict(verdict, "GOOD")
        if notes is not None:
            notes.append("Detail or sharpness is below STRONG threshold; verdict capped at GOOD.")
    if artifact_score < 5.0:
        verdict = _cap_verdict(verdict, "WEAK")
        if notes is not None:
            notes.append("Artifact score is below 5.0; verdict capped at WEAK.")
    if naturalness_score < 6.0:
        verdict = _cap_verdict(verdict, "MODERATE")
        if notes is not None:
            notes.append("Naturalness score is below 6.0; verdict capped at MODERATE.")
    
    return verdict


class QualityScorer:
    """Compare original, interpolation baseline, and enhanced output."""

    def _coerce_processing_mode(
        self,
        processing_mode: ProcessingMode | str | None,
    ) -> ProcessingMode | None:
        if isinstance(processing_mode, ProcessingMode):
            return processing_mode
        if isinstance(processing_mode, str):
            try:
                return ProcessingMode(processing_mode)
            except ValueError:
                return None
        return None

    def score(
        self,
        before: np.ndarray,
        after: np.ndarray,
        scale_factor: int,
        model_type: str = "super_resolution",
        is_real_enhancer: bool = True,
        fallback_used: bool = False,
        ai_model_switched: bool = False,
        processing_mode: ProcessingMode | str | None = None,
        skin_texture_loss: float | None = None,
        face_naturalness: float | None = None,
        wrong_mode_detected: bool | None = None,
    ) -> QualityReport:
        notes: list[str] = []
        mode = self._coerce_processing_mode(processing_mode)

        bh, bw = before.shape[:2]
        ah, aw = after.shape[:2]
        expected_h = bh * scale_factor
        expected_w = bw * scale_factor

        if scale_factor > 1 and (ah != expected_h or aw != expected_w):
            notes.append(
                f"Output dimensions do not match scale factor {scale_factor}: "
                f"expected ({expected_w}, {expected_h}), got ({aw}, {ah})."
            )
            return QualityReport(
                detail_score=0.0,
                sharpness_score=0.0,
                noise_score=0.0,
                artifact_score=0.0,
                naturalness_score=0.0,
                color_score=0.0,
                enhancement_score=0.0,
                verdict="FAILED" if mode is not None else "FAILED_FAKE_ENHANCEMENT",
                notes=notes,
            )

        detail_score = calculate_detail_score(before, after)
        sharpness_score = calculate_sharpness_score(before, after)
        noise_score = calculate_noise_score(before, after)
        artifact_score = calculate_artifact_score(before, after)
        naturalness_score = calculate_naturalness_score(before, after)

        # Calculate delta metrics
        sharpness_delta = _calculate_sharpness_delta(before, after)
        edge_detail_delta = _calculate_edge_detail_delta(before, after)
        texture_delta = _calculate_texture_delta(before, after)

        after_down = _resize_for_comparison(after, bh, bw, interpolation="area")
        color_diff = _color_delta(before, after_down)
        color_score = float(np.clip(10.0 - color_diff / 5.0, 0.0, 10.0))

        scores = {
            "detail_score": detail_score,
            "sharpness_score": sharpness_score,
            "noise_score": noise_score,
            "artifact_score": artifact_score,
            "naturalness_score": naturalness_score,
            "color_score": color_score,
        }
        enhancement_score = calculate_enhancement_score(scores)

        if not is_real_enhancer:
            enhancement_score = 0.0
            detail_score = 0.0
            sharpness_score = 0.0

        if scale_factor > 1 and detail_score <= 0.05 and sharpness_score <= 0.05:
            enhancement_score = 0.0

        if is_real_enhancer:
            notes.append("Real super-resolution model applied.")
            if ai_model_switched:
                notes.append("AI model was switched but still using AI enhancement.")
        elif model_type == "resize":
            if fallback_used:
                notes.append("Resize fallback model used; this is not AI enhancement.")
            else:
                notes.append("Resize only mode used; this is not AI enhancement.")

        verdict = _assign_gated_verdict(
            enhancement_score=enhancement_score,
            detail_score=detail_score,
            sharpness_score=sharpness_score,
            scale_factor=scale_factor,
            notes=notes,
            artifact_score=artifact_score,
            naturalness_score=naturalness_score,
            is_real_enhancer=is_real_enhancer,
            fallback_used=fallback_used,
            ai_model_switched=ai_model_switched,
            sharpness_delta=sharpness_delta,
            edge_detail_delta=edge_detail_delta,
            texture_delta=texture_delta,
            skin_texture_loss=skin_texture_loss,
            face_naturalness=face_naturalness,
            wrong_mode_detected=wrong_mode_detected,
        )

        if mode is not None:
            if not is_real_enhancer or model_type == "resize":
                if mode == ProcessingMode.RESIZE_ONLY and not fallback_used:
                    verdict = "RESIZE_ONLY"
                else:
                    verdict = "UPSCALE_ONLY"
                    if "Fallback resize was used." not in notes:
                        notes.append("Fallback resize was used.")
                    if "Resolution changed, but no real visual enhancement was applied." not in notes:
                        notes.append("Resolution changed, but no real visual enhancement was applied.")
            elif (
                enhancement_score > 0.3
                and detail_score > 0.05
                and sharpness_score > 0.05
                and artifact_score >= 5.0
                and naturalness_score >= 4.0
            ):
                verdict = "AI_ENHANCED"
                notes.append("Resolution increased with AI upscaling.")
                notes.append("Visual detail enhancement detected.")
            else:
                verdict = "AI_ENHANCED_LOW_QUALITY"
                notes.append("AI model ran, but output quality improvement was low.")

        return QualityReport(
            detail_score=round(float(detail_score), 4),
            sharpness_score=round(float(sharpness_score), 4),
            noise_score=round(float(noise_score), 4),
            artifact_score=round(float(artifact_score), 4),
            naturalness_score=round(float(naturalness_score), 4),
            color_score=round(float(color_score), 4),
            enhancement_score=round(float(enhancement_score), 4),
            verdict=verdict,
            notes=notes,
            sharpness_delta=round(float(sharpness_delta), 2),
            edge_detail_delta=round(float(edge_detail_delta), 2),
            texture_delta=round(float(texture_delta), 2),
            skin_texture_loss=skin_texture_loss,
            face_naturalness=face_naturalness,
            wrong_mode_detected=wrong_mode_detected,
        )

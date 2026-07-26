"""Pipeline — mengeksekusi urutan operasi enhancement pada satu gambar."""
from __future__ import annotations

import numpy as np

from app.models import Operation, OperationType, Preset, TileConfig, PipelineArtifacts, ArtifactRecord, LineageMetadata, ResearchOptions
from inference.base import BackendInterface

try:
    import cv2
    _CV2_AVAILABLE = True
except ImportError:  # pragma: no cover
    _CV2_AVAILABLE = False

try:
    from pipeline.tile_manager import TileManager
    _TILE_MANAGER_AVAILABLE = True
except ImportError:
    _TILE_MANAGER_AVAILABLE = False


def _to_uint8(image: np.ndarray) -> np.ndarray:
    """Konversi float32 [0,1] → uint8 [0,255]."""
    return np.clip(image * 255.0, 0, 255).astype(np.uint8)


def _to_float32(image: np.ndarray) -> np.ndarray:
    """Konversi uint8 [0,255] → float32 [0,1]."""
    return image.astype(np.float32) / 255.0


def _apply_denoise(image: np.ndarray, strength: float) -> np.ndarray:
    """
    DENOISE: fastNlMeansDenoisingColored untuk strength > 0.5,
    GaussianBlur untuk strength ringan.
    Input/output: float32 [0,1], shape (H, W, C).
    Input diasumsikan RGB (dari PIL). fastNlMeansDenoisingColored membutuhkan BGR,
    sehingga dilakukan konversi RGB→BGR sebelum dan BGR→RGB sesudah.
    """
    if not _CV2_AVAILABLE:
        return image

    img_u8 = _to_uint8(image)
    h = max(1, int(strength * 10))  # filter strength 1–10

    if strength > 0.5:
        # fastNlMeansDenoisingColored hanya untuk 3-channel BGR
        if img_u8.ndim == 3 and img_u8.shape[2] == 3:
            img_bgr = cv2.cvtColor(img_u8, cv2.COLOR_RGB2BGR)
            denoised_bgr = cv2.fastNlMeansDenoisingColored(img_bgr, None, h, h, 7, 21)
            denoised = cv2.cvtColor(denoised_bgr, cv2.COLOR_BGR2RGB)
        else:
            denoised = cv2.GaussianBlur(img_u8, (5, 5), strength * 2)
    else:
        ksize = 3 if strength <= 0.3 else 5
        denoised = cv2.GaussianBlur(img_u8, (ksize, ksize), strength * 2)

    return _to_float32(denoised)


def _apply_deblur(image: np.ndarray, strength: float) -> np.ndarray:
    """
    DEBLUR: unsharp mask ringan via filter2D.
    Input/output: float32 [0,1].
    """
    if not _CV2_AVAILABLE:
        return image

    img_u8 = _to_uint8(image)
    # Unsharp mask kernel
    amount = strength * 1.5
    blurred = cv2.GaussianBlur(img_u8, (5, 5), 1.0)
    sharpened = cv2.addWeighted(img_u8, 1.0 + amount, blurred, -amount, 0)
    return _to_float32(sharpened)


def _apply_artifact_reduction(image: np.ndarray, strength: float) -> np.ndarray:
    """
    ARTIFACT_REDUCTION: bilateralFilter untuk mengurangi JPEG artifact.
    Input/output: float32 [0,1].
    """
    if not _CV2_AVAILABLE:
        return image

    img_u8 = _to_uint8(image)
    d = max(5, int(strength * 9))          # diameter 5–9
    sigma = max(20, int(strength * 75))    # sigma 20–75
    filtered = cv2.bilateralFilter(img_u8, d, sigma, sigma)
    return _to_float32(filtered)


def _apply_sharpen(image: np.ndarray, strength: float) -> np.ndarray:
    """
    SHARPEN: unsharp mask via GaussianBlur.
    Input/output: float32 [0,1].
    """
    if not _CV2_AVAILABLE:
        return image

    img_u8 = _to_uint8(image)
    amount = strength * 1.5
    blurred = cv2.GaussianBlur(img_u8, (0, 0), 3.0)
    sharpened = cv2.addWeighted(img_u8, 1.0 + amount, blurred, -amount, 0)
    return _to_float32(sharpened)


def _apply_mild_post_sharpen(image: np.ndarray, strength: float, radius: float = 0.9) -> np.ndarray:
    """
    Very mild edge-aware post sharpen for AI SR output.

    This is intentionally weaker than the normal preset sharpen step. It nudges
    micro-contrast after DirectML inference without turning skin texture waxy or
    creating heavy halos around high-contrast edges.
    """
    if not _CV2_AVAILABLE or strength <= 0.0:
        return image
    if image.ndim != 3 or image.shape[2] < 3:
        return image

    rgb = np.clip(image[:, :, :3].astype(np.float32), 0.0, 1.0)
    alpha = image[:, :, 3:] if image.shape[2] > 3 else None

    sigma = max(0.45, float(radius))
    blurred = cv2.GaussianBlur(rgb, (0, 0), sigma)
    highpass = np.clip(rgb - blurred, -0.08, 0.08)

    gray = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]) * 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_mask = np.sqrt(gx * gx + gy * gy)
    edge_mask = np.clip(edge_mask / 96.0, 0.0, 1.0)
    edge_mask = cv2.GaussianBlur(edge_mask, (0, 0), 0.6)[:, :, np.newaxis]

    weighted_highpass = highpass * (0.25 + edge_mask * 0.75)
    out_rgb = np.clip(rgb + weighted_highpass * float(strength), 0.0, 1.0)

    if alpha is not None:
        return np.concatenate([out_rgb, alpha.astype(np.float32)], axis=2).astype(np.float32)
    return out_rgb.astype(np.float32)


def _resize_to_shape(image: np.ndarray, target_h: int, target_w: int, method: str = "lanczos") -> np.ndarray:
    if image.shape[:2] == (target_h, target_w):
        return image.astype(np.float32, copy=False)
    if _CV2_AVAILABLE:
        interpolation = cv2.INTER_LANCZOS4 if method == "lanczos" else cv2.INTER_AREA
        resized = cv2.resize(image, (target_w, target_h), interpolation=interpolation)
        if resized.ndim == 2:
            resized = resized[:, :, np.newaxis]
        return resized.astype(np.float32, copy=False)
    src_h, src_w = image.shape[:2]
    y_idx = np.clip((np.arange(target_h) * src_h / target_h).astype(int), 0, src_h - 1)
    x_idx = np.clip((np.arange(target_w) * src_w / target_w).astype(int), 0, src_w - 1)
    return image[y_idx[:, None], x_idx].astype(np.float32, copy=False)


def _apply_edge_enhancement(image: np.ndarray, strength: float) -> np.ndarray:
    """
    EDGE_ENHANCEMENT: Laplacian-based edge overlay.
    Input/output: float32 [0,1].
    Input diasumsikan RGB (dari PIL), sehingga digunakan COLOR_RGB2GRAY.
    """
    if not _CV2_AVAILABLE:
        return image

    img_u8 = _to_uint8(image)
    gray = cv2.cvtColor(img_u8, cv2.COLOR_RGB2GRAY) if img_u8.ndim == 3 else img_u8
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    laplacian_norm = np.clip(np.abs(laplacian) / 255.0, 0, 1)

    # Overlay edge map ke semua channel
    edge_3ch = np.stack([laplacian_norm] * img_u8.shape[2], axis=-1) if img_u8.ndim == 3 else laplacian_norm
    result = np.clip(image + edge_3ch * strength * 0.3, 0.0, 1.0)
    return result.astype(np.float32)


def _apply_texture_recovery(image: np.ndarray, strength: float) -> np.ndarray:
    """
    TEXTURE_RECOVERY: cv2.detailEnhance.
    Input/output: float32 [0,1].
    """
    if not _CV2_AVAILABLE:
        return image

    img_u8 = _to_uint8(image)
    if img_u8.ndim == 3 and img_u8.shape[2] == 3:
        sigma_s = max(1, int(strength * 10))
        sigma_r = max(0.01, strength * 0.15)
        enhanced = cv2.detailEnhance(img_u8, sigma_s=sigma_s, sigma_r=sigma_r)
    else:
        enhanced = img_u8
    return _to_float32(enhanced)


def _apply_color_cleanup(image: np.ndarray, strength: float) -> np.ndarray:
    """
    COLOR_CLEANUP: konversi ke LAB, normalisasi channel L, kembali ke RGB.
    Input/output: float32 [0,1].
    Input diasumsikan RGB (dari PIL), sehingga digunakan COLOR_RGB2LAB dan COLOR_LAB2RGB.
    """
    if not _CV2_AVAILABLE:
        return image

    if image.ndim != 3 or image.shape[2] != 3:
        return image

    img_u8 = _to_uint8(image)
    lab = cv2.cvtColor(img_u8, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0 * strength, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    lab_eq = cv2.merge([l_eq, a_ch, b_ch])
    result = cv2.cvtColor(lab_eq, cv2.COLOR_LAB2RGB)
    return _to_float32(result)


def split_alpha(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Pisahkan channel RGB dan Alpha dari RGBA image.

    Args:
        image: numpy array shape (H, W, 4), dtype float32 [0,1]

    Returns:
        (rgb, alpha): rgb shape (H, W, 3), alpha shape (H, W)
    """
    return image[:, :, :3], image[:, :, 3]


def merge_alpha(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """
    Gabungkan channel RGB dan Alpha menjadi RGBA image.

    Args:
        rgb: numpy array shape (H, W, 3), dtype float32 [0,1]
        alpha: numpy array shape (H, W), dtype float32 [0,1]

    Returns:
        rgba: numpy array shape (H, W, 4), dtype float32 [0,1]
    """
    return np.concatenate([rgb, alpha[:, :, np.newaxis]], axis=2)


def _apply_face_enhance(image: np.ndarray, strength: float) -> np.ndarray:
    """
    FACE_ENHANCE: deteksi wajah dan apply mild enhancement dengan feathered mask.
    Input/output: float32 [0,1].
    """
    try:
        from pipeline.face_enhancer import FaceEnhancer
        return FaceEnhancer().enhance(image)
    except Exception as exc:  # noqa: BLE001
        import logging
        logging.getLogger("image_enchanter").warning(
            "_apply_face_enhance: gagal (%s: %s), gambar asli dikembalikan.",
            type(exc).__name__,
            exc,
        )
        return image


# Dispatch table: OperationType → processing function
_OP_HANDLERS = {
    OperationType.DENOISE: _apply_denoise,
    OperationType.DEBLUR: _apply_deblur,
    OperationType.ARTIFACT_REDUCTION: _apply_artifact_reduction,
    OperationType.SHARPEN: _apply_sharpen,
    OperationType.EDGE_ENHANCEMENT: _apply_edge_enhancement,
    OperationType.TEXTURE_RECOVERY: _apply_texture_recovery,
    OperationType.COLOR_CLEANUP: _apply_color_cleanup,
    OperationType.FACE_ENHANCE: _apply_face_enhance,
}


def _resize_alpha(alpha: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    """Resize alpha channel to match an upscaled RGB result."""
    target_h, target_w = target_shape
    if alpha.shape[:2] == (target_h, target_w):
        return alpha.astype(np.float32)

    if _CV2_AVAILABLE:
        resized = cv2.resize(alpha, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        return resized.astype(np.float32)

    scale_y = target_h / alpha.shape[0]
    scale_x = target_w / alpha.shape[1]
    if scale_y.is_integer() and scale_x.is_integer():
        resized = np.repeat(
            np.repeat(alpha, int(scale_y), axis=0),
            int(scale_x),
            axis=1,
        )
        return resized.astype(np.float32)

    y_idx = np.clip((np.arange(target_h) / scale_y).astype(int), 0, alpha.shape[0] - 1)
    x_idx = np.clip((np.arange(target_w) / scale_x).astype(int), 0, alpha.shape[1] - 1)
    return alpha[y_idx[:, None], x_idx].astype(np.float32)


class Pipeline:
    """
    Mengorkestrasi urutan operasi enhancement pada satu gambar.
    Berinteraksi dengan backend hanya melalui BackendInterface.

    Urutan operasi:
        denoise → deblur → artifact_reduction → upscale → sharpen → edge_enhancement
    """

    def __init__(self, preset: Preset, backend: BackendInterface, research_options=None) -> None:
        self.preset = preset
        self.backend = backend
        self.research_options = research_options
        self.last_performance_adapter: dict = {"used": False}
        self.last_tiling: dict = {"used": False}
        self._fast_resize_active = False

    def _create_record(self, stage_name: str, data: np.ndarray, source_stage: str = None) -> "ArtifactRecord":
        h, w = data.shape[:2]
        color_mode = "RGBA" if data.ndim == 3 and data.shape[2] == 4 else "RGB" if data.ndim == 3 else "GRAY"
        return ArtifactRecord(
            stage_name=stage_name,
            width=w,
            height=h,
            color_mode=color_mode,
            has_alpha=(color_mode == "RGBA"),
            source_stage=source_stage,
            data=data.copy()
        )

    def process_with_artifacts(self, image: np.ndarray, tile_config: TileConfig | None = None, progress_callback=None) -> PipelineArtifacts:
        self.current_artifacts = PipelineArtifacts()
        self.current_artifacts.lineage.model_used = getattr(self.preset, "model_id", "unknown")
        self.current_artifacts.lineage.backend = getattr(self.backend, "backend_type", "unknown")
        self.current_artifacts.lineage.execution_provider = getattr(self.backend, "provider_used", "unknown")
        self.current_artifacts.lineage.scale_native = self._native_scale()
        self.current_artifacts.lineage.scale_requested = self._output_scale()
        
        adapter = self._scale_adapter()
        if adapter.get("used"):
            self.current_artifacts.lineage.scale_adapter = str(adapter.get("downscale_method", "unknown"))
            
        self.current_artifacts.input_image = self._create_record("input_image", image)
        
        final_array = self.process(image, tile_config, progress_callback)
        
        # Ensure it's numpy array for the final record (process can return PIL if input was PIL, but we passed np.ndarray)
        self.current_artifacts.final_user_output = self._create_record("final_user_output", final_array, "face_safe_output")
        
        if self.current_artifacts.raw_model_output is None:
             self.current_artifacts.raw_model_output = ArtifactRecord(stage_name="raw_model_output", width=0, height=0, color_mode="", has_alpha=False, failure_reason="Not available in this routing path (e.g. fast resize or tiled)")
             
        artifacts = self.current_artifacts
        self.current_artifacts = None
        return artifacts


    def _is_directml_backend(self) -> bool:
        return getattr(self.backend, "backend_type", "unknown") == "onnx_directml"

    def _should_apply_directml_post_sharpen(self) -> bool:
        """Return True for real DirectML AI output that opts into mild sharpen."""
        if not self._is_directml_backend():
            return False
        if not bool(getattr(self.backend, "is_real_enhancer", False)):
            return False
        if bool(getattr(self.backend, "fallback_used", False)):
            return False
        return float(getattr(self.backend, "post_sharpen_strength", 0.0) or 0.0) > 0.0

    def _native_scale(self) -> int:
        return int(getattr(self.backend, "native_scale", getattr(self.backend, "scale", 2)) or 2)

    def _output_scale(self) -> int:
        return int(getattr(self.backend, "output_scale", getattr(self.backend, "scale", 2)) or 2)

    def _scale_adapter(self) -> dict:
        value = getattr(self.backend, "scale_adapter", None)
        if isinstance(value, dict):
            return value
        return {"used": bool(getattr(self.backend, "scale_adapter_used", False))}

    def _fast_max_input_side(self) -> int:
        from app.core.processing_validator import is_quality_preset

        if is_quality_preset(self.preset.name):
            return 0
        try:
            return max(0, int(getattr(self.preset, "fast_max_input_side", 0) or 0))
        except (TypeError, ValueError):
            return 0

    def _uses_portrait_safe_baseline(self) -> bool:
        return bool(getattr(self.preset, "face_safe", False)) or self._uses_face_safe_postprocess()

    def _preserve_portrait_baseline(self, source: np.ndarray, result: np.ndarray) -> np.ndarray:
        """Blend portrait-safe AI output with a high-quality resize baseline to avoid fake texture."""
        if self._fast_resize_active:
            return result
        if not self._uses_portrait_safe_baseline():
            return result
        if source.ndim != 3 or result.ndim != 3 or source.shape[2] < 3 or result.shape[2] < 3:
            return result
        baseline = _resize_to_shape(source[:, :, :3], result.shape[0], result.shape[1], method="lanczos")
        baseline = _apply_mild_post_sharpen(baseline, strength=1.25, radius=0.60)
        ai_rgb = np.clip(result[:, :, :3], 0.0, 1.0).astype(np.float32)
        
        baseline_weight = 0.98
        ai_weight = 0.02
        if self.research_options and self.research_options.enabled:
            if self.research_options.ablation_baseline_weight is not None:
                baseline_weight = self.research_options.ablation_baseline_weight
            if self.research_options.ablation_ai_weight is not None:
                ai_weight = self.research_options.ablation_ai_weight
                
        blend = np.clip(baseline[:, :, :3] * baseline_weight + ai_rgb * ai_weight, 0.0, 1.0)
        if result.shape[2] > 3:
            return np.concatenate([blend, result[:, :, 3:]], axis=2).astype(np.float32)
        return blend.astype(np.float32)

    def _adapt_scale_output(self, result: np.ndarray, input_h: int, input_w: int) -> np.ndarray:
        adapter = self._scale_adapter()
        requested_scale = self._output_scale()
        expected_h = input_h * requested_scale
        expected_w = input_w * requested_scale
        if not bool(adapter.get("used", False)):
            return result
        if result.shape[:2] == (expected_h, expected_w):
            return result
        method = str(adapter.get("downscale_method") or "lanczos")
        return _resize_to_shape(result, expected_h, expected_w, method=method)

    def _resize_for_fast_preset(self, image: np.ndarray, tile_config: TileConfig, progress_callback=None) -> np.ndarray | None:
        """Run configured fast presets on a bounded input size, then restore final dimensions."""
        max_side = self._fast_max_input_side()
        if self._fast_resize_active:
            return None
        if max_side <= 0:
            self.last_performance_adapter = {"used": False}
            return None
        if image.ndim < 2:
            return None
        input_h, input_w = image.shape[:2]
        current_max = max(input_h, input_w)
        if current_max <= max_side:
            self.last_performance_adapter = {"used": False}
            return None

        ratio = max_side / float(current_max)
        resized_h = max(16, int(round(input_h * ratio)))
        resized_w = max(16, int(round(input_w * ratio)))
        resized = _resize_to_shape(image, resized_h, resized_w, method="area")

        self.last_performance_adapter = {
            "used": True,
            "mode": "fast_internal_resize",
            "max_input_side": max_side,
            "original_input_size": {"width": int(input_w), "height": int(input_h)},
            "internal_input_size": {"width": int(resized_w), "height": int(resized_h)},
            "final_output_size": {
                "width": int(input_w * self._output_scale()),
                "height": int(input_h * self._output_scale()),
            },
            "resize_down_method": "area",
            "resize_up_method": "lanczos",
        }

        self._fast_resize_active = True
        try:
            result = self.process(resized, tile_config, progress_callback=progress_callback)
        finally:
            self._fast_resize_active = False

        expected_h = input_h * self._output_scale()
        expected_w = input_w * self._output_scale()
        if result.shape[:2] != (expected_h, expected_w):
            result = _resize_to_shape(result, expected_h, expected_w, method="lanczos")
        result = self._preserve_portrait_baseline(image, result)
        return np.clip(result, 0.0, 1.0).astype(np.float32)

    def _apply_directml_postprocess(self, image: np.ndarray) -> np.ndarray:
        """
        Comprehensive post-AI enhancement pipeline.
        
        Applies detail enhancement, adaptive sharpening, and noise control
        after AI inference to maximize perceived quality. Each enhancement
        is configurable via backend attributes.
        
        Args:
            image: float32 [0,1] RGB or RGBA image after AI inference
            
        Returns:
            Enhanced image with same shape and dtype
        """
        if not self._should_apply_directml_post_sharpen():
            return image
        
        result = image
        
        # 1. Detail Enhancement: mild unsharp mask with edge-aware weighting
        detail_strength = float(getattr(self.backend, "post_detail_strength", 0.0) or 0.0)
        if detail_strength > 0.0 and _CV2_AVAILABLE:
            result = self._apply_detail_enhancement(result, detail_strength)
        
        # 2. Adaptive Sharpening: stronger on edges, weaker on smooth regions
        sharpen_strength = float(getattr(self.backend, "post_sharpen_strength", 0.0) or 0.0)
        sharpen_radius = float(getattr(self.backend, "post_sharpen_radius", 0.9) or 0.9)
        if sharpen_strength > 0.0:
            result = _apply_mild_post_sharpen(result, strength=sharpen_strength, radius=sharpen_radius)
        
        # 3. Noise Control: mild bilateral filter to remove AI-generated noise artifacts
        noise_control = float(getattr(self.backend, "post_noise_control", 0.0) or 0.0)
        if noise_control > 0.0 and _CV2_AVAILABLE:
            result = self._apply_noise_control(result, noise_control)
        
        return result
    
    def _apply_detail_enhancement(self, image: np.ndarray, strength: float) -> np.ndarray:
        """
        Apply mild unsharp mask with edge-aware weighting for detail enhancement.
        
        This enhances micro-details and textures without creating halos or
        over-sharpening smooth regions like skin.
        
        Args:
            image: float32 [0,1] RGB or RGBA image
            strength: enhancement strength (0.0-1.0)
            
        Returns:
            Enhanced image with same shape and dtype
        """
        if image.ndim != 3 or image.shape[2] < 3:
            return image
        
        rgb = np.clip(image[:, :, :3].astype(np.float32), 0.0, 1.0)
        alpha = image[:, :, 3:] if image.shape[2] > 3 else None
        
        # Create unsharp mask with small radius for detail enhancement
        blurred = cv2.GaussianBlur(rgb, (0, 0), 0.7)
        detail_mask = rgb - blurred
        
        # Compute edge mask to weight enhancement
        gray = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]) * 255.0
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        edge_mask = np.sqrt(gx * gx + gy * gy)
        edge_mask = np.clip(edge_mask / 80.0, 0.0, 1.0)
        edge_mask = cv2.GaussianBlur(edge_mask, (0, 0), 0.8)[:, :, np.newaxis]
        
        # Apply detail enhancement with edge weighting
        # Stronger on edges (textures, hair, fabric), weaker on smooth regions (skin, sky)
        weighted_detail = detail_mask * (0.3 + edge_mask * 0.7) * strength
        out_rgb = np.clip(rgb + weighted_detail, 0.0, 1.0)
        
        if alpha is not None:
            return np.concatenate([out_rgb, alpha.astype(np.float32)], axis=2).astype(np.float32)
        return out_rgb.astype(np.float32)
    
    def _apply_noise_control(self, image: np.ndarray, strength: float) -> np.ndarray:
        """
        Apply mild bilateral filter to remove AI-generated noise artifacts.
        
        AI super-resolution models sometimes introduce high-frequency noise
        or grain. This filter smooths noise while preserving edges.
        
        Args:
            image: float32 [0,1] RGB or RGBA image
            strength: noise control strength (0.0-1.0)
            
        Returns:
            Denoised image with same shape and dtype
        """
        if image.ndim != 3 or image.shape[2] < 3:
            return image
        
        rgb = np.clip(image[:, :, :3].astype(np.float32), 0.0, 1.0)
        alpha = image[:, :, 3:] if image.shape[2] > 3 else None
        
        # Convert to uint8 for bilateral filter
        rgb_u8 = _to_uint8(rgb)
        
        # Apply bilateral filter with parameters tuned for AI noise
        # d: diameter of pixel neighborhood (5-9)
        # sigmaColor: filter sigma in color space (20-50)
        # sigmaSpace: filter sigma in coordinate space (20-50)
        d = max(5, min(9, int(strength * 7)))
        sigma_color = max(20, int(strength * 40))
        sigma_space = max(20, int(strength * 40))
        
        filtered_u8 = cv2.bilateralFilter(rgb_u8, d, sigma_color, sigma_space)
        filtered_rgb = _to_float32(filtered_u8)
        
        if alpha is not None:
            return np.concatenate([filtered_rgb, alpha.astype(np.float32)], axis=2).astype(np.float32)
        return filtered_rgb.astype(np.float32)

    def _uses_face_safe_postprocess(self) -> bool:
        if self.research_options and self.research_options.enabled:
            if self.research_options.ablation_face_safe_enabled is not None:
                return self.research_options.ablation_face_safe_enabled
        post_config = getattr(self.preset, "post_processing_config", None)
        if post_config is not None and bool(getattr(post_config, "face_protection", False)):
            return True
        return any(op.op_type == OperationType.FACE_ENHANCE for op in self.preset.operations)

    def _face_region_masks(self, image: np.ndarray) -> dict[str, np.ndarray]:
        """Build soft face/skin/feature masks for conservative portrait blending."""
        h, w = image.shape[:2]
        empty = np.zeros((h, w), dtype=np.float32)
        if not _CV2_AVAILABLE or image.ndim != 3 or image.shape[2] < 3:
            return {"face": empty, "skin": empty, "features": empty, "hair": empty}

        try:
            from pipeline.face_detector import FaceDetector

            faces = FaceDetector().detect(image[:, :, :3])
        except Exception:  # noqa: BLE001
            faces = []

        if not faces:
            return {"face": empty, "skin": empty, "features": empty, "hair": empty}

        face_mask = np.zeros((h, w), dtype=np.float32)
        skin_roi_mask = np.zeros((h, w), dtype=np.float32)
        feature_mask = np.zeros((h, w), dtype=np.float32)
        hair_mask = np.zeros((h, w), dtype=np.float32)

        for face in faces:
            x1 = max(0, int(face.x))
            y1 = max(0, int(face.y))
            x2 = min(w, int(face.x + face.width))
            y2 = min(h, int(face.y + face.height))
            if x2 <= x1 or y2 <= y1:
                continue

            face_mask[y1:y2, x1:x2] = 1.0

            fw = x2 - x1
            fh = y2 - y1
            sx1 = max(x1, x1 + int(fw * 0.14))
            sx2 = min(x2, x2 - int(fw * 0.14))
            sy1 = max(y1, y1 + int(fh * 0.22))
            sy2 = min(y2, y1 + int(fh * 0.86))
            skin_roi_mask[sy1:sy2, sx1:sx2] = 1.0

            # Eyes/eyebrows and lips get detail back after skin protection.
            eye_y1 = max(y1, y1 + int(fh * 0.26))
            eye_y2 = min(y2, y1 + int(fh * 0.46))
            eye_x1 = max(x1, x1 + int(fw * 0.18))
            eye_x2 = min(x2, x2 - int(fw * 0.18))
            feature_mask[eye_y1:eye_y2, eye_x1:eye_x2] = 1.0

            lip_y1 = max(y1, y1 + int(fh * 0.62))
            lip_y2 = min(y2, y1 + int(fh * 0.80))
            lip_x1 = max(x1, x1 + int(fw * 0.28))
            lip_x2 = min(x2, x2 - int(fw * 0.28))
            feature_mask[lip_y1:lip_y2, lip_x1:lip_x2] = 1.0

            hair_y1 = max(0, y1 - int(fh * 0.16))
            hair_y2 = min(h, y1 + int(fh * 0.22))
            hair_x1 = max(0, x1 - int(fw * 0.12))
            hair_x2 = min(w, x2 + int(fw * 0.12))
            hair_mask[hair_y1:hair_y2, hair_x1:hair_x2] = 1.0

        rgb_u8 = _to_uint8(image[:, :, :3])
        hsv = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2HSV)
        hue = hsv[:, :, 0]
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]
        skin_color = (
            (((hue <= 25) | (hue >= 165)) & (sat >= 18) & (sat <= 190) & (val >= 45))
        ).astype(np.float32)
        skin_mask = np.maximum(skin_roi_mask * skin_color, skin_roi_mask * 0.55)

        def soften(mask: np.ndarray, sigma: float) -> np.ndarray:
            if not np.any(mask):
                return mask.astype(np.float32)
            blurred = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigma)
            return np.clip(blurred, 0.0, 1.0).astype(np.float32)

        return {
            "face": soften(face_mask, 5.0),
            "skin": soften(skin_mask, 4.0),
            "features": soften(feature_mask, 1.4),
            "hair": soften(hair_mask, 2.5),
        }

    def _apply_face_safe_blend(
        self,
        original_ai: np.ndarray,
        processed: np.ndarray,
        post_config: object,
    ) -> np.ndarray:
        """Protect skin from plastic sharpening while restoring feature/hair detail."""
        if not self._uses_face_safe_postprocess() or not _CV2_AVAILABLE:
            return processed
        if original_ai.ndim != 3 or original_ai.shape[2] < 3:
            return processed

        masks = self._face_region_masks(original_ai)
        skin = masks["skin"][:, :, np.newaxis]
        features = masks["features"][:, :, np.newaxis]
        hair = masks["hair"][:, :, np.newaxis]
        
        if self.research_options and self.research_options.enabled:
            if self.research_options.ablation_skin_mask_enabled == False:
                skin = np.zeros_like(skin)
            if self.research_options.ablation_eye_region_enhancement_enabled == False:
                features = np.zeros_like(features)
            # ablation_anti_plastic_guard_enabled refers to the blending of skin with original
            if self.research_options.ablation_anti_plastic_guard_enabled == False:
                skin = np.zeros_like(skin) # Disable skin protection entirely
                
        non_skin = np.clip(1.0 - skin, 0.0, 1.0)
        if not np.any(skin) and not np.any(features):
            return processed

        rgb_original = np.clip(original_ai[:, :, :3], 0.0, 1.0).astype(np.float32)
        rgb_processed = np.clip(processed[:, :, :3], 0.0, 1.0).astype(np.float32)
        alpha = processed[:, :, 3:] if processed.shape[2] > 3 else None
        region_cfg = getattr(self.preset, "region_processing", {}) or {}

        def _region_strength(region: str, key: str, default: float) -> float:
            if self.research_options and self.research_options.enabled:
                if key == "sharpen" and self.research_options.ablation_sharpening_enabled == False:
                    return 0.0
            data = region_cfg.get(region) if isinstance(region_cfg, dict) else None
            if isinstance(data, dict):
                try:
                    return max(0.0, min(1.0, float(data.get(key, default))))
                except (TypeError, ValueError):
                    return default
            return default

        skin_smoothing = float(getattr(post_config, "skin_smoothing_strength", 0.0) or 0.0)
        beautify = float(getattr(post_config, "beautify_strength", 0.0) or 0.0)
        if skin_smoothing > 0.0 or beautify > 0.0:
            configured_skin_smoothing = _region_strength("skin", "skin_smoothing", skin_smoothing)
            smooth_strength = min(0.25, configured_skin_smoothing + beautify * 0.20)
            smooth = self._apply_noise_control(rgb_original, smooth_strength)
            skin_base = np.clip(
                rgb_original * (1.0 - smooth_strength * 0.35) + smooth[:, :, :3] * (smooth_strength * 0.35),
                0.0,
                1.0,
            )
        else:
            skin_base = rgb_original

        skin_sharpen = _region_strength("skin", "sharpen", 0.04)
        if skin_sharpen > 0.0:
            skin_detail = _apply_mild_post_sharpen(rgb_original, strength=min(skin_sharpen, 0.08), radius=0.65)[:, :, :3]
            skin_base = np.clip(skin_base * 0.85 + skin_detail * 0.15, 0.0, 1.0)

        skin_protection = np.clip(skin * (0.86 + min(beautify, 0.4) * 0.10), 0.0, 0.96)
        out = rgb_processed * (1.0 - skin_protection) + skin_base * skin_protection

        feature_sharpen = _region_strength("eyes_lips_brows", "sharpen", 0.30)
        feature_texture = _region_strength("eyes_lips_brows", "texture_boost", 0.18)
        feature_boosted = _apply_mild_post_sharpen(rgb_original, strength=feature_sharpen, radius=0.65)[:, :, :3]
        feature_detail = self._apply_detail_enhancement(feature_boosted, strength=feature_texture)
        feature_target = np.clip(rgb_processed * 0.45 + feature_detail[:, :, :3] * 0.55, 0.0, 1.0)
        out = out * (1.0 - features * 0.85) + feature_target * (features * 0.85)

        hair_sharpen = _region_strength("hair", "sharpen", 0.35)
        hair_texture = _region_strength("hair", "texture_boost", 0.25)
        hair_detail = self._apply_detail_enhancement(rgb_processed, strength=hair_texture)
        hair_target = np.clip(
            rgb_processed * 0.55
            + _apply_mild_post_sharpen(hair_detail, hair_sharpen, 0.75)[:, :, :3] * 0.45,
            0.0,
            1.0,
        )
        out = out * (1.0 - hair * 0.70) + hair_target * (hair * 0.70)

        background_texture = _region_strength("background", "texture_boost", 0.20)
        background_sharpen = _region_strength("background", "sharpen", 0.25)
        background_detail = self._apply_detail_enhancement(rgb_processed, strength=background_texture)
        background_detail = _apply_mild_post_sharpen(background_detail, background_sharpen, 0.8)[:, :, :3]
        background_mask = np.clip(non_skin * (1.0 - np.maximum(features, hair) * 0.65), 0.0, 1.0)
        out = out * (1.0 - background_mask * 0.22) + background_detail * (background_mask * 0.22)

        if alpha is not None:
            return np.concatenate([out, alpha.astype(np.float32)], axis=2).astype(np.float32)
        return out.astype(np.float32)
    
    def _apply_mode_specific_postprocess(self, image: np.ndarray) -> np.ndarray:
        """
        Apply mode-specific post-processing based on EnhancementMode.
        
        Different content types benefit from different enhancement strategies:
        - PHOTO: balanced detail + sharpening + noise control
        - ANIME: edge preservation + color cleanup, minimal sharpening
        - TEXT_UI: aggressive sharpening + edge enhancement, no noise reduction
        - COMPRESSED_RECOVERY: artifact reduction + texture recovery + mild sharpening
        - OLD_PHOTO: texture recovery + color cleanup + mild detail enhancement
        - TRANSPARENT_PNG: preserve alpha, minimal processing
        - AUTO: balanced approach (same as PHOTO)
        
        Args:
            image: float32 [0,1] RGB or RGBA image after AI inference
            
        Returns:
            Enhanced image with mode-specific processing applied
        """
        if not _CV2_AVAILABLE:
            return image
        
        # Get enhancement mode from preset
        from app.models import EnhancementMode
        mode = self.preset.enhancement_mode
        
        # Skip mode-specific processing if not using AI enhancement
        if not bool(getattr(self.backend, "is_real_enhancer", False)):
            return image
        if bool(getattr(self.backend, "fallback_used", False)):
            return image
        
        result = image
        original_ai = image
        post_config = getattr(self.preset, "post_processing_config", None)

        def _post_strength(name: str, default: float) -> float:
            if post_config is None:
                return default
            return float(getattr(post_config, name, default) or 0.0)

        detail_strength = _post_strength("detail_strength", 0.4)
        sharpen_strength = _post_strength("sharpen_strength", 0.3)
        noise_strength = _post_strength("noise_control_strength", 0.3)
        edge_strength = _post_strength("edge_enhancement_strength", 0.5)
        unsharp_radius = _post_strength("unsharp_radius", 0.9)
        edge_boost = _post_strength("edge_boost_strength", edge_strength)
        
        if mode == EnhancementMode.PHOTO or mode == EnhancementMode.AUTO:
            # Preset-controlled detail recovery for natural photos.
            result = self._apply_noise_control(result, strength=noise_strength)
            result = self._apply_detail_enhancement(result, strength=detail_strength)
            if edge_strength > 0.0:
                result = _apply_edge_enhancement(result, strength=min(edge_strength * 0.4, 0.45))
            result = _apply_mild_post_sharpen(
                result,
                strength=min(sharpen_strength, 0.65),
                radius=unsharp_radius,
            )
            if post_config is not None:
                result = self._apply_face_safe_blend(original_ai, result, post_config)
        
        elif mode == EnhancementMode.ANIME:
            # Edge preservation + color cleanup, minimal sharpening for anime/illustration
            result = _apply_color_cleanup(result, strength=0.5)
            result = _apply_edge_enhancement(result, strength=0.2)
            # Very mild sharpening to avoid artifacts on flat color regions
            result = _apply_mild_post_sharpen(result, strength=0.15, radius=1.2)
        
        elif mode == EnhancementMode.TEXT_UI:
            # Aggressive sharpening + edge enhancement for text and UI elements
            if post_config is not None and bool(getattr(post_config, "deblur_enabled", False)):
                result = _apply_deblur(result, strength=0.45)
            result = _apply_edge_enhancement(result, strength=max(0.6, edge_boost))
            result = _apply_mild_post_sharpen(result, strength=max(0.5, sharpen_strength), radius=unsharp_radius)
            # No noise reduction - we want maximum sharpness for text
        
        elif mode == EnhancementMode.COMPRESSED_RECOVERY:
            # Artifact reduction + texture recovery + mild sharpening for compressed images
            result = _apply_artifact_reduction(result, strength=max(0.5, noise_strength))
            result = _apply_texture_recovery(result, strength=max(0.5, detail_strength))
            result = self._apply_detail_enhancement(result, strength=detail_strength)
            if edge_strength > 0.0:
                result = _apply_edge_enhancement(result, strength=min(edge_strength * 0.45, 0.5))
            result = _apply_mild_post_sharpen(
                result,
                strength=min(sharpen_strength, 0.65),
                radius=1.0,
            )
            if post_config is not None:
                result = self._apply_face_safe_blend(original_ai, result, post_config)
        
        elif mode == EnhancementMode.OLD_PHOTO:
            # Texture recovery + color cleanup + mild detail enhancement for old photos
            result = _apply_texture_recovery(result, strength=0.6)
            result = _apply_color_cleanup(result, strength=0.4)
            result = self._apply_detail_enhancement(result, strength=0.35)
            result = self._apply_noise_control(result, strength=0.4)
        
        elif mode == EnhancementMode.TRANSPARENT_PNG:
            # Minimal processing to preserve alpha channel quality
            # Only very mild detail enhancement
            result = self._apply_detail_enhancement(result, strength=0.2)
        
        return result

    def _effective_tile_config(self, tile_config: TileConfig) -> TileConfig:
        """Respect model-specific tile limits, especially fixed-shape ONNX SR models."""
        if not tile_config.auto_tile:
            return tile_config

        preferred_size = int(getattr(self.backend, "preferred_tile_size", 0) or 0)
        preferred_overlap = int(getattr(self.backend, "preferred_overlap", 0) or 0)
        if preferred_size <= 0 or preferred_size >= tile_config.tile_size:
            return tile_config

        overlap = preferred_overlap if preferred_overlap > 0 else tile_config.overlap
        overlap = max(16, min(overlap, max(16, preferred_size // 2 - 1)))
        return TileConfig(
            auto_tile=True,
            tile_size=preferred_size,
            overlap=overlap,
        )

    def _process_image(self, image: np.ndarray) -> np.ndarray:
        """Jalankan semua operasi dalam preset.operations pada satu gambar.

        Jika input RGBA (4 channel), alpha dipisah sebelum operasi OpenCV
        dan digabung kembali sesudah semua operasi selesai.
        """
        # Handle RGBA: pisahkan alpha sebelum processing
        alpha = None
        if image.ndim == 3 and image.shape[2] == 4:
            image, alpha = split_alpha(image)

        result = image.astype(np.float32)

        for op in self.preset.operations:
            if op.op_type == OperationType.UPSCALE:
                # Store input dimensions for validation
                input_h, input_w = result.shape[:2]
                scale = self._output_scale()
                expected_h = input_h * scale
                expected_w = input_w * scale
                
                # Run AI inference
                result = self.backend.run(result)
                if getattr(self, 'current_artifacts', None) is not None:
                    self.current_artifacts.raw_model_output = self._create_record("raw_model_output", result, "input_image")
                result = self._adapt_scale_output(result, input_h, input_w)
                if getattr(self, 'current_artifacts', None) is not None:
                    self.current_artifacts.scale_adapted_output = self._create_record("scale_adapted_output", result, "raw_model_output")
                
                # Validate output dimensions
                actual_h, actual_w = result.shape[:2]
                if (actual_h, actual_w) != (expected_h, expected_w):
                    import logging
                    logger = logging.getLogger("image_enchanter")
                    logger.error(
                        "Output dimension validation failed: expected (%d, %d), got (%d, %d). "
                        "Scale factor: %dx, input: (%d, %d)",
                        expected_h, expected_w, actual_h, actual_w, scale, input_h, input_w
                    )
                    raise ValueError(
                        f"AI model output dimensions do not match expected scale factor. "
                        f"Expected: {expected_h}×{expected_w} (scale {scale}x from {input_h}×{input_w}), "
                        f"Got: {actual_h}×{actual_w}"
                    )
                else:
                    import logging
                    logger = logging.getLogger("image_enchanter")
                    logger.info(
                        "Output dimension validation passed: %d×%d (scale %dx from %d×%d)",
                        actual_h, actual_w, scale, input_h, input_w
                    )
                
                # Apply mode-specific post-processing after AI upscale
                # This is only applied for AI enhancement, not resize-only mode
                result = self._apply_mode_specific_postprocess(result)
                if getattr(self, 'current_artifacts', None) is not None:
                    self.current_artifacts.postprocessed_output = self._create_record("postprocessed_output", result, "scale_adapted_output")
                result = self._preserve_portrait_baseline(image, result)
                if getattr(self, 'current_artifacts', None) is not None:
                    self.current_artifacts.face_safe_output = self._create_record("face_safe_output", result, "postprocessed_output")
            else:
                handler = _OP_HANDLERS.get(op.op_type)
                if handler is not None:
                    result = handler(result, op.strength)

        # Gabungkan kembali alpha jika input RGBA
        if alpha is not None:
            if alpha.shape[:2] != result.shape[:2]:
                alpha = _resize_alpha(alpha, result.shape[:2])
            result = merge_alpha(result, alpha)

        return result

    def _process_image_directml_fast(self, image: np.ndarray) -> np.ndarray:
        """Run DirectML as a GPU-first path and avoid CPU-heavy preset filters."""
        has_upscale = any(op.op_type == OperationType.UPSCALE for op in self.preset.operations)
        if not has_upscale:
            return self._process_image(image)

        alpha = None
        if image.ndim == 3 and image.shape[2] == 4:
            image, alpha = split_alpha(image)

        result = image.astype(np.float32)

        # Store input dimensions for validation
        input_h, input_w = result.shape[:2]
        scale = self._output_scale()
        expected_h = input_h * scale
        expected_w = input_w * scale
        
        # Run AI inference
        result = self.backend.run(result)
        if getattr(self, 'current_artifacts', None) is not None:
            self.current_artifacts.raw_model_output = self._create_record("raw_model_output", result, "input_image")
        result = self._adapt_scale_output(result, input_h, input_w)
        if getattr(self, 'current_artifacts', None) is not None:
            self.current_artifacts.scale_adapted_output = self._create_record("scale_adapted_output", result, "raw_model_output")
        
        # Validate output dimensions
        actual_h, actual_w = result.shape[:2]
        if (actual_h, actual_w) != (expected_h, expected_w):
            import logging
            logger = logging.getLogger("image_enchanter")
            logger.error(
                "Output dimension validation failed in DirectML fast path: expected (%d, %d), got (%d, %d). "
                "Scale factor: %dx, input: (%d, %d)",
                expected_h, expected_w, actual_h, actual_w, scale, input_h, input_w
            )
            raise ValueError(
                f"AI model output dimensions do not match expected scale factor. "
                f"Expected: {expected_h}×{expected_w} (scale {scale}x from {input_h}×{input_w}), "
                f"Got: {actual_h}×{actual_w}"
            )
        else:
            import logging
            logger = logging.getLogger("image_enchanter")
            logger.info(
                "Output dimension validation passed in DirectML fast path: %d×%d (scale %dx from %d×%d)",
                actual_h, actual_w, scale, input_h, input_w
            )
        
        # Apply comprehensive post-processing pipeline
        result = self._apply_directml_postprocess(result)
        
        # Apply mode-specific post-processing based on enhancement mode
        result = self._apply_mode_specific_postprocess(result)
        if getattr(self, 'current_artifacts', None) is not None:
            self.current_artifacts.postprocessed_output = self._create_record("postprocessed_output", result, "scale_adapted_output")
        result = self._preserve_portrait_baseline(image, result)
        if getattr(self, 'current_artifacts', None) is not None:
            self.current_artifacts.face_safe_output = self._create_record("face_safe_output", result, "postprocessed_output")

        if alpha is not None:
            alpha = _resize_alpha(alpha, result.shape[:2])
            result = merge_alpha(result, alpha)

        return np.clip(result, 0.0, 1.0).astype(np.float32)

    def _process_directml_tiled(self, image: np.ndarray, tile_config: TileConfig, progress_callback=None) -> np.ndarray:
        """Tile DirectML/ONNX inference without running CPU-heavy filters per tile."""
        if not _TILE_MANAGER_AVAILABLE:
            return self._process_image_directml_fast(image)

        alpha = None
        work = image
        if work.ndim == 3 and work.shape[2] == 4:
            work, alpha = split_alpha(work)

        # Store input dimensions for final validation
        input_h, input_w = work.shape[:2]
        scale = self._output_scale()
        expected_h = input_h * scale
        expected_w = input_w * scale

        from pipeline.tile_manager import ProcessedTile

        tile_manager = TileManager()
        tiles = tile_manager.split(work, tile_config.tile_size, tile_config.overlap)
        self.last_tiling = {
            "used": True,
            "tile_size": int(tile_config.tile_size),
            "tile_overlap": int(tile_config.overlap),
            "tile_count": int(len(tiles)),
        }
        processed_tiles = []
        apply_mode_after_merge = self._uses_face_safe_postprocess()
        for idx, tile in enumerate(tiles, start=1):
            tile_h, tile_w = tile.data.shape[:2]
            processed = self.backend.run(tile.data.astype(np.float32))
            processed = self._adapt_scale_output(processed, tile_h, tile_w)
            processed = self._apply_directml_postprocess(processed)
            if not apply_mode_after_merge:
                processed = self._apply_mode_specific_postprocess(processed)
            processed_tiles.append(ProcessedTile(
                data=processed,
                row=tile.row,
                col=tile.col,
                y_start=tile.y_start,
                x_start=tile.x_start,
                y_end=tile.y_end,
                x_end=tile.x_end,
                y_start_padded=tile.y_start_padded,
                x_start_padded=tile.x_start_padded,
                y_end_padded=tile.y_end_padded,
                x_end_padded=tile.x_end_padded,
            ))
            if progress_callback is not None:
                progress_callback(idx, len(tiles))

        result = tile_manager.merge(processed_tiles, work.shape)
        
        # Validate final merged result dimensions
        actual_h, actual_w = result.shape[:2]
        if (actual_h, actual_w) != (expected_h, expected_w):
            import logging
            logger = logging.getLogger("image_enchanter")
            logger.error(
                "Output dimension validation failed in DirectML tiled path: expected (%d, %d), got (%d, %d). "
                "Scale factor: %dx, input: (%d, %d), tiles: %d",
                expected_h, expected_w, actual_h, actual_w, scale, input_h, input_w, len(tiles)
            )
            raise ValueError(
                f"AI model output dimensions do not match expected scale factor after tiled processing. "
                f"Expected: {expected_h}×{expected_w} (scale {scale}x from {input_h}×{input_w}), "
                f"Got: {actual_h}×{actual_w}"
            )
        else:
            import logging
            logger = logging.getLogger("image_enchanter")
            logger.info(
                "Output dimension validation passed in DirectML tiled path: %d×%d (scale %dx from %d×%d, %d tiles)",
                actual_h, actual_w, scale, input_h, input_w, len(tiles)
            )
        
        if apply_mode_after_merge:
            result = self._apply_mode_specific_postprocess(result)
            if getattr(self, 'current_artifacts', None) is not None:
                self.current_artifacts.postprocessed_output = self._create_record("postprocessed_output", result, "tiled_merge")
            result = self._preserve_portrait_baseline(work, result)
            if getattr(self, 'current_artifacts', None) is not None:
                self.current_artifacts.face_safe_output = self._create_record("face_safe_output", result, "postprocessed_output")
        
        if alpha is not None:
            alpha = _resize_alpha(alpha, result.shape[:2])
            result = merge_alpha(result, alpha)
        return np.clip(result, 0.0, 1.0).astype(np.float32)

    def process(self, image: np.ndarray, tile_config: TileConfig | None = None, progress_callback=None) -> np.ndarray:
        """
        Jalankan pipeline sesuai urutan operasi dalam preset:
        denoise → deblur → artifact_reduction → upscale → sharpen → edge_enhancement

        Args:
            image: float32 numpy array, shape (H, W, C), range [0, 1]
            tile_config: konfigurasi tiling

        Returns:
            float32 numpy array, shape (H*scale, W*scale, C), range [0, 1]
        """
        input_was_pil = False
        try:
            from PIL import Image as PILImage
            if isinstance(image, PILImage.Image):
                input_was_pil = True
                image = np.array(image.convert("RGB")).astype(np.float32) / 255.0
        except Exception:  # noqa: BLE001
            input_was_pil = False

        tile_config = self._effective_tile_config(tile_config or TileConfig())
        if not self._fast_resize_active:
            self.last_performance_adapter = {"used": False}
            self.last_tiling = {"used": False}
        fast_result = self._resize_for_fast_preset(image, tile_config, progress_callback=progress_callback)
        if fast_result is not None:
            return self._to_pil_image(fast_result) if input_was_pil else fast_result

        if (
            self._is_directml_backend()
            and (
                not tile_config.auto_tile
                or max(image.shape[:2]) <= tile_config.tile_size
            )
        ):
            self.last_tiling = {
                "used": False,
                "tile_size": int(tile_config.tile_size),
                "tile_overlap": int(tile_config.overlap),
                "tile_count": 1,
            }
            result = self._process_image_directml_fast(image)
            if progress_callback is not None:
                progress_callback(1, 1)
            return self._to_pil_image(result) if input_was_pil else result

        if self._is_directml_backend() and tile_config.auto_tile:
            result = self._process_directml_tiled(image, tile_config, progress_callback)
            return self._to_pil_image(result) if input_was_pil else result

        if tile_config.auto_tile and _TILE_MANAGER_AVAILABLE:
            from pipeline.tile_manager import ProcessedTile
            tile_manager = TileManager()
            tiles = tile_manager.split(image, tile_config.tile_size, tile_config.overlap)
            self.last_tiling = {
                "used": True,
                "tile_size": int(tile_config.tile_size),
                "tile_overlap": int(tile_config.overlap),
                "tile_count": int(len(tiles)),
            }
            
            # BUGFIX: Remove nested threading untuk CPU backend
            # CPU backend sudah menggunakan ONNX Runtime internal threading (intra_op_num_threads)
            # yang akan memaksimalkan CPU usage tanpa perlu ThreadPoolExecutor
            # Nested threading (QThreadPool → ThreadPoolExecutor) menyebabkan deadlock
            
            # Check backend type untuk conditional parallel processing.
            # OpenCV DNN Super Resolution is memory-heavy and not safe to run
            # across many tiles concurrently on large images.
            backend_type = getattr(self.backend, "backend_type", "unknown")
            use_parallel = backend_type not in ("onnx_cpu", "opencv_sr") and len(tiles) > 4
            
            if use_parallel:
                # Parallel processing hanya untuk GPU backends
                from concurrent.futures import ThreadPoolExecutor
                import os
                
                max_workers = max(1, min(len(tiles), (os.cpu_count() or 4) - 1))
                
                def process_tile(tile):
                    try:
                        return ProcessedTile(
                            data=self._process_image(tile.data),
                            row=tile.row,
                            col=tile.col,
                            y_start=tile.y_start,
                            x_start=tile.x_start,
                            y_end=tile.y_end,
                            x_end=tile.x_end,
                            y_start_padded=tile.y_start_padded,
                            x_start_padded=tile.x_start_padded,
                            y_end_padded=tile.y_end_padded,
                            x_end_padded=tile.x_end_padded,
                        )
                    except Exception as e:
                        import logging
                        logging.error(f"Error processing tile {tile.row},{tile.col}: {e}")
                        raise
                
                processed_tiles = []
                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    for idx, processed in enumerate(executor.map(process_tile, tiles), start=1):
                        processed_tiles.append(processed)
                        if progress_callback is not None:
                            progress_callback(idx, len(tiles))
            else:
                # Sequential processing untuk CPU backend atau tiles sedikit
                # CPU backend: ONNX Runtime internal threading sudah optimal
                # Tiles sedikit: sequential lebih efisien (menghindari overhead)
                processed_tiles = []
                for idx, tile in enumerate(tiles, start=1):
                    processed_tiles.append(ProcessedTile(
                        data=self._process_image(tile.data),
                        row=tile.row,
                        col=tile.col,
                        y_start=tile.y_start,
                        x_start=tile.x_start,
                        y_end=tile.y_end,
                        x_end=tile.x_end,
                        y_start_padded=tile.y_start_padded,
                        x_start_padded=tile.x_start_padded,
                        y_end_padded=tile.y_end_padded,
                        x_end_padded=tile.x_end_padded,
                    ))
                    if progress_callback is not None:
                        progress_callback(idx, len(tiles))
            
            result = tile_manager.merge(processed_tiles, image.shape)
            return self._to_pil_image(result) if input_was_pil else result

        result = self._process_image(image)
        return self._to_pil_image(result) if input_was_pil else result

    def _to_pil_image(self, image: np.ndarray):
        """Convert float32 pipeline output to PIL for legacy direct callers."""
        from PIL import Image as PILImage

        uint8 = (np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)
        if uint8.ndim == 3 and uint8.shape[2] == 4:
            return PILImage.fromarray(uint8, mode="RGBA")
        return PILImage.fromarray(uint8[:, :, :3], mode="RGB")

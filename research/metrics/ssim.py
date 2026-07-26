import numpy as np
from skimage.metrics import structural_similarity
from typing import Any, Dict

from research.metrics.common import (
    MetricResult, 
    MetricStatus, 
    MetricError,
    validate_and_prepare_images,
    extract_color_channels
)

def calculate_ssim(
    ref: np.ndarray, 
    out: np.ndarray, 
    allow_alignment: bool = False,
    shave_pixels: int = 0,
    data_range: float = 255.0,
    win_size: int = 11,
    evaluate_alpha: bool = False,
    **kwargs
) -> MetricResult:
    """
    Calculates Structural Similarity Index (SSIM) securely.
    """
    parameters: Dict[str, Any] = {
        "allow_alignment": allow_alignment,
        "shave_pixels": shave_pixels,
        "data_range": data_range,
        "win_size": win_size,
        "evaluate_alpha": evaluate_alpha
    }
    
    try:
        ref_prep, out_prep = validate_and_prepare_images(
            ref, out, allow_alignment=allow_alignment, shave_pixels=shave_pixels
        )
        
        # Ensure image is large enough for win_size
        min_dim = min(ref_prep.shape[0], ref_prep.shape[1])
        if min_dim < win_size:
            raise MetricError(f"Image dimensions ({ref_prep.shape[:2]}) are too small for SSIM win_size={win_size}.")
            
        ref_color, ref_alpha = extract_color_channels(ref_prep)
        out_color, out_alpha = extract_color_channels(out_prep)
        
        # Prepare channel axis for SSIM (None for grayscale, -1 for multi-channel)
        channel_axis = -1 if ref_color.ndim == 3 else None
        
        if np.array_equal(ref_color, out_color):
            ssim_val = 1.0
        else:
            # Depending on skimage version, channel_axis is used instead of multichannel
            ssim_val = structural_similarity(
                ref_color, 
                out_color, 
                data_range=data_range,
                win_size=win_size,
                channel_axis=channel_axis
            )
            
        parameters["channels_evaluated"] = "color"
            
        if evaluate_alpha and ref_alpha is not None and out_alpha is not None:
            if np.array_equal(ref_alpha, out_alpha):
                ssim_alpha = 1.0
            else:
                ssim_alpha = structural_similarity(
                    ref_alpha, 
                    out_alpha, 
                    data_range=data_range,
                    win_size=win_size,
                    channel_axis=None
                )
            parameters["alpha_ssim"] = ssim_alpha
            parameters["channels_evaluated"] = "color+alpha"
            
            # Simple average if alpha is evaluated
            ssim_val = (ssim_val + ssim_alpha) / 2.0
            
        return MetricResult(
            name="ssim",
            status=MetricStatus.OK,
            value=float(ssim_val),
            unit="",
            parameters=parameters,
            error=None
        )
        
    except MetricError as e:
        return MetricResult(
            name="ssim",
            status=MetricStatus.ERROR,
            value=None,
            unit="",
            parameters=parameters,
            error=str(e)
        )
    except Exception as e:
        return MetricResult(
            name="ssim",
            status=MetricStatus.ERROR,
            value=None,
            unit="",
            parameters=parameters,
            error=f"Unexpected error: {str(e)}"
        )

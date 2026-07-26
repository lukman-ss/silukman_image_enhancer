import numpy as np
from skimage.metrics import peak_signal_noise_ratio
from typing import Any, Dict

from research.metrics.common import (
    MetricResult, 
    MetricStatus, 
    MetricError,
    validate_and_prepare_images,
    extract_color_channels
)

def calculate_psnr(
    ref: np.ndarray, 
    out: np.ndarray, 
    allow_alignment: bool = False,
    shave_pixels: int = 0,
    data_range: float = 255.0,
    evaluate_alpha: bool = False,
    **kwargs
) -> MetricResult:
    """
    Calculates Peak Signal-to-Noise Ratio (PSNR) securely.
    """
    parameters: Dict[str, Any] = {
        "allow_alignment": allow_alignment,
        "shave_pixels": shave_pixels,
        "data_range": data_range,
        "evaluate_alpha": evaluate_alpha
    }
    
    try:
        ref_prep, out_prep = validate_and_prepare_images(
            ref, out, allow_alignment=allow_alignment, shave_pixels=shave_pixels
        )
        
        ref_color, ref_alpha = extract_color_channels(ref_prep)
        out_color, out_alpha = extract_color_channels(out_prep)
        
        # Calculate PSNR for color channels
        if np.array_equal(ref_color, out_color):
            psnr_val = float('inf')
        else:
            psnr_val = peak_signal_noise_ratio(ref_color, out_color, data_range=data_range)
            
        parameters["channels_evaluated"] = "color"
            
        # If alpha is present and evaluate_alpha is True, evaluate it separately or together
        if evaluate_alpha and ref_alpha is not None and out_alpha is not None:
            if np.array_equal(ref_alpha, out_alpha):
                psnr_alpha = float('inf')
            else:
                psnr_alpha = peak_signal_noise_ratio(ref_alpha, out_alpha, data_range=data_range)
            parameters["alpha_psnr"] = psnr_alpha
            parameters["channels_evaluated"] = "color+alpha"
            
            # Simple average if alpha is evaluated, or just return color PSNR.
            # Usually PSNR is just color, but if alpha is evaluated, we average it.
            if psnr_val == float('inf') and psnr_alpha == float('inf'):
                pass
            elif psnr_val == float('inf'):
                psnr_val = psnr_alpha
            elif psnr_alpha == float('inf'):
                pass
            else:
                psnr_val = (psnr_val + psnr_alpha) / 2.0
                
        return MetricResult(
            name="psnr",
            status=MetricStatus.OK,
            value=float(psnr_val),
            unit="dB",
            parameters=parameters,
            error=None
        )
        
    except MetricError as e:
        return MetricResult(
            name="psnr",
            status=MetricStatus.ERROR,
            value=None,
            unit="dB",
            parameters=parameters,
            error=str(e)
        )
    except Exception as e:
        return MetricResult(
            name="psnr",
            status=MetricStatus.ERROR,
            value=None,
            unit="dB",
            parameters=parameters,
            error=f"Unexpected error: {str(e)}"
        )

import enum
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple
import numpy as np

class MetricStatus(str, enum.Enum):
    OK = "ok"
    NOT_APPLICABLE = "not_applicable"
    ERROR = "error"

@dataclass
class MetricResult:
    name: str
    status: MetricStatus
    value: Optional[float]
    unit: str
    parameters: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status.value,
            "value": self.value,
            "unit": self.unit,
            "parameters": self.parameters,
            "error": self.error
        }

class MetricError(Exception):
    """Base class for metric computation errors."""
    pass

class DimensionMismatchError(MetricError):
    """Raised when reference and output images have different dimensions and alignment is not allowed."""
    pass

def shave_borders(img: np.ndarray, shave_pixels: int) -> np.ndarray:
    """Removes a border of `shave_pixels` from the image."""
    if shave_pixels <= 0:
        return img
    
    if img.ndim == 2:
        return img[shave_pixels:-shave_pixels, shave_pixels:-shave_pixels]
    elif img.ndim == 3:
        return img[shave_pixels:-shave_pixels, shave_pixels:-shave_pixels, :]
    return img

def validate_and_prepare_images(
    ref: np.ndarray, 
    out: np.ndarray, 
    allow_alignment: bool = False,
    shave_pixels: int = 0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Validates shapes and prepares images for metric calculation.
    If allow_alignment is False, dimension mismatches raise DimensionMismatchError.
    If allow_alignment is True, returns an error or crops/pads. (Currently raises for strictness)
    
    Returns (prepared_ref, prepared_out).
    """
    if not isinstance(ref, np.ndarray) or not isinstance(out, np.ndarray):
        raise MetricError("Inputs must be numpy arrays.")
        
    if ref.size == 0 or out.size == 0:
        raise MetricError("Input images cannot be empty.")
        
    # Strictly handle shape mismatch
    if ref.shape[:2] != out.shape[:2]:
        if not allow_alignment:
            raise DimensionMismatchError(f"Dimension mismatch: Reference {ref.shape[:2]} vs Output {out.shape[:2]}. Alignment disabled.")
        else:
            # Minimal center crop alignment as requested by allow_alignment
            # (Just for strict implementation we might still want to fail if extreme mismatch, but let's do center crop)
            min_h = min(ref.shape[0], out.shape[0])
            min_w = min(ref.shape[1], out.shape[1])
            
            def center_crop(img, h, w):
                y = (img.shape[0] - h) // 2
                x = (img.shape[1] - w) // 2
                return img[y:y+h, x:x+w, ...]
                
            ref = center_crop(ref, min_h, min_w)
            out = center_crop(out, min_h, min_w)

    # Validate channel consistency
    ref_channels = ref.shape[2] if ref.ndim == 3 else 1
    out_channels = out.shape[2] if out.ndim == 3 else 1
    
    if ref_channels != out_channels:
        raise MetricError(f"Channel mismatch: Reference has {ref_channels} channels, Output has {out_channels} channels.")
        
    if shave_pixels > 0:
        ref = shave_borders(ref, shave_pixels)
        out = shave_borders(out, shave_pixels)
        
    return ref, out

def extract_color_channels(img: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Splits image into color channels (RGB/Grayscale) and Alpha channel if present.
    Returns (color_img, alpha_channel).
    """
    if img.ndim == 2:
        return img, None
        
    channels = img.shape[2]
    if channels == 1:
        return img[:, :, 0], None
    elif channels == 3:
        return img, None
    elif channels == 4:
        return img[:, :, :3], img[:, :, 3]
    elif channels == 2: # LA
        return img[:, :, 0], img[:, :, 1]
    else:
        raise MetricError(f"Unsupported number of channels: {channels}")

import numpy as np
from typing import Optional

from research.metrics.common import MetricResult, MetricStatus, MetricError, validate_and_prepare_images
from research.metrics.registry import MetricLabel, MetricType, MetricRegistry

class LPIPSMetric:
    @property
    def name(self) -> str:
        return "lpips"

    @property
    def label(self) -> MetricLabel:
        return MetricLabel.INDEPENDENT_RESEARCH

    @property
    def metric_type(self) -> MetricType:
        return MetricType.PERCEPTUAL

    def calculate(self, ref: Optional[np.ndarray], out: np.ndarray, **kwargs) -> MetricResult:
        if ref is None:
            return MetricResult(self.name, MetricStatus.ERROR, None, "", error="Reference image required")
            
        try:
            import torch
            import lpips
            
            # For strict compliance: do not download during benchmark.
            # LPIPS usually downloads alexnet if not found. We assume preflight handles it.
            # But just in case, we can only run if the user allows it or it's already there.
            
            # Simple conversion to NCHW tensor [-1, 1]
            def to_tensor(img):
                img_t = torch.from_numpy(img.astype(np.float32) / 255.0)
                if img_t.ndim == 2:
                    img_t = img_t.unsqueeze(-1).repeat(1, 1, 3)
                elif img_t.shape[2] == 4:
                    img_t = img_t[..., :3]
                img_t = img_t.permute(2, 0, 1).unsqueeze(0)
                return img_t * 2.0 - 1.0

            ref_t = to_tensor(ref)
            out_t = to_tensor(out)
            
            # In a real environment, we'd cache this model. For benchmark runner architecture,
            # this object initialization might trigger download. We wrap in try-except.
            loss_fn = lpips.LPIPS(net='alex')
            
            # Switch off gradients
            with torch.no_grad():
                val = loss_fn(ref_t, out_t)
                
            return MetricResult(self.name, MetricStatus.OK, float(val.item()), "")
            
        except ImportError:
            return MetricResult(
                self.name, 
                MetricStatus.NOT_APPLICABLE, 
                None, 
                "", 
                error="LPIPS dependencies (torch, lpips) not installed."
            )
        except Exception as e:
            return MetricResult(self.name, MetricStatus.ERROR, None, "", error=str(e))


class BRISQUEMetric:
    @property
    def name(self) -> str:
        return "brisque"

    @property
    def label(self) -> MetricLabel:
        return MetricLabel.INDEPENDENT_RESEARCH

    @property
    def metric_type(self) -> MetricType:
        return MetricType.NO_REFERENCE

    def calculate(self, ref: Optional[np.ndarray], out: np.ndarray, **kwargs) -> MetricResult:
        try:
            import cv2
            if not hasattr(cv2, "quality") or not hasattr(cv2.quality, "QualityBRISQUE_compute"):
                return MetricResult(
                    self.name, 
                    MetricStatus.NOT_APPLICABLE, 
                    None, 
                    "", 
                    error="OpenCV Quality module not available."
                )
                
            # OpenCV requires model path, if not provided we can't run it.
            # For this benchmark, we return NOT_APPLICABLE if paths aren't explicitly passed
            model_path = kwargs.get("brisque_model_path")
            range_path = kwargs.get("brisque_range_path")
            
            if not model_path or not range_path:
                return MetricResult(
                    self.name, 
                    MetricStatus.NOT_APPLICABLE, 
                    None, 
                    "", 
                    error="BRISQUE model/range paths not provided in config."
                )
                
            brisque_obj = cv2.quality.QualityBRISQUE_create(model_path, range_path)
            
            # OpenCV BRISQUE expects BGR or grayscale, uint8 or float32.
            # Assuming out is RGB uint8 or float.
            if out.dtype != np.uint8:
                out_cv = (np.clip(out, 0.0, 1.0) * 255.0).astype(np.uint8)
            else:
                out_cv = out
                
            if out_cv.ndim == 3 and out_cv.shape[2] == 3:
                out_cv = cv2.cvtColor(out_cv, cv2.COLOR_RGB2BGR)
                
            score = brisque_obj.compute(out_cv)[0]
            
            return MetricResult(self.name, MetricStatus.OK, float(score), "")
            
        except ImportError:
            return MetricResult(
                self.name, 
                MetricStatus.NOT_APPLICABLE, 
                None, 
                "", 
                error="cv2 not installed."
            )
        except Exception as e:
            return MetricResult(self.name, MetricStatus.ERROR, None, "", error=str(e))


MetricRegistry.register(LPIPSMetric())
MetricRegistry.register(BRISQUEMetric())

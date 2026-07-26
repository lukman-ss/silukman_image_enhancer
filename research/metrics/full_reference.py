import numpy as np
from typing import Optional

from research.metrics.common import MetricResult, MetricStatus, MetricError, validate_and_prepare_images
from research.metrics.registry import MetricLabel, MetricType, ResearchMetric, MetricRegistry
from research.metrics.psnr import calculate_psnr
from research.metrics.ssim import calculate_ssim

class MSEMetric:
    @property
    def name(self) -> str:
        return "mse"

    @property
    def label(self) -> MetricLabel:
        return MetricLabel.INDEPENDENT_RESEARCH

    @property
    def metric_type(self) -> MetricType:
        return MetricType.FULL_REFERENCE

    def calculate(
        self, 
        ref: Optional[np.ndarray], 
        out: np.ndarray, 
        allow_alignment: bool = False,
        **kwargs
    ) -> MetricResult:
        if ref is None:
            return MetricResult(self.name, MetricStatus.ERROR, None, "", error="Reference image required")
            
        try:
            ref_prep, out_prep = validate_and_prepare_images(ref, out, allow_alignment=allow_alignment)
            mse_val = float(np.mean((ref_prep.astype(np.float64) - out_prep.astype(np.float64)) ** 2))
            return MetricResult(self.name, MetricStatus.OK, mse_val, "", {"allow_alignment": allow_alignment})
        except MetricError as e:
            return MetricResult(self.name, MetricStatus.ERROR, None, "", error=str(e))
        except Exception as e:
            return MetricResult(self.name, MetricStatus.ERROR, None, "", error=f"Unexpected error: {str(e)}")


class MAEMetric:
    @property
    def name(self) -> str:
        return "mae"

    @property
    def label(self) -> MetricLabel:
        return MetricLabel.INDEPENDENT_RESEARCH

    @property
    def metric_type(self) -> MetricType:
        return MetricType.FULL_REFERENCE

    def calculate(
        self, 
        ref: Optional[np.ndarray], 
        out: np.ndarray, 
        allow_alignment: bool = False,
        **kwargs
    ) -> MetricResult:
        if ref is None:
            return MetricResult(self.name, MetricStatus.ERROR, None, "", error="Reference image required")
            
        try:
            ref_prep, out_prep = validate_and_prepare_images(ref, out, allow_alignment=allow_alignment)
            mae_val = float(np.mean(np.abs(ref_prep.astype(np.float64) - out_prep.astype(np.float64))))
            return MetricResult(self.name, MetricStatus.OK, mae_val, "", {"allow_alignment": allow_alignment})
        except MetricError as e:
            return MetricResult(self.name, MetricStatus.ERROR, None, "", error=str(e))
        except Exception as e:
            return MetricResult(self.name, MetricStatus.ERROR, None, "", error=f"Unexpected error: {str(e)}")


class PSNRMetric:
    @property
    def name(self) -> str:
        return "psnr"

    @property
    def label(self) -> MetricLabel:
        return MetricLabel.INDEPENDENT_RESEARCH

    @property
    def metric_type(self) -> MetricType:
        return MetricType.FULL_REFERENCE

    def calculate(self, ref: Optional[np.ndarray], out: np.ndarray, **kwargs) -> MetricResult:
        if ref is None:
            return MetricResult(self.name, MetricStatus.ERROR, None, "dB", error="Reference image required")
        return calculate_psnr(ref, out, **kwargs)


class SSIMMetric:
    @property
    def name(self) -> str:
        return "ssim"

    @property
    def label(self) -> MetricLabel:
        return MetricLabel.INDEPENDENT_RESEARCH

    @property
    def metric_type(self) -> MetricType:
        return MetricType.FULL_REFERENCE

    def calculate(self, ref: Optional[np.ndarray], out: np.ndarray, **kwargs) -> MetricResult:
        if ref is None:
            return MetricResult(self.name, MetricStatus.ERROR, None, "", error="Reference image required")
        return calculate_ssim(ref, out, **kwargs)


MetricRegistry.register(MSEMetric())
MetricRegistry.register(MAEMetric())
MetricRegistry.register(PSNRMetric())
MetricRegistry.register(SSIMMetric())

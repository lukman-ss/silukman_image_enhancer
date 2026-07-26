import numpy as np
from typing import Optional

from research.metrics.common import MetricResult, MetricStatus
from research.metrics.registry import MetricLabel, MetricType, MetricRegistry
from app.quality_scorer import (
    _sobel_energy, 
    _laplacian_variance, 
    _edge_density, 
    _mad_noise, 
    _to_gray_float
)

class InternalMetricBase:
    @property
    def label(self) -> MetricLabel:
        return MetricLabel.INTERNAL_GATE

    @property
    def metric_type(self) -> MetricType:
        return MetricType.INTERNAL

class SobelEnergyMetric(InternalMetricBase):
    @property
    def name(self) -> str:
        return "sobel_energy"

    def calculate(self, ref: Optional[np.ndarray], out: np.ndarray, **kwargs) -> MetricResult:
        try:
            gray = _to_gray_float(out)
            val = _sobel_energy(gray)
            return MetricResult(self.name, MetricStatus.OK, float(val), "")
        except Exception as e:
            return MetricResult(self.name, MetricStatus.ERROR, None, "", error=str(e))

class LaplacianVarianceMetric(InternalMetricBase):
    @property
    def name(self) -> str:
        return "laplacian_variance"

    def calculate(self, ref: Optional[np.ndarray], out: np.ndarray, **kwargs) -> MetricResult:
        try:
            gray = _to_gray_float(out)
            val = _laplacian_variance(gray)
            return MetricResult(self.name, MetricStatus.OK, float(val), "")
        except Exception as e:
            return MetricResult(self.name, MetricStatus.ERROR, None, "", error=str(e))

class CannyEdgeDensityMetric(InternalMetricBase):
    @property
    def name(self) -> str:
        return "canny_edge_density"

    def calculate(self, ref: Optional[np.ndarray], out: np.ndarray, **kwargs) -> MetricResult:
        try:
            gray = _to_gray_float(out)
            val = _edge_density(gray)
            return MetricResult(self.name, MetricStatus.OK, float(val), "")
        except Exception as e:
            return MetricResult(self.name, MetricStatus.ERROR, None, "", error=str(e))

class MadNoiseMetric(InternalMetricBase):
    @property
    def name(self) -> str:
        return "mad_noise"

    def calculate(self, ref: Optional[np.ndarray], out: np.ndarray, **kwargs) -> MetricResult:
        try:
            gray = _to_gray_float(out)
            val = _mad_noise(gray)
            return MetricResult(self.name, MetricStatus.OK, float(val), "")
        except Exception as e:
            return MetricResult(self.name, MetricStatus.ERROR, None, "", error=str(e))

class FaceNaturalnessMetric(InternalMetricBase):
    @property
    def name(self) -> str:
        return "face_naturalness"

    def calculate(self, ref: Optional[np.ndarray], out: np.ndarray, **kwargs) -> MetricResult:
        # In Silukman, face naturalness isn't purely a generic function in quality_scorer, 
        # it is often tied to portrait processing. We can mock it or return NOT_APPLICABLE 
        # if the real analyzer is unavailable.
        return MetricResult(self.name, MetricStatus.NOT_APPLICABLE, None, "", error="Standalone face_naturalness extractor not fully decoupled from DeepFace yet")

MetricRegistry.register(SobelEnergyMetric())
MetricRegistry.register(LaplacianVarianceMetric())
MetricRegistry.register(CannyEdgeDensityMetric())
MetricRegistry.register(MadNoiseMetric())
MetricRegistry.register(FaceNaturalnessMetric())

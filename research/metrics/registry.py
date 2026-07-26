import enum
from typing import Dict, List, Optional, Protocol
import numpy as np

from research.metrics.common import MetricResult

class MetricLabel(str, enum.Enum):
    INDEPENDENT_RESEARCH = "independent_research_metrics"
    INTERNAL_GATE = "internal_gate_metrics"

class MetricType(str, enum.Enum):
    FULL_REFERENCE = "full_reference"
    NO_REFERENCE = "no_reference"
    PERCEPTUAL = "perceptual"
    CATEGORY = "category"
    INTERNAL = "internal"

class ResearchMetric(Protocol):
    @property
    def name(self) -> str:
        ...

    @property
    def label(self) -> MetricLabel:
        ...
        
    @property
    def metric_type(self) -> MetricType:
        ...

    def calculate(
        self, 
        ref: Optional[np.ndarray], 
        out: np.ndarray, 
        **kwargs
    ) -> MetricResult:
        ...

class MetricRegistry:
    _metrics: Dict[str, ResearchMetric] = {}

    @classmethod
    def register(cls, metric: ResearchMetric) -> None:
        cls._metrics[metric.name] = metric

    @classmethod
    def get(cls, name: str) -> Optional[ResearchMetric]:
        return cls._metrics.get(name)

    @classmethod
    def get_all(cls) -> List[ResearchMetric]:
        return list(cls._metrics.values())
        
    @classmethod
    def clear(cls) -> None:
        cls._metrics.clear()

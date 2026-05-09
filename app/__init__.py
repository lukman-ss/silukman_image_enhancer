"""Application layer — QueueManager, Analyzer, PresetRegistry, PreviewWorker, PreviewController."""

from app.analyzer import Analyzer
from app.preview_worker import PreviewController, PreviewWorker
from app.models import (
    AnalysisResult,
    EnhancementMode,
    ExportConfig,
    Job,
    JobStatus,
    MemoryEstimate,
    NamingMode,
    Operation,
    OperationType,
    OutputFormat,
    OverwriteMode,
    Preset,
    TileConfig,
)
from app.preset_registry import PresetRegistry

__all__ = [
    "Analyzer",
    "QueueManager",
    "PreviewWorker",
    "PreviewController",
    "AnalysisResult",
    "EnhancementMode",
    "ExportConfig",
    "Job",
    "JobStatus",
    "MemoryEstimate",
    "NamingMode",
    "Operation",
    "OperationType",
    "OutputFormat",
    "OverwriteMode",
    "Preset",
    "PresetRegistry",
    "TileConfig",
]


def __getattr__(name: str):
    """Lazy-load QueueManager to avoid circular imports."""
    if name == "QueueManager":
        from app.queue_manager import QueueManager
        return QueueManager
    raise AttributeError(f"module 'app' has no attribute {name!r}")

"""Image pipeline layer — TileManager, Exporter, FaceDetector, Pipeline."""
# Lazy imports to avoid circular dependency with app package.

from pipeline.tile_manager import Tile, ProcessedTile, TileManager

__all__ = ["Exporter", "FaceDetector", "FaceRegion", "Pipeline", "Tile", "ProcessedTile", "TileManager"]


def __getattr__(name: str):  # noqa: N807
    """Lazy-load heavy submodules to avoid circular imports at package init."""
    if name == "Exporter":
        from pipeline.exporter import Exporter
        return Exporter
    if name in ("FaceDetector", "FaceRegion"):
        from pipeline.face_detector import FaceDetector, FaceRegion
        if name == "FaceDetector":
            return FaceDetector
        return FaceRegion
    if name == "Pipeline":
        from pipeline.pipeline import Pipeline
        return Pipeline
    raise AttributeError(f"module 'pipeline' has no attribute {name!r}")

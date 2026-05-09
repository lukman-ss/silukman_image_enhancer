"""Test script untuk debug CPU backend dengan gambar real."""
import sys
import logging
import time
from pathlib import Path
from PySide6.QtCore import QCoreApplication, QEventLoop
from PySide6.QtWidgets import QApplication

# Setup logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

from app.models import (
    EnhancementMode,
    ExportConfig,
    Job,
    JobStatus,
    NamingMode,
    Operation,
    OperationType,
    OverwriteMode,
    OutputFormat,
    Preset,
    TileConfig,
)
from app.queue_manager import QueueManager
from inference.onnx_cpu import OnnxCpuBackend
from pipeline.pipeline import Pipeline


def main():
    """Test CPU backend dengan gambar real."""
    # Create Qt application
    app = QApplication(sys.argv)
    
    # Path ke gambar test (sesuaikan dengan gambar yang ada)
    source_path = Path("IMG_20250426_165332_788.jpg")
    if not source_path.exists():
        logger.error(f"File tidak ditemukan: {source_path}")
        return
    
    logger.info(f"Testing dengan gambar: {source_path}")
    
    # Create output folder
    output_folder = Path("test_output")
    output_folder.mkdir(exist_ok=True)
    
    # Create preset
    preset = Preset(
        name="Fast",
        operations=[Operation(op_type=OperationType.UPSCALE)],
        model_id="test_model",
        enhancement_mode=EnhancementMode.PHOTO,
    )
    
    # Create job
    job = Job(
        job_id="test_real_image",
        source_path=source_path,
        preset=preset,
        scale_factor=2,
        enhancement_mode=EnhancementMode.PHOTO,
        status=JobStatus.PENDING,
    )
    
    # Setup queue manager
    queue_manager = QueueManager()
    queue_manager.add_job(job)
    
    # Track progress
    progress_updates = []
    
    def on_progress(job_id: str, percent: int):
        progress_updates.append(percent)
        logger.info(f"Progress: {percent}%")
    
    def on_completed(job_id: str):
        logger.info(f"Job completed: {job_id}")
    
    def on_failed(job_id: str, msg: str):
        logger.error(f"Job failed: {job_id} - {msg}")
    
    queue_manager.job_progress.connect(on_progress)
    queue_manager.job_completed.connect(on_completed)
    queue_manager.job_failed.connect(on_failed)
    
    # Create CPU backend (mock for testing without model)
    from unittest.mock import MagicMock
    import numpy as np
    
    backend = MagicMock()
    backend.backend_type = "onnx_cpu"
    
    def fake_run(img: np.ndarray) -> np.ndarray:
        logger.debug(f"Processing tile: {img.shape}")
        time.sleep(0.05)  # Simulate processing
        h, w = img.shape[:2]
        c = img.shape[2] if img.ndim == 3 else 1
        return np.random.random((h * 2, w * 2, c)).astype(np.float32)
    
    backend.run.side_effect = fake_run
    
    def pipeline_factory(j: Job) -> Pipeline:
        return Pipeline(j.preset, backend)
    
    # Export config
    export_config = ExportConfig(
        output_format=OutputFormat.PNG,
        output_folder=output_folder,
        naming_mode=NamingMode.SUFFIX,
        overwrite_mode=OverwriteMode.SUFFIX,
        preserve_exif=False,
    )
    
    # Tile config
    tile_config = TileConfig(auto_tile=True, tile_size=512, overlap=16)
    
    logger.info("Starting batch processing...")
    start_time = time.time()
    
    # Start batch
    queue_manager.start_batch(
        pipeline_factory=pipeline_factory,
        export_config=export_config,
        tile_config=tile_config,
    )
    
    # Process Qt events untuk memastikan signals delivered
    logger.info("Processing Qt events...")
    timeout_ms = 60000  # 60 seconds
    elapsed_ms = 0
    
    while job.status == JobStatus.RUNNING and elapsed_ms < timeout_ms:
        app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 100)
        time.sleep(0.1)
        elapsed_ms += 100
        
        # Log status setiap 5 detik
        if elapsed_ms % 5000 == 0:
            logger.info(f"Status: {job.status}, Progress: {progress_updates[-1] if progress_updates else 'N/A'}%")
    
    processing_time = time.time() - start_time
    
    logger.info(f"Processing completed in {processing_time:.2f}s")
    logger.info(f"Final status: {job.status}")
    logger.info(f"Progress updates: {progress_updates}")
    
    if job.status == JobStatus.COMPLETED:
        logger.info(f"Output: {job.output_path}")
    elif job.status == JobStatus.FAILED:
        logger.error(f"Error: {job.error_message}")
    else:
        logger.warning(f"Job did not complete (status: {job.status})")


if __name__ == "__main__":
    main()

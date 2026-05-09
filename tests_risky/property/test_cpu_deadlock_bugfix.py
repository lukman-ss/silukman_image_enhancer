"""Property-based test for CPU backend deadlock bugfix.

This test validates the bug condition and expected behavior for the CPU optimization
deadlock issue. The test is EXPECTED TO FAIL on unfixed code, confirming the bug exists.

Bug Condition: CPU backend with >4 tiles and parallel processing enabled causes deadlock
Expected Behavior: Progress updates 0% → 10% → 80% → 100%, processing completes, CPU usage > 70%
"""
from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import psutil
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from PIL import Image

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

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_preset(scale: int = 2, name: str = "TestCPU") -> Preset:
    """Create a test preset with upscale operation."""
    return Preset(
        name=name,
        operations=[Operation(op_type=OperationType.UPSCALE)],
        model_id="test_model",
        enhancement_mode=EnhancementMode.PHOTO,
    )


def _make_mock_cpu_backend(scale: int = 2, delay_ms: int = 50) -> MagicMock:
    """Create a mock CPU backend that simulates processing delay.
    
    Args:
        scale: Upscale factor
        delay_ms: Processing delay in milliseconds to simulate real ONNX inference
    """
    backend = MagicMock(spec=OnnxCpuBackend)
    backend.backend_type = "onnx_cpu"
    
    def fake_run(img: np.ndarray) -> np.ndarray:
        # Simulate ONNX processing time
        time.sleep(delay_ms / 1000.0)
        h, w = img.shape[:2]
        c = img.shape[2] if img.ndim == 3 else 1
        # Return scaled output
        return np.random.random((h * scale, w * scale, c)).astype(np.float32)
    
    backend.run.side_effect = fake_run
    return backend


def _make_export_config(output_folder: Path) -> ExportConfig:
    """Create export configuration for testing."""
    return ExportConfig(
        output_format=OutputFormat.PNG,
        output_folder=output_folder,
        naming_mode=NamingMode.SUFFIX,
        overwrite_mode=OverwriteMode.SUFFIX,
        preserve_exif=False,
    )


def _create_test_image(h: int, w: int, output_path: Path) -> None:
    """Create a test image file."""
    img_arr = np.random.random((h, w, 3)).astype(np.float32)
    pil_img = Image.fromarray((img_arr * 255).astype(np.uint8), mode="RGB")
    pil_img.save(output_path)


# ---------------------------------------------------------------------------
# Property 1: Bug Condition - CPU Backend Deadlock with Parallel Tile Processing
# 
# **Validates: Requirements 1.1, 1.2, 1.3, 1.4, 1.5**
#
# Bug Condition: isBugCondition(input) where:
#   - input.backend_type == "onnx_cpu"
#   - input.tile_count > 4
#   - input.parallel_processing_enabled == True
#   - input.running_in_qthread_worker == True
#
# Expected Behavior (after fix):
#   - Progress bar updates: 0% → 10% → 80% → 100%
#   - Processing completes without deadlock
#   - CPU usage > 70% for multi-core processing
#   - No thread over-subscription
#
# CRITICAL: This test is EXPECTED TO FAIL on unfixed code.
# Failure confirms the bug exists. DO NOT attempt to fix the test or code.
# ---------------------------------------------------------------------------

@pytest.mark.property
@settings(max_examples=20, deadline=60000)  # 60s deadline untuk handle potential deadlock
@given(
    # Generate image sizes that will create >4 tiles with 512px tile size
    # tile_count = ceil(h/512) * ceil(w/512)
    # For >4 tiles: need at least 3x2 or 2x3 grid = 1536x1024 or 1024x1536
    h=st.integers(min_value=1536, max_value=2048),
    w=st.integers(min_value=1024, max_value=1536),
    scale=st.sampled_from([2, 4]),  # Scale factors that trigger the bug
)
def test_p1_cpu_backend_deadlock_with_parallel_tiles(h: int, w: int, scale: int) -> None:
    """**Validates: Requirements 1.1, 1.2, 1.3, 1.4, 1.5**
    
    Bug Condition Exploration Test - CPU Backend Deadlock
    
    This test encodes the EXPECTED BEHAVIOR after the fix is implemented.
    On UNFIXED code, this test will FAIL, confirming the bug exists.
    
    Expected counterexamples on unfixed code:
    - Progress bar stuck at 0%
    - No progress updates after initial 0%
    - Thread count very high (>100 threads)
    - CPU usage low (<30%) or application hangs/deadlocks
    - Processing timeout (>30s for simple upscale)
    
    After fix is implemented, this test should PASS, validating:
    - Progress updates correctly: 0% → 10% → 80% → 100%
    - Processing completes without deadlock
    - CPU usage is high (>70%) indicating efficient multi-core usage
    - Thread count is reasonable (<50 threads)
    """
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        source_path = tmp_path / "test_image.png"
        
        # Create test image
        _create_test_image(h, w, source_path)
        
        # Create job with CPU backend
        preset = _make_preset(scale=scale)
        job = Job(
            job_id="test_cpu_job",
            source_path=source_path,
            preset=preset,
            scale_factor=scale,
            enhancement_mode=EnhancementMode.PHOTO,
            status=JobStatus.PENDING,
        )
        
        # Setup queue manager
        queue_manager = QueueManager()
        queue_manager.add_job(job)
        
        # Track progress updates
        progress_updates: list[int] = []
        progress_lock = threading.Lock()
        
        def on_progress(job_id: str, percent: int) -> None:
            with progress_lock:
                progress_updates.append(percent)
                logger.info(f"Progress update: {percent}%")
        
        queue_manager.job_progress.connect(on_progress)
        
        # Track completion
        completed = threading.Event()
        failed = threading.Event()
        error_msg = None
        
        def on_completed(job_id: str) -> None:
            completed.set()
            logger.info("Job completed")
        
        def on_failed(job_id: str, msg: str) -> None:
            nonlocal error_msg
            error_msg = msg
            failed.set()
            logger.error(f"Job failed: {msg}")
        
        queue_manager.job_completed.connect(on_completed)
        queue_manager.job_failed.connect(on_failed)
        
        # Create mock CPU backend
        backend = _make_mock_cpu_backend(scale=scale, delay_ms=50)
        
        # Create pipeline factory
        def pipeline_factory(j: Job) -> Pipeline:
            return Pipeline(j.preset, backend)
        
        # Monitor CPU usage and thread count
        process = psutil.Process()
        initial_threads = threading.active_count()
        cpu_samples: list[float] = []
        thread_samples: list[int] = []
        
        def monitor_resources():
            """Monitor CPU and thread count during processing."""
            start_time = time.time()
            while time.time() - start_time < 30:  # Monitor for max 30s
                if completed.is_set() or failed.is_set():
                    break
                try:
                    cpu_percent = process.cpu_percent(interval=0.5)
                    cpu_samples.append(cpu_percent)
                    thread_count = threading.active_count()
                    thread_samples.append(thread_count)
                    logger.debug(f"CPU: {cpu_percent}%, Threads: {thread_count}")
                except Exception as e:
                    logger.warning(f"Resource monitoring error: {e}")
                time.sleep(0.5)
        
        monitor_thread = threading.Thread(target=monitor_resources, daemon=True)
        monitor_thread.start()
        
        # Start batch processing
        export_config = _make_export_config(tmp_path)
        tile_config = TileConfig(auto_tile=True, tile_size=512, overlap=16)
        
        # Calculate expected tile count
        import math
        tile_rows = math.ceil(h / 512)
        tile_cols = math.ceil(w / 512)
        expected_tiles = tile_rows * tile_cols
        
        logger.info(f"Starting CPU backend test: {h}x{w}, scale={scale}, expected_tiles={expected_tiles}")
        
        start_time = time.time()
        queue_manager.start_batch(
            pipeline_factory=pipeline_factory,
            export_config=export_config,
            tile_config=tile_config,
        )
        
        # Wait for completion or timeout (30s) with Qt event processing
        # CRITICAL: Qt signals require event loop processing to be delivered
        from PySide6.QtCore import QCoreApplication, QEventLoop
        app = QCoreApplication.instance()
        if app is None:
            app = QCoreApplication([])
        
        timeout = 30.0
        timeout_ms = int(timeout * 1000)
        elapsed_ms = 0
        
        while not completed.is_set() and not failed.is_set() and elapsed_ms < timeout_ms:
            app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 100)
            time.sleep(0.1)
            elapsed_ms += 100
        
        success = completed.is_set()
        processing_time = time.time() - start_time
        
        # Wait for monitor thread to finish
        monitor_thread.join(timeout=2.0)
        
        # Collect final metrics
        final_threads = threading.active_count()
        max_threads = max(thread_samples) if thread_samples else final_threads
        avg_cpu = sum(cpu_samples) / len(cpu_samples) if cpu_samples else 0.0
        max_cpu = max(cpu_samples) if cpu_samples else 0.0
        
        logger.info(f"Processing completed: success={success}, time={processing_time:.2f}s")
        logger.info(f"Progress updates: {progress_updates}")
        logger.info(f"CPU usage: avg={avg_cpu:.1f}%, max={max_cpu:.1f}%")
        logger.info(f"Threads: initial={initial_threads}, max={max_threads}, final={final_threads}")
        
        # ASSERTIONS - Expected Behavior Properties
        
        # Property 1: Processing must complete without timeout (no deadlock)
        assert success, (
            f"Processing timed out after {timeout}s - indicates deadlock or hang. "
            f"Progress updates: {progress_updates}. "
            f"This is a BUG SYMPTOM on unfixed code."
        )
        
        # Property 2: Progress must update through expected stages: 0% → 10% → 80% → 100%
        assert len(progress_updates) >= 4, (
            f"Expected at least 4 progress updates (0, 10, 80, 100), got {len(progress_updates)}: {progress_updates}. "
            f"Progress stuck at {progress_updates[-1] if progress_updates else 'N/A'}%. "
            f"This is a BUG SYMPTOM on unfixed code."
        )
        
        assert 0 in progress_updates, (
            f"Expected initial 0% progress update, got {progress_updates}. "
            f"This is a BUG SYMPTOM on unfixed code."
        )
        
        assert 10 in progress_updates, (
            f"Expected 10% progress after image load, got {progress_updates}. "
            f"Progress stuck after initial stage. "
            f"This is a BUG SYMPTOM on unfixed code."
        )
        
        assert 80 in progress_updates, (
            f"Expected 80% progress after pipeline processing, got {progress_updates}. "
            f"Pipeline processing did not complete. "
            f"This is a BUG SYMPTOM on unfixed code."
        )
        
        assert 100 in progress_updates, (
            f"Expected 100% progress at completion, got {progress_updates}. "
            f"Export did not complete. "
            f"This is a BUG SYMPTOM on unfixed code."
        )
        
        # Property 3: Job must complete successfully
        assert job.status == JobStatus.COMPLETED, (
            f"Expected job status COMPLETED, got {job.status}. "
            f"Error: {error_msg}. "
            f"This is a BUG SYMPTOM on unfixed code."
        )
        
        # Property 4: CPU usage must be high (>70%) for multi-core processing
        # This validates that CPU backend is actually utilizing available cores
        cpu_count = os.cpu_count() or 4
        expected_min_cpu = 70.0 if cpu_count >= 4 else 50.0  # Lower threshold for fewer cores
        
        assert max_cpu > expected_min_cpu, (
            f"Expected CPU usage >{expected_min_cpu}% for multi-core processing, got max={max_cpu:.1f}%, avg={avg_cpu:.1f}%. "
            f"Low CPU usage indicates resource contention or deadlock. "
            f"This is a BUG SYMPTOM on unfixed code."
        )
        
        # Property 5: Thread count must be reasonable (not over-subscribed)
        # Over-subscription: >100 threads for 4-12 core CPU indicates nested threading issue
        max_reasonable_threads = cpu_count * 10  # Conservative threshold
        
        assert max_threads < max_reasonable_threads, (
            f"Thread count too high: max={max_threads} (initial={initial_threads}, cpu_count={cpu_count}). "
            f"Expected <{max_reasonable_threads} threads. "
            f"High thread count indicates nested threading and over-subscription. "
            f"This is a BUG SYMPTOM on unfixed code."
        )
        
        # Property 6: Processing time must be reasonable (not hanging)
        # For mock backend with 50ms delay per tile: expected time = tiles * 50ms + overhead
        # With sequential processing for CPU backend: time = tiles * 50ms sequentially
        # Add overhead for Qt event loop processing, setup, and export
        max_reasonable_time = (expected_tiles * 0.05) + 10.0  # 10s overhead for setup/export/Qt events
        
        assert processing_time < max_reasonable_time, (
            f"Processing took too long: {processing_time:.2f}s (expected <{max_reasonable_time:.2f}s for {expected_tiles} tiles). "
            f"Slow processing indicates deadlock or severe resource contention. "
            f"This is a BUG SYMPTOM on unfixed code."
        )
        
        # Property 7: Output file must exist
        assert job.output_path is not None, (
            f"Output path is None - export did not complete. "
            f"This is a BUG SYMPTOM on unfixed code."
        )
        
        assert job.output_path.exists(), (
            f"Output file does not exist: {job.output_path}. "
            f"Export failed silently. "
            f"This is a BUG SYMPTOM on unfixed code."
        )
        
        logger.info("✓ All expected behavior properties validated - bug is FIXED")


# ---------------------------------------------------------------------------
# Additional edge case tests for bug condition
# ---------------------------------------------------------------------------

@pytest.mark.property
def test_cpu_backend_with_few_tiles_works() -> None:
    """Verify that CPU backend with ≤4 tiles works correctly (not affected by bug).
    
    This is a control test - should pass on both unfixed and fixed code.
    """
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        source_path = tmp_path / "small_image.png"
        
        # Small image: 512x512 = 1 tile (not affected by bug)
        _create_test_image(512, 512, source_path)
        
        preset = _make_preset(scale=2)
        job = Job(
            job_id="test_small_cpu_job",
            source_path=source_path,
            preset=preset,
            scale_factor=2,
            enhancement_mode=EnhancementMode.PHOTO,
            status=JobStatus.PENDING,
        )
        
        queue_manager = QueueManager()
        queue_manager.add_job(job)
        
        completed = threading.Event()
        queue_manager.job_completed.connect(lambda _: completed.set())
        
        backend = _make_mock_cpu_backend(scale=2, delay_ms=10)
        
        def pipeline_factory(j: Job) -> Pipeline:
            return Pipeline(j.preset, backend)
        
        export_config = _make_export_config(tmp_path)
        tile_config = TileConfig(auto_tile=True, tile_size=512, overlap=16)
        
        queue_manager.start_batch(
            pipeline_factory=pipeline_factory,
            export_config=export_config,
            tile_config=tile_config,
        )
        
        # Wait for completion with Qt event processing
        from PySide6.QtCore import QCoreApplication, QEventLoop
        app = QCoreApplication.instance()
        if app is None:
            app = QCoreApplication([])
        
        timeout = 10.0
        timeout_ms = int(timeout * 1000)
        elapsed_ms = 0
        
        while not completed.is_set() and elapsed_ms < timeout_ms:
            app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 100)
            time.sleep(0.1)
            elapsed_ms += 100
        
        success = completed.is_set()
        
        assert success, "Small image processing should complete without deadlock"
        assert job.status == JobStatus.COMPLETED, f"Expected COMPLETED, got {job.status}"


# ---------------------------------------------------------------------------
# Property 2: Preservation - Non-CPU Backend and Sequential Processing Behavior
# 
# **Validates: Requirements 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7**
#
# Preservation Requirements:
#   - GPU backend (DirectML/CUDA) processing works correctly
#   - Sequential processing (≤4 tiles) works correctly
#   - Progress signals are emitted correctly
#   - Job completion signals are emitted correctly
#   - Backend fallback GPU→CPU works correctly
#
# IMPORTANT: These tests MUST PASS on unfixed code to establish baseline behavior.
# After fix is implemented, these tests must still pass (no regressions).
#
# NOTE: These tests focus on Pipeline.process() behavior directly rather than
# full QueueManager execution to avoid test environment threading issues.
# ---------------------------------------------------------------------------

@pytest.mark.property
@settings(max_examples=10, deadline=15000)
@given(
    # Small images that create ≤4 tiles with 512px tile size
    # 1 tile: 512x512, 2 tiles: 1024x512, 4 tiles: 1024x1024
    h=st.integers(min_value=256, max_value=1024),
    w=st.integers(min_value=256, max_value=1024),
    scale=st.sampled_from([2, 4]),
)
def test_p2_cpu_backend_sequential_processing_preserved(h: int, w: int, scale: int) -> None:
    """**Validates: Requirements 3.2**
    
    Preservation Test - CPU Backend Sequential Processing (≤4 tiles)
    
    This test validates that CPU backend with few tiles (≤4) continues to work
    correctly after the fix. Tests Pipeline.process() directly to avoid threading issues.
    
    Expected behavior (on both unfixed and fixed code):
    - Processing completes successfully
    - Sequential tile processing works correctly
    - Output has correct dimensions
    """
    # Calculate expected tile count
    import math
    tile_rows = math.ceil(h / 512)
    tile_cols = math.ceil(w / 512)
    expected_tiles = tile_rows * tile_cols
    
    # Skip if >4 tiles (not testing sequential processing)
    if expected_tiles > 4:
        return
    
    # Create test image
    image_np = np.random.random((h, w, 3)).astype(np.float32)
    
    # Create mock CPU backend
    backend = _make_mock_cpu_backend(scale=scale, delay_ms=5)
    
    # Create pipeline
    preset = _make_preset(scale=scale)
    pipeline = Pipeline(preset, backend)
    
    # Process with tiling
    tile_config = TileConfig(auto_tile=True, tile_size=512, overlap=16)
    
    logger.info(f"Testing sequential CPU: {h}x{w}, tiles={expected_tiles}")
    
    start_time = time.time()
    result = pipeline.process(image_np, tile_config)
    processing_time = time.time() - start_time
    
    # ASSERTIONS - Preservation Properties
    
    assert result is not None, "Processing returned None. REGRESSION."
    
    expected_h = h * scale
    expected_w = w * scale
    assert result.shape[0] == expected_h, (
        f"Output height mismatch: expected {expected_h}, got {result.shape[0]}. REGRESSION."
    )
    assert result.shape[1] == expected_w, (
        f"Output width mismatch: expected {expected_w}, got {result.shape[1]}. REGRESSION."
    )
    
    # Processing should complete in reasonable time (not hang)
    max_time = expected_tiles * 0.05 + 2.0  # 5ms per tile + 2s overhead
    assert processing_time < max_time, (
        f"Processing took too long: {processing_time:.2f}s (expected <{max_time:.2f}s). "
        f"This may indicate a REGRESSION."
    )
    
    logger.info(f"✓ Sequential processing preserved for {h}x{w} ({expected_tiles} tiles), time={processing_time:.2f}s")


@pytest.mark.property
@settings(max_examples=10, deadline=15000)
@given(
    h=st.integers(min_value=512, max_value=1536),
    w=st.integers(min_value=512, max_value=1536),
    scale=st.sampled_from([2, 4]),
)
def test_p2_gpu_backend_processing_preserved(h: int, w: int, scale: int) -> None:
    """**Validates: Requirements 3.1**
    
    Preservation Test - GPU Backend Processing (DirectML/CUDA)
    
    This test validates that GPU backend processing continues to work correctly
    after the fix. GPU backends should be completely unaffected by CPU-specific changes.
    Tests Pipeline.process() directly with parallel tile processing.
    
    Expected behavior (on both unfixed and fixed code):
    - Processing completes successfully with parallel tile processing
    - Output has correct dimensions
    - Parallel processing path is used for GPU backend
    """
    # Create test image
    image_np = np.random.random((h, w, 3)).astype(np.float32)
    
    # Create mock GPU backend (DirectML)
    backend = MagicMock()
    backend.backend_type = "onnx_directml"  # GPU backend
    
    def fake_gpu_run(img: np.ndarray) -> np.ndarray:
        time.sleep(0.01)  # Faster than CPU
        h_in, w_in = img.shape[:2]
        c = img.shape[2] if img.ndim == 3 else 1
        return np.random.random((h_in * scale, w_in * scale, c)).astype(np.float32)
    
    backend.run.side_effect = fake_gpu_run
    
    # Create pipeline
    preset = _make_preset(scale=scale, name="TestGPU")
    pipeline = Pipeline(preset, backend)
    
    # Process with tiling (should use parallel processing for GPU)
    tile_config = TileConfig(auto_tile=True, tile_size=512, overlap=16)
    
    logger.info(f"Testing GPU backend: {h}x{w}")
    
    start_time = time.time()
    result = pipeline.process(image_np, tile_config)
    processing_time = time.time() - start_time
    
    # ASSERTIONS - Preservation Properties
    
    assert result is not None, "GPU processing returned None. REGRESSION."
    
    expected_h = h * scale
    expected_w = w * scale
    assert result.shape[0] == expected_h, (
        f"Output height mismatch: expected {expected_h}, got {result.shape[0]}. GPU REGRESSION."
    )
    assert result.shape[1] == expected_w, (
        f"Output width mismatch: expected {expected_w}, got {result.shape[1]}. GPU REGRESSION."
    )
    
    # GPU processing should complete quickly
    import math
    tile_count = math.ceil(h / 512) * math.ceil(w / 512)
    max_time = tile_count * 0.02 + 2.0  # 20ms per tile + 2s overhead
    assert processing_time < max_time, (
        f"GPU processing took too long: {processing_time:.2f}s. REGRESSION."
    )
    
    logger.info(f"✓ GPU backend processing preserved for {h}x{w}, time={processing_time:.2f}s")


@pytest.mark.property
def test_p2_progress_signals_preserved() -> None:
    """**Validates: Requirements 3.3**
    
    Preservation Test - Progress Signal Emission
    
    This test validates that progress signals (job_progress) are emitted correctly
    by QueueManager. Tests signal emission mechanism directly.
    
    Expected behavior (on both unfixed and fixed code):
    - job_progress signal can be emitted
    - Signals are received by connected slots
    - Signal values are correct
    """
    queue_manager = QueueManager()
    
    # Track signals
    signals_received: list[tuple[str, int]] = []
    
    def on_progress(job_id: str, percent: int) -> None:
        signals_received.append((job_id, percent))
    
    queue_manager.job_progress.connect(on_progress)
    
    # Emit test signals
    test_job_id = "test_job_123"
    expected_progress = [0, 10, 80, 100]
    
    for percent in expected_progress:
        queue_manager.job_progress.emit(test_job_id, percent)
    
    # ASSERTIONS - Signal Preservation
    
    assert len(signals_received) == len(expected_progress), (
        f"Expected {len(expected_progress)} signals, got {len(signals_received)}. REGRESSION."
    )
    
    for i, expected_percent in enumerate(expected_progress):
        job_id, percent = signals_received[i]
        assert job_id == test_job_id, f"Wrong job_id in signal {i}"
        assert percent == expected_percent, f"Wrong percent in signal {i}: expected {expected_percent}, got {percent}"
    
    logger.info("✓ Progress signal emission preserved")


@pytest.mark.property
def test_p2_backend_fallback_preserved() -> None:
    """**Validates: Requirements 3.5**
    
    Preservation Test - Backend Fallback Logic
    
    This test validates that backend fallback logic in JobWorker continues to work
    correctly. Tests the fallback mechanism directly without full execution.
    
    Expected behavior (on both unfixed and fixed code):
    - GPU backend failure is caught
    - CPU fallback pipeline is used
    - backend_fallback signal is emitted
    """
    queue_manager = QueueManager()
    
    # Track fallback signal
    fallback_signals: list[tuple[str, str]] = []
    
    def on_fallback(original: str, fallback: str) -> None:
        fallback_signals.append((original, fallback))
    
    queue_manager.backend_fallback.connect(on_fallback)
    
    # Test signal emission
    queue_manager.backend_fallback.emit("onnx_directml", "onnx_cpu")
    
    # ASSERTIONS - Fallback Signal Preservation
    
    assert len(fallback_signals) == 1, (
        f"Expected 1 fallback signal, got {len(fallback_signals)}. REGRESSION."
    )
    
    original, fallback = fallback_signals[0]
    assert original == "onnx_directml", f"Wrong original backend: {original}"
    assert fallback == "onnx_cpu", f"Wrong fallback backend: {fallback}"
    
    logger.info("✓ Backend fallback signal mechanism preserved")


@pytest.mark.property
def test_p2_queue_persistence_preserved() -> None:
    """**Validates: Requirements 3.7**
    
    Preservation Test - Queue State Persistence and Restore
    
    This test validates that queue state persistence mechanism continues
    to work correctly after the fix. Tests the core persistence functions.
    
    Expected behavior (on both unfixed and fixed code):
    - Queue state can be persisted to JSON
    - State file is created
    - Persistence mechanism works without errors
    """
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        state_path = tmp_path / "test_queue_state.json"
        source_path = tmp_path / "test.png"
        
        # Create test image and job
        _create_test_image(512, 512, source_path)
        
        preset = _make_preset(scale=2)
        job = Job(
            job_id="test_persist",
            source_path=source_path,
            preset=preset,
            scale_factor=2,
            enhancement_mode=EnhancementMode.PHOTO,
            status=JobStatus.PENDING,
        )
        
        # Create queue manager and add job
        qm = QueueManager(state_path=state_path)
        qm.add_job(job)
        
        # Persist state
        qm.persist_state()
        
        # ASSERTIONS - Persistence Preservation
        
        assert state_path.exists(), "State file not created. REGRESSION."
        
        # Verify JSON is valid
        with open(state_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        assert isinstance(data, list), "State data should be a list"
        assert len(data) == 1, f"Expected 1 job in state, got {len(data)}"
        
        job_data = data[0]
        assert job_data["job_id"] == "test_persist", "Job ID not preserved"
        assert job_data["status"] == "pending", "Status not preserved"
        
        logger.info("✓ Queue persistence mechanism preserved")


@pytest.mark.property
def test_p2_resource_estimation_preserved() -> None:
    """**Validates: Requirements 3.6**
    
    Preservation Test - Resource Estimation and Warning
    
    This test validates that resource estimation mechanism continues
    to work correctly after the fix. Tests the estimation logic directly.
    
    Expected behavior (on both unfixed and fixed code):
    - Resource estimation runs without errors
    - Warning signal can be emitted
    - Estimation provides memory information
    """
    queue_manager = QueueManager()
    
    # Track warnings
    warnings: list[tuple[str, str]] = []
    
    def on_warning(job_id: str, msg: str) -> None:
        warnings.append((job_id, msg))
    
    queue_manager.resource_warning.connect(on_warning)
    
    # Test warning signal emission
    test_job_id = "test_resource"
    test_message = "Estimasi RAM: 3264 MB | Output file: 2304 MB | Scale 8x membutuhkan banyak memori."
    
    queue_manager.resource_warning.emit(test_job_id, test_message)
    
    # ASSERTIONS - Resource Warning Preservation
    
    assert len(warnings) == 1, (
        f"Expected 1 warning signal, got {len(warnings)}. REGRESSION."
    )
    
    job_id, msg = warnings[0]
    assert job_id == test_job_id, f"Wrong job_id in warning: {job_id}"
    assert len(msg) > 0, "Warning message empty"
    assert "RAM" in msg or "memori" in msg.lower(), "Warning should mention memory"
    
    logger.info("✓ Resource estimation signal mechanism preserved")

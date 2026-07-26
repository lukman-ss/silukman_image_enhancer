"""
Performance Profiling Benchmark for Image Enhancer.
"""

import argparse
import csv
import json
import logging
import platform
import random
import sys
import threading
import time
from pathlib import Path

import numpy as np
import psutil

try:
    import pynvml
    pynvml.nvmlInit()
    HAS_NVML = True
except ImportError:
    HAS_NVML = False

# Make sure we can import from the app
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from enhance import enhance, build_parser as build_enhance_parser

class ResourceMonitor:
    def __init__(self):
        self.keep_running = False
        self.peak_ram = 0
        self.peak_vram = 0
        self.thread = None
        self.process = psutil.Process()

    def _poll(self):
        while self.keep_running:
            try:
                mem = self.process.memory_info()
                ram = getattr(mem, 'peak_wset', mem.rss)
                if ram > self.peak_ram:
                    self.peak_ram = ram

                if HAS_NVML:
                    try:
                        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                        if info.used > self.peak_vram:
                            self.peak_vram = info.used
                    except Exception:
                        pass
            except Exception:
                pass
            time.sleep(0.01)

    def start(self):
        self.keep_running = True
        self.peak_ram = 0
        self.peak_vram = 0
        self.thread = threading.Thread(target=self._poll, daemon=True)
        self.thread.start()

    def stop(self):
        self.keep_running = False
        if self.thread:
            self.thread.join(timeout=1.0)


import contextlib

@contextlib.contextmanager
def patch_for_profiling(run_record: dict):
    from inference.onnx_directml import OnnxDirectMLBackend
    import inference.onnx_sr
    import onnxruntime as ort
    from pipeline.tile_manager import TileManager
    from pipeline.pipeline import Pipeline
    from app.quality_scorer import QualityScorer
    from pipeline.exporter import Exporter

    orig_init = OnnxDirectMLBackend.initialize
    orig_run = OnnxDirectMLBackend.run
    orig_warmup = inference.onnx_sr.warmup_onnx_sr_session
    orig_ort_session = ort.InferenceSession
    orig_split = getattr(TileManager, "split", None)
    orig_merge = getattr(TileManager, "merge", None)
    orig_adapt = Pipeline._adapt_scale_output
    orig_post_dml = Pipeline._apply_directml_postprocess
    orig_post_mode = Pipeline._apply_mode_specific_postprocess
    orig_face = Pipeline._apply_face_safe_blend
    orig_score = QualityScorer.score
    orig_export = Exporter.export
    
    # GPU Sync helper if we can. 
    # ONNX Runtime doesn't have an explicit wait_stream for directml in Python API,
    # but accessing the output tensor in python forces sync.
    # To be strictly safe, operations timed will just be standard.

    def _timer(name, func, *args, **kwargs):
        start = time.perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            elapsed = time.perf_counter() - start
            if name not in run_record:
                run_record[name] = 0.0
            run_record[name] += elapsed

    def wrap_init(*args, **kwargs): return _timer("init_full", orig_init, *args, **kwargs)
    def wrap_run(*args, **kwargs): return _timer("inference", orig_run, *args, **kwargs)
    def wrap_warmup(*args, **kwargs): return _timer("warmup", orig_warmup, *args, **kwargs)
    def wrap_ort_session(*args, **kwargs): return _timer("model loading", orig_ort_session, *args, **kwargs)
    def wrap_split(*args, **kwargs): return _timer("tiling", orig_split, *args, **kwargs)
    def wrap_merge(*args, **kwargs): return _timer("tile merging", orig_merge, *args, **kwargs)
    def wrap_adapt(*args, **kwargs): return _timer("scale adaptation", orig_adapt, *args, **kwargs)
    def wrap_post_dml(*args, **kwargs): return _timer("post_dml", orig_post_dml, *args, **kwargs)
    def wrap_post_mode(*args, **kwargs): return _timer("post_mode", orig_post_mode, *args, **kwargs)
    def wrap_face(*args, **kwargs): return _timer("face-safe processing", orig_face, *args, **kwargs)
    def wrap_score(*args, **kwargs): return _timer("quality gate", orig_score, *args, **kwargs)
    def wrap_export(*args, **kwargs): return _timer("export", orig_export, *args, **kwargs)

    OnnxDirectMLBackend.initialize = wrap_init
    OnnxDirectMLBackend.run = wrap_run
    inference.onnx_sr.warmup_onnx_sr_session = wrap_warmup
    ort.InferenceSession = wrap_ort_session
    if orig_split:
        TileManager.split = wrap_split
    if orig_merge:
        TileManager.merge = wrap_merge
    Pipeline._adapt_scale_output = wrap_adapt
    Pipeline._apply_directml_postprocess = wrap_post_dml
    Pipeline._apply_mode_specific_postprocess = wrap_post_mode
    Pipeline._apply_face_safe_blend = wrap_face
    QualityScorer.score = wrap_score
    Exporter.export = wrap_export

    try:
        yield
    finally:
        OnnxDirectMLBackend.initialize = orig_init
        OnnxDirectMLBackend.run = orig_run
        inference.onnx_sr.warmup_onnx_sr_session = orig_warmup
        ort.InferenceSession = orig_ort_session
        if orig_split:
            TileManager.split = orig_split
        if orig_merge:
            TileManager.merge = orig_merge
        Pipeline._adapt_scale_output = orig_adapt
        Pipeline._apply_directml_postprocess = orig_post_dml
        Pipeline._apply_mode_specific_postprocess = orig_post_mode
        Pipeline._apply_face_safe_blend = orig_face
        QualityScorer.score = orig_score
        Exporter.export = orig_export


def get_environment_info() -> dict:
    import onnxruntime as ort
    try:
        import cv2
        cv2_ver = cv2.__version__
    except:
        cv2_ver = "N/A"
    try:
        import PIL
        pil_ver = PIL.__version__
    except:
        pil_ver = "N/A"
    
    gpu_name = "Unknown"
    driver_ver = "Unknown"
    vram_total = "Unknown"
    if HAS_NVML:
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            gpu_name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(gpu_name, bytes):
                gpu_name = gpu_name.decode('utf-8')
            driver_ver = pynvml.nvmlSystemGetDriverVersion()
            if isinstance(driver_ver, bytes):
                driver_ver = driver_ver.decode('utf-8')
            info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            vram_total = f"{round(info.total / (1024**3), 2)} GB"
        except:
            pass

    return {
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "cpu": platform.processor(),
        "ram": f"{round(psutil.virtual_memory().total / (1024**3), 2)} GB",
        "gpu": gpu_name,
        "vram_total": vram_total,
        "driver": driver_ver,
        "onnx_runtime": ort.__version__,
        "execution_providers": ", ".join(ort.get_available_providers()),
        "dependency_versions": f"PIL={pil_ver}, OpenCV={cv2_ver}, numpy={np.__version__}"
    }

def aggregate_stats(values: list) -> dict:
    if not values:
        return {k: 0.0 for k in ["mean", "median", "std", "p50", "p95", "min", "max", "valid_runs"]}
    arr = np.array(values)
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": float(np.std(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "valid_runs": len(values)
    }

def run_benchmark():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", default="research/results")
    parser.add_argument("--methods", default="high_quality", help="Comma-separated presets")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scale", type=int, default=2)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    methods = [m.strip() for m in args.methods.split(",")]
    random.shuffle(methods)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_csv = out_dir / "performance_raw.csv"
    summary_csv = out_dir / "performance_summary.csv"

    env_info = get_environment_info()
    
    metrics_keys = [
        "model loading", "session initialization", "warmup", "inference",
        "tiling", "tile merging", "scale adaptation", "post-processing",
        "face-safe processing", "quality gate", "export", "total runtime",
        "peak process RAM (MB)", "peak VRAM (MB)"
    ]

    all_raw_data = []

    for method in methods:
        print(f"\\nBenchmarking preset: {method}")
        run_durations = {k: [] for k in metrics_keys}
        
        for run_idx in range(args.warmup_runs + args.repeats):
            is_warmup = run_idx < args.warmup_runs
            run_type = "warm" if not is_warmup else "cold"
            
            enhance_parser = build_enhance_parser()
            enhance_args = enhance_parser.parse_args([
                args.input,
                "--output", str(out_dir / f"bench_out_{method}_{run_idx}.png"),
                "--preset", method,
                "--scale", str(args.scale),
                "--backend", "onnx_directml",
                "--seed", str(args.seed),
                "--deterministic"
            ])
            
            run_record = {}
            monitor = ResourceMonitor()
            monitor.start()
            
            start_time = time.perf_counter()
            failed = False
            try:
                with patch_for_profiling(run_record):
                    enhance(enhance_args)
            except Exception as e:
                print(f"Run failed: {e}")
                failed = True
            finally:
                total_time = time.perf_counter() - start_time
                monitor.stop()

            # Process record
            # session init is init_full - model loading - warmup
            init_full = run_record.get("init_full", 0.0)
            warmup = run_record.get("warmup", 0.0)
            model_loading = run_record.get("model loading", 0.0)
            session_init = max(0.0, init_full - model_loading - warmup)
            
            post_dml = run_record.get("post_dml", 0.0)
            post_mode = run_record.get("post_mode", 0.0)
            post_processing = post_dml + post_mode

            final_record = {
                "method": method,
                "run_type": run_type,
                "status": "failed" if failed else "success",
                "model loading": model_loading,
                "session initialization": session_init,
                "warmup": warmup,
                "inference": run_record.get("inference", 0.0),
                "tiling": run_record.get("tiling", 0.0),
                "tile merging": run_record.get("tile merging", 0.0),
                "scale adaptation": run_record.get("scale adaptation", 0.0),
                "post-processing": post_processing,
                "face-safe processing": run_record.get("face-safe processing", 0.0),
                "quality gate": run_record.get("quality gate", 0.0),
                "export": run_record.get("export", 0.0),
                "total runtime": total_time,
                "peak process RAM (MB)": monitor.peak_ram / (1024*1024),
                "peak VRAM (MB)": monitor.peak_vram / (1024*1024) if monitor.peak_vram > 0 else 0.0
            }
            
            all_raw_data.append(final_record)
            
            if not is_warmup and not failed:
                for k in metrics_keys:
                    run_durations[k].append(final_record[k])
                    
        # Summary
        summary = {"method": method}
        summary.update(env_info)
        summary["temperature_bias_note"] = f"{args.warmup_runs} warmup runs excluded from stats"
        
        for k in metrics_keys:
            stats = aggregate_stats(run_durations[k])
            for stat_name, stat_val in stats.items():
                summary[f"{k}_{stat_name}"] = stat_val

        # Write Summary Append
        file_exists = summary_csv.exists()
        with open(summary_csv, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
            if not file_exists:
                writer.writeheader()
            writer.writerow(summary)

    # Write Raw
    if all_raw_data:
        file_exists = raw_csv.exists()
        with open(raw_csv, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_raw_data[0].keys()))
            if not file_exists:
                writer.writeheader()
            writer.writerows(all_raw_data)

if __name__ == "__main__":
    run_benchmark()

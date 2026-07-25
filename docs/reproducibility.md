# Experimental Reproducibility Instructions

This document provides step-by-step instructions to recreate the evaluation results, benchmark metrics, and visual comparison assets presented in the preprint and benchmark tables.

## 1. Prerequisites and Host Environment

The benchmark requires a standard Windows host environment. Verify the hardware and software layers before proceeding:

- **OS**: Windows 10 or Windows 11 (64-bit).
- **GPU**: DirectX 12 compatible GPU for DirectML acceleration.
- **Python**: Version `3.10.x` or `3.11.x`.

### Python Virtual Environment Setup

Initialize a clean virtual environment and install core dependencies:

```powershell
# Create and activate environment
python -m venv .venv
.\.venv\Scripts\activate

# Upgrade packaging utilities
python -m pip install --upgrade pip setuptools wheel

# Install runtime and testing dependencies
python -m pip install -r requirements.txt -r requirements-gpu.txt

# Force reinstall onnxruntime-directml to guarantee namespace alignment
python -m pip install --force-reinstall "onnxruntime-directml>=1.24.4"
```

Verify that the DirectML provider is correctly exposed by the ONNX Runtime library:

```powershell
python -c "import onnxruntime as ort; print(ort.get_available_providers())"
```

---

## 2. Setting Up Dataset Samples

The testing dataset metadata is recorded in [experiments/dataset_manifest.csv](file:///d:/BELAJAR/image_enhancer/silukman_image_enhancer/experiments/dataset_manifest.csv).
Ensure that the inputs are correctly located under `samples/input/` directory.

If model files are missing, trigger the offline downloader script:

```powershell
python app/scripts/download_models.py --required-only
```

---

## 3. Execution Commands

### 3.1 Generating Baseline Outputs
To generate baseline resizes (bicubic x2) using Pillow:

```powershell
python experiments/scripts/generate_baseline.py
```
Outputs are written to `samples/output_baseline/{sample_id}_baseline_bicubic_x2.png`.

### 3.2 Running AI Enhancement
To run a single image through the real AI pipeline:

```powershell
python enhance.py samples/input/silukman_test_001_portrait_input.jpg --output samples/output_ai/silukman_test_001_portrait_ai_enhanced.png --scale 2 --preset "Portrait Natural" --backend auto
```

### 3.3 Generating Comparison Grids & Crops
To compile comparison grids and crop-focused sheets:

```powershell
python experiments/scripts/run_benchmark.py
```
This automatically assembles:
- Comparison grids under `samples/comparison_grids/` matching the format `INPUT | BASELINE | AI OUTPUT | REFERENCE (if available)`.
- Semantic crop sheets under `samples/crop_comparisons/`.

### 3.4 Regenerating Benchmark Summaries
To rebuild the CSV summary tables from reports:

```powershell
python experiments/scripts/run_benchmark.py
```
This updates:
- [experiments/benchmark_summary.csv](file:///d:/BELAJAR/image_enhancer/silukman_image_enhancer/experiments/benchmark_summary.csv)
- [experiments/image_benchmark_summary.csv](file:///d:/BELAJAR/image_enhancer/silukman_image_enhancer/experiments/image_benchmark_summary.csv)
- [experiments/preset_backend_summary.csv](file:///d:/BELAJAR/image_enhancer/silukman_image_enhancer/experiments/preset_backend_summary.csv)

---

## 4. Scientific Limits & Contradictions Notice

In accordance with scientific integrity, we declare that deep learning super-resolution models do not uniformly outperform bicubic baselines. On low-resolution images containing high noise or JPEG compression, AI presets may yield lower sharpness scores or trigger the anti-plastic face guard. 

In these cases, the pipeline executes the Safe Resize Output Fallback, saving the bicubic baseline as the physical file. The benchmark summary and reports reflect these outcomes.

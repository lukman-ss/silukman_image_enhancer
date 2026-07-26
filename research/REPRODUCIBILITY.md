# Reproducibility Guide

This document details the steps to fully reproduce the experiments and benchmarks for the Silukman Image Enhancer.

## 1. Installation & Environment Creation

The project uses Python 3.10. Ensure you have the correct Python version installed.

```powershell
# Create virtual environment
python -m venv .venv
.\.venv\Scripts\activate

# Install dependencies (locked versions for reproducibility)
pip install -r requirements.txt -r requirements-gpu.txt
```

### Dependency Lock
The exact versions used during the original benchmark are recorded in `research/ENVIRONMENT.md`. For strict reproducibility, ensure packages match these versions (e.g., `onnxruntime-directml==1.24.4`).

## 2. Model & Dataset Acquisition

**Models**: The pipeline uses external ONNX models. You must acquire them explicitly.
```powershell
python app/scripts/download_models.py --required-only
```
See `MODEL_CARD_REFERENCES.md` for checksums and licenses.

**Datasets**: Datasets must be placed in `experiments/datasets/`. See `DATASET_CARD.md` for preparation and controlled degradation scripts.

## 3. Benchmark Execution Types

- **Smoke Benchmark**: A fast, minimal run on 1-2 images to verify the pipeline doesn't crash.
- **Pilot Benchmark**: A medium-scale run (e.g., 10 images) to validate metrics and routing logic (configured via `pilot_x2.yaml`).
- **Full Benchmark**: The complete evaluation suite across all categories and degradations.

## 4. Using the Orchestrator

The entire reproducibility pipeline is automated via `reproduce.py`:
```powershell
python research/scripts/reproduce.py --config research/configs/pilot_x2.yaml
```

### Resume & Failure Recovery
The orchestrator maintains state. If a stage fails (e.g., OOM error during inference), you can rerun the orchestrator. It will skip completed stages and resume from the point of failure.

### Metric, Table, Figure, and PDF Generation
- **Metric Generation**: Handled in Stage 5 (Metric Evaluation).
- **Table & Figure Generation**: Handled in Stages 9 and 10 using `generate_paper_assets.py`.
- **PDF Generation**: To compile the preprint, use Pandoc:
  ```powershell
  pandoc paper/preprint.md --bibliography paper/references.bib --csl paper/ieee.csl -o paper/preprint.pdf
  ```

## 5. Expected Resources

- **Runtime**: A full benchmark on 100 images with Real-ESRGAN x4 on an RTX 3060 takes approximately 2-3 hours.
- **Storage**: Allow at least 15GB for models, uncompressed datasets, and output artifacts.
- **Hardware Limitations**: DirectML on older integrated GPUs may encounter driver timeouts (TDR). Ensure your driver is up-to-date.

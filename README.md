# Silukman Image Enhancer

<!--
  Metadata source: paper/metadata.yaml
  Author: Lukman, Lukman
  Version: v1.1.1 | Release: 2026-07-25
  Zenodo DOI: 10.5281/zenodo.21543303
  Repository: https://github.com/lukman-ss/silukman_image_enhancer
  DO NOT edit title, version, or repository URL here independently.
  Run paper/validate_metadata.py to verify consistency.
-->

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21543303.svg)](https://doi.org/10.5281/zenodo.21543303)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-v1.1.1-blue.svg)](https://github.com/lukman-ss/silukman_image_enhancer/releases/tag/v1.1.1)

A local-first desktop image enhancement pipeline with preset routing, backend/model selection, quality-gated export validation, fallback prevention, and transparent baseline-aware reporting.

**Author**: Lukman, Lukman &nbsp;|&nbsp; **License**: MIT &nbsp;|&nbsp; **Version**: v1.1.1 &nbsp;|&nbsp; **Released**: 2026-07-25

> **Cite this software**: Lukman, L. (2026). *Silukman Image Enhancer: A Local-First Image Enhancement Pipeline with Safety-Aware Fallback and Quality-Gated Export Validation* (v1.1.1) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.21543303

---

## Research Artifact Status & Readiness

This repository is structured as a **reproducible software research artifact** suitable for preprint submission and archiving (e.g., via Zenodo, OSF, or arXiv).

- **Pipeline Readiness**: The application, processing queue, overlap tiling engine, DirectML GPU wrappers, and face-safe blending filters are fully implemented and verified ready for production deployment.
- **Benchmark Quality Superiority Notice**: In accordance with scientific integrity, we do not claim that AI-based super-resolution models consistently outperform standard bicubic or Lanczos baselines across all inputs. On highly degraded, low-quality, or compressed inputs (such as social media images), AI models may introduce distortion or facial smoothing artifacts. The pipeline is designed to detect these scenarios, flag them as `AI_PROCESSED_NOT_BETTER_THAN_RESIZE` or `AI_FACE_TOO_PLASTIC`, and automatically write a clean bicubic resize to disk via the **Safe Resize Output Fallback**.

---

## Quick Start

### Installation

1. Clone the repository:
   ```powershell
   git clone https://github.com/lukman-ss/silukman_image_enhancer.git
   cd silukman_image_enhancer
   ```
2. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\activate
   ```
3. Install dependencies:
   ```powershell
   pip install -r requirements.txt -r requirements-gpu.txt
   ```
4. Download required models:
   ```powershell
   python app/scripts/download_models.py --required-only
   ```

### Running the Application

- **Desktop UI**:
  ```powershell
  python main.py
  ```
- **CLI Enhancer**:
  ```powershell
  python enhance.py <input_image_path> --output <output_image_path> --scale 2 --preset "Balanced HD"
  ```

---

## Running the Benchmark & Experiments

We provide an automated benchmark suite to evaluate quality scorers, delta improvements, and export validation outcomes:

1. Ensure the dataset manifest is prepared: [experiments/dataset_manifest.csv](file:///d:/BELAJAR/image_enhancer/silukman_image_enhancer/experiments/dataset_manifest.csv).
2. Execute the evaluation script:
   ```powershell
   python experiments/scripts/run_benchmark.py
   ```
3. The runner script scans input samples, maps existing experimental reports, and compiles the consolidated metrics summary directly into [experiments/benchmark_summary.csv](file:///d:/BELAJAR/image_enhancer/silukman_image_enhancer/experiments/benchmark_summary.csv).

Review [reproducibility.md](file:///d:/BELAJAR/image_enhancer/silukman_image_enhancer/docs/reproducibility.md) for full environmental and reproducibility settings.

---

## Documentation Directory Map

Detailed resources are organized under the [docs/](docs/README.md) folder:

### Research and Publication Artifacts
- **[Preprint Research Draft](docs/preprint-draft.md) / [paper/preprint.md](file:///d:/BELAJAR/image_enhancer/silukman_image_enhancer/paper/preprint.md)**: Academic preprint draft, dataset taxonomy, and experimental results.
- **[Software Artifact Declaration](ARTIFACT.md)**: Target platforms, hardware specifications, and system boundaries.
- **[Preprint Submission Checklist](docs/preprint_submission_checklist.md)**: Pre-submission check sheet for open science hosting.
- **[Reproducibility Guide](docs/reproducibility.md)**: Guide on replicating metrics, environments, and matrices.
- **[Citation Metadata](CITATION.cff)**: CITATION.cff metadata to cite the repository or preprint draft.

### System Architecture & Logic
- **[Project Overview](docs/project-overview.md)**: Scope, workflows, and core pipelines.
- **[Repository Map](docs/repository-map.md)**: Comprehensive mapping of file and directory responsibilities.
- **[Architecture](docs/architecture.md)**: Decoupled modular stages and diagram flows.
- **[Presets and Routing](docs/presets-and-routing.md)**: Preset strategies, compatibility rules, and quality mode gating.
- **[Models and Inference](docs/models-and-inference.md)**: ONNX runtime tensor pipelines, DirectML setups, and fallback candidate lists.
- **[Pipeline and Export](docs/pipeline-quality-export.md)**: Sobel, Canny, Laplacian, MAD noise mathematical formulas, face-safe blending, and export verdict hierarchies.
- **[UI Workflows](docs/ui-and-workflows.md)**: Queue managers, reports panel, and preview widget layouts.

### Operations and Diagnosis
- **[CLI and Tools](docs/cli-and-tools.md)**: Diagnostic CLI helpers, A/B testing scripts, and verification utilities.
- **[Testing](docs/testing.md)**: Unit tests, risky integration tests, and verification matrix sweeps.
- **[Build and Packaging](docs/build-and-packaging.md)**: Bundling single-file executables via PyInstaller and hooks.
- **[Troubleshooting](docs/troubleshooting.md)**: Diagnostic checks, missing model downloads, and provider errors.
- **[Technical Change History](docs/technical-change-history.md)**: Consolidated development evolution notes.
- **[Changelog](CHANGELOG.md)**: Version evolution and fix records.

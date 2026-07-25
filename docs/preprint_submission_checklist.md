# Preprint Submission Checklist

This checklist tracks the readiness of all code, dataset, metrics, and documentation artifacts prior to submission to open repositories (e.g., OSF, Zenodo, or arXiv).

## 1. Document Artifacts

- [ ] **Preprint Draft** (`paper/preprint.md`): Written in formal academic English, containing abstract, methodology, results, discussion, and limitation boundaries.
- [ ] **Reproducibility Instructions** (`docs/reproducibility.md`): Detailed step-by-step commands to recreate environment, dataset, and summary files.
- [ ] **Artifact Description** (`ARTIFACT.md`): Declares software capabilities, hardware requirements, and repository layouts.
- [ ] **Metadata Citation** (`CITATION.cff`): Valid citation format for software and research replication.
- [ ] **Release Changelog** (`CHANGELOG.md`): Comprehensive log of version, preset, and backend evolution.

## 2. Experimental Data and Software Artifacts

- [ ] **Dataset Manifest** (`experiments/dataset_manifest.csv`): Mapped categories, sources, resolutions, references, and CC0 licenses for all 10 sample images.
- [ ] **Image Benchmark Summary** (`experiments/image_benchmark_summary.csv`): Compiled numeric results for sample images including sharpness, edge, size, and verdicts.
- [ ] **Preset-Backend Summary** (`experiments/preset_backend_summary.csv`): Validation matrix mapping presets, backends, execution providers, and status.
- [ ] **Primary Benchmark Summary** (`experiments/benchmark_summary.csv`): Compiled image-level summary for submission tracking.
- [ ] **JSON Reports** (`experiments/reports/{sample_id}_report.json`): Example sidecar files verifying active DirectML session metrics and crop evaluations.
- [ ] **Benchmark Runner Script** (`experiments/scripts/run_benchmark.py`): Clean Python standard library implementation scanning manifest and generating summary CSVs.
- [ ] **Baseline Generator Script** (`experiments/scripts/generate_baseline.py`): Python Pillow implementation for generating bicubic baseline PNGs.

## 3. Directory Layout Integrity

Ensure that all required workspace directories exist:
- [ ] `paper/`: Holds preprint drafts and references.
- [ ] `experiments/`: Holds dataset lists, summary sheets, and running scripts.
- [ ] `experiments/reports/`: Holds generated JSON reports.
- [ ] `experiments/metrics/`: Holds metric data outputs and summaries.
- [ ] `samples/input/`: Source input samples.
- [ ] `samples/output_ai/`: AI upscaled outputs.
- [ ] `samples/output_baseline/`: Standard bicubic/Lanczos outputs.
- [ ] `samples/comparison_grids/`: Visual comparison grid layouts.
- [ ] `samples/crop_comparisons/`: Bounded semantic crops.

## 4. Scientific Claims Alignment

- [ ] **No Over-claiming**: Ensure that the software is described as a "local-first image enhancement pipeline with preset routing, backend/model selection, quality-gated export validation, fallback prevention, and transparent baseline-aware reporting."
- [ ] **Limitations Acknowledged**: Verify that documentation clearly explains cases where AI outputs do not outperform bicubic baselines (e.g., highly compressed social media portrait samples resolving to `AI_PROCESSED_NOT_BETTER_THAN_RESIZE` or `AI_FACE_TOO_PLASTIC` and fallback overwriting is executed).

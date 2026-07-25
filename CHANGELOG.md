# Changelog

All notable changes to the Silukman Image Enhancer project will be documented in this file.

## [1.0.0] - 2026-05-23

### Added
- **Academic Preprint Draft**: Created preprint paper draft in `paper/preprint.md` covering system methodology, experiment setup, and results.
- **Experiment Folder Structure**: Created `paper/`, `experiments/`, `experiments/reports/`, `experiments/metrics/`, `experiments/scripts/`, and sample output placeholders to organize experimental artifacts.
- **Dataset Manifest & Summary**: Added `experiments/dataset_manifest.csv` and `experiments/benchmark_summary.csv` for transparent reporting.
- **Benchmark Script**: Created `experiments/scripts/run_benchmark.py` to compile report metrics into a benchmark sheet.
- **Artifact Declaration & Citation**: Added `ARTIFACT.md` and `CITATION.cff` for open science submission readiness.
- **Reproducibility Instructions**: Added `docs/reproducibility.md` to guide reviewers through replication commands.

### Changed
- **Conservative Scientific Claim**: Adjusted root README and docs to align with the safety-aware quality gate capability.
- **Gated Validation Explanation**: Clarified in `docs/testing.md` and `docs/presets-and-routing.md` that low-quality portrait outputs resolving to `AI_PROCESSED_NOT_BETTER_THAN_RESIZE` represent correct and intended validation gate behavior, preventing bad AI details from saving to disk.
- **PyInstaller Path Resolution**: Fixed runtime hook configuration to resolve model manifest resources via `sys._MEIPASS` when compiled into a single EXE.
- **Speed Caps and Quality Mode Gating**: Added validation gates to raise `RuntimeError` if a high-fidelity Quality Preset is configured with active performance adaptors or downscaling, guaranteeing execution exclusively via full-resolution tiled inference.

### Fixed
- **UI Verdict Synchronization**: Corrected the warning banner matching strings in `ui/enhancement_report_panel.py` to match the exporter output (`AI_PROCESSED_...` instead of legacy `AI_...`), ensuring that warning layouts display correctly in the user interface.
- **UI Grid Layout Word Wrap**: Activated `setWordWrap(True)` on the report panel's fallback reason label to prevent grid layout breakage when displaying long strings.
